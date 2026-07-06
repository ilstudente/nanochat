"""
Style RL: RL finetuning on SmolTalk prompts with a style-only reward
(compression-ratio diversity minus a length penalty). Same simplified
"GRPO"/REINFORCE structure as scripts/chat_rl.py:

1) No trust region / KL reference model
2) On policy, so no PPO ratio+clip
3) Token-level (DAPO-style) normalization
4) Advantage is (r - mu), no z-score

1 GPU / MPS:
python -m scripts.chat_rl_style --device-type=mps

Run this from a copy placed in scripts/ next to chat_rl.py.
"""

import os
import zlib
import argparse
import itertools

import wandb
import torch
import torch.distributed as dist

from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, DummyWandb, autodetect_device_type
from nanochat.checkpoint_manager import save_checkpoint, load_model
from nanochat.engine import Engine
from tasks.smoltalk import SmolTalk

# -----------------------------------------------------------------------------
# Reward shaping
#
# reward = compression_ratio(response) - length_penalty(response)
#
# compression_ratio: zlib-compressed length / raw length. Repetitive text
# compresses well -> low ratio -> low reward. Varied text -> higher ratio.
# NOTE: random byte soup maximizes this, and with no KL anchor in this
# simplified GRPO the only brakes are the low LR and short training horizon.
# Watch samples, not just the reward curve.

LENGTH_FREE_WORDS = 100      # no length penalty up to this many words
LENGTH_PENALTY_MAX = 0.5     # penalty saturates here (at 2x LENGTH_FREE_WORDS)


def length_penalty(response: str) -> float:
    words = response.split()
    excess = max(0, len(words) - LENGTH_FREE_WORDS)
    return LENGTH_PENALTY_MAX * min(1.0, excess / LENGTH_FREE_WORDS)


MIN_RESPONSE_WORDS = 20      # responses shorter than this get no diversity reward

def compression_ratio(text: str) -> float:
    if len(text) == 0:
        return 0.0
    data = text.encode("utf-8")
    overhead = len(zlib.compress(b""))  # zlib header/checksum floor (~11 bytes)
    ratio = (len(zlib.compress(data)) - overhead) / len(data)
    return min(1.0, max(0.0, ratio))    # clamp to [0, 1]


def style_reward(response: str) -> float:
    if len(response.split()) < MIN_RESPONSE_WORDS:
        return 0.0  # flatten the short-output hill entirely
    return compression_ratio(response) - length_penalty(response)

# -----------------------------------------------------------------------------
# Task: SmolTalk conversations truncated to prompt-only
#
# We reuse SmolTalk's data loading and validation entirely, and only override
# what the RL loop needs:
#   - get_example: truncate to [optional system, first user, first assistant].
#     tokenizer.render_for_completion() then strips that assistant message and
#     primes generation, so the policy writes the first assistant turn itself.
#   - reward: style-only, ignores the reference assistant response.

class StyleTask(SmolTalk):

    def get_example(self, index):
        conversation = super().get_example(index)  # runs SmolTalk's asserts
        messages = conversation["messages"]
        # keep: [system?] + first user + first assistant (render_for_completion
        # deletes the trailing assistant message and adds <|assistant_start|>)
        end = 3 if messages[0]["role"] == "system" else 2
        return {"messages": messages[:end]}

    def reward(self, conversation, assistant_response):
        return style_reward(assistant_response)


# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="RL finetuning with a style (diversity/length) reward")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
# Data
parser.add_argument("--max-train-prompts", type=int, default=500, help="number of SmolTalk prompts to train on")
parser.add_argument("--max-prompt-chars", type=int, default=200, help="skip prompts whose user message is longer than this")
# Training horizon
parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over the prompt set")
# Batch sizes / sampling
parser.add_argument("--device-batch-size", type=int, default=4, help="max batch size per forward pass")
parser.add_argument("--examples-per-step", type=int, default=8, help="total examples per optimization step across all ranks")
parser.add_argument("--num-samples", type=int, default=8, help="number of samples (rollouts) per prompt")
# Generation
parser.add_argument("--max-new-tokens", type=int, default=192, help="max tokens to generate per sample")
parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
parser.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = disabled)")
# Optimization
parser.add_argument("--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.004, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for embedding/unembedding parameters (Adam)")
parser.add_argument("--init-lr-frac", type=float, default=0.05, help="initial LR as fraction of base LR")
# Evaluation / checkpointing
parser.add_argument("--eval-every", type=int, default=20, help="evaluate style metrics every N steps")
parser.add_argument("--eval-examples", type=int, default=32, help="number of held-out prompts for evaluation")
parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
args = parser.parse_args()
user_config = vars(args).copy()

# -----------------------------------------------------------------------------
# Init compute/precision
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-rl-style", name=args.run, config=user_config)

# Init model and tokenizer (starts from your SFT checkpoint)
model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
engine = Engine(model, tokenizer)

# -----------------------------------------------------------------------------
# Build the prompt sets: short prompts only, materialized once.

full_task = StyleTask(split="train")

def collect_prompt_indices(task, n, max_chars, start=0):
    """Scan the dataset in order, keep indices whose user message is short."""
    kept = []
    idx = start
    while len(kept) < n and idx < task.num_examples():
        messages = task.get_example(idx)["messages"]
        user_msg = messages[-2]["content"]  # last is assistant, second-to-last is user
        if len(user_msg) <= max_chars:
            kept.append(idx)
        idx += 1
    return kept, idx

train_indices, scan_end = collect_prompt_indices(full_task, args.max_train_prompts, args.max_prompt_chars)
val_indices, _ = collect_prompt_indices(full_task, args.eval_examples, args.max_prompt_chars, start=scan_end)
print0(f"Collected {len(train_indices)} train prompts and {len(val_indices)} val prompts")

num_steps = (len(train_indices) // args.examples_per_step) * args.num_epochs
print0(f"Calculated number of steps: {num_steps}")

# -----------------------------------------------------------------------------
# Rollout / sampling generator loop that yields batches for training

@torch.no_grad()
def get_batch():
    assistant_end = tokenizer.encode_special("<|assistant_end|>")  # padding only, masked out of the loss
    rank_positions = range(ddp_rank, len(train_indices), ddp_world_size)
    for pos in itertools.cycle(rank_positions):
        example_idx = train_indices[pos]

        # Prompt-only conversation (system? + user + assistant-to-be-stripped)
        conversation = full_task[example_idx]

        # Tokenize, deleting the last assistant message and priming a completion
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # Generate num_samples rollouts in device_batch_size chunks
        model.eval()
        generated_token_sequences = []
        masks = []
        num_sampling_steps = args.num_samples // args.device_batch_size
        for sampling_step in range(num_sampling_steps):
            seed = hash((step, example_idx, sampling_step)) & 0x7FFFFFFF
            generated_token_sequences_batch, masks_batch = engine.generate_batch(
                tokens,
                num_samples=args.device_batch_size,
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=seed,
            )
            generated_token_sequences.extend(generated_token_sequences_batch)
            masks.extend(masks_batch)

        # Reward each rollout on the generated portion only
        rewards = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            rewards.append(full_task.reward(conversation, generated_text))

        # Pad to equal length and build tensors
        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_sequences = [seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        ids = torch.tensor(padded_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone()
        targets[mask_ids[:, 1:] == 0] = -1  # ignore prompt/padding tokens in the loss

        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        advantages = rewards - rewards.mean()  # group-relative, mean-only
        yield generated_token_sequences, inputs, targets, rewards, advantages

# -----------------------------------------------------------------------------
# Evaluation: mean style metrics on held-out prompts (replaces GSM8K pass@k)

@torch.no_grad()
def run_style_eval():
    model.eval()
    ratios, penalties, rewards, word_lengths = [], [], [], []
    for pos in range(ddp_rank, len(val_indices), ddp_world_size):
        conversation = full_task[val_indices[pos]]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)
        generated_token_sequences, _ = engine.generate_batch(
            tokens,
            num_samples=1,
            max_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=args.top_k,
        )
        text = tokenizer.decode(generated_token_sequences[0][prefix_length:])
        ratios.append(compression_ratio(text))
        penalties.append(length_penalty(text))
        rewards.append(style_reward(text))
        word_lengths.append(len(text.split()))
    # reduce to means (single-process path; add all_reduce here if you go DDP)
    n = max(1, len(rewards))
    return {
        "val/compression_ratio": sum(ratios) / n,
        "val/length_penalty": sum(penalties) / n,
        "val/reward": sum(rewards) / n,
        "val/word_length": sum(word_lengths) / n,
    }

# -----------------------------------------------------------------------------
# Training loop

optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr,
    embedding_lr=args.embedding_lr,
    matrix_lr=args.matrix_lr,
    weight_decay=args.weight_decay,
)
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

def get_lr_multiplier(it):
    return 1.0 - it / num_steps

print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}")
assert args.examples_per_step % ddp_world_size == 0, "examples_per_step must be divisible by number of ranks"
examples_per_rank = args.examples_per_step // ddp_world_size
print0(f"Calculated examples per rank: {examples_per_rank}")

batch_iterator = get_batch()
for step in range(num_steps):

    # Periodic eval: style metrics + a sample to eyeball
    if step % args.eval_every == 0:
        metrics = run_style_eval()
        print0(f"Step {step} | " + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
        wandb_run.log({"step": step, **metrics})
        # print one sample so reward hacking is visible early
        sample_conv = full_task[val_indices[0]]
        sample_tokens = tokenizer.render_for_completion(sample_conv)
        seqs, _ = engine.generate_batch(sample_tokens, num_samples=1,
                                        max_tokens=args.max_new_tokens,
                                        temperature=1.0, top_k=args.top_k)
        print0("--- sample rollout ---")
        print0(tokenizer.decode(seqs[0][len(sample_tokens):]))
        print0("----------------------")

    # Forward/backward over rollouts
    rewards_list = []
    sequence_lengths = []
    for example_step in range(examples_per_rank):
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all = next(batch_iterator)
        model.train()
        assert inputs_all.size(0) % args.device_batch_size == 0
        num_passes = inputs_all.size(0) // args.device_batch_size
        for pass_idx in range(num_passes):
            b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            advantages = advantages_all[b0:b1]
            logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)  # (B, T)
            pg_obj = (logp * advantages.unsqueeze(-1)).sum()
            num_valid = (targets >= 0).sum().clamp(min=1)
            pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)
            loss = -pg_obj
            loss.backward()
        rewards_list.append(rewards_all.mean().item())
        sequence_lengths.extend(len(seq) for seq in sequences_all)

    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
    print0(f"Step {step}/{num_steps} | Average reward: {mean_reward:.4f} | Average sequence length: {mean_sequence_length:.2f}")
    wandb_run.log({"step": step, "reward": mean_reward, "sequence_length": mean_sequence_length})

    # Parameter update
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    optimizer.step()
    model.zero_grad(set_to_none=True)
    wandb_run.log({"step": step, "lrm": lrm})

    # Checkpointing
    if master_process and ((step > 0 and step % args.save_every == 0) or step == num_steps - 1):
        base_dir = get_base_dir()
        depth = model.config.n_layer
        output_dirname = args.model_tag if args.model_tag else f"d{depth}-style"
        checkpoint_dir = os.path.join(base_dir, "chatrl_checkpoints", output_dirname)
        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            None,
            {"model_config": model.config.__dict__},
        )
        print(f"Saved model checkpoint to {checkpoint_dir}")

wandb_run.finish()
compute_cleanup()