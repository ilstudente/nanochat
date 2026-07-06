"""
Complete raw text with a base model, i.e. no chat special tokens.
Each prompt is an independent completion (there is no conversation state).

Intended to be run single GPU only atm:
python -m scripts.base_cli -p "The capital of France is"
"""
import argparse
from nanochat.common import compute_init, autodetect_device_type
from nanochat.engine import Engine
from nanochat.checkpoint_manager import load_model

parser = argparse.ArgumentParser(description='Complete text with a base model')
parser.add_argument('-i', '--source', type=str, default="base", choices=['base', 'sft', 'rl'], help="Source of the model: base|sft|rl")
parser.add_argument('-g', '--model-tag', type=str, default=None, help='Model tag to load')
parser.add_argument('-s', '--step', type=int, default=None, help='Step to load')
parser.add_argument('-p', '--prompt', type=str, default='', help='Complete this prompt, print the completion and exit')
parser.add_argument('-t', '--temperature', type=float, default=0.8, help='Temperature for generation')
parser.add_argument('-k', '--top-k', type=int, default=50, help='Top-k sampling parameter')
parser.add_argument('-m', '--max-tokens', type=int, default=256, help='Maximum number of tokens to generate')
parser.add_argument('--device-type', type=str, default='', choices=['cuda', 'cpu', 'mps'], help='Device type for evaluation: cuda|cpu|mps. empty => autodetect')
args = parser.parse_args()

# Init the model and tokenizer
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
bos = tokenizer.get_bos_token_id()

# Create Engine for efficient generation
engine = Engine(model, tokenizer)

print("\nNanoChat Completion Mode")
print("-" * 50)
print("Type a text prefix and the model will continue it")
print("Type 'quit' or 'exit' to end")
print("-" * 50)

while True:

    if args.prompt:
        # Get the prompt from the launch command
        user_input = args.prompt
    else:
        # Get the prompt interactively from the console
        try:
            user_input = input("\nPrefix: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

    # Handle special commands
    if user_input.lower() in ['quit', 'exit']:
        print("Goodbye!")
        break

    if not user_input:
        continue

    # Tokenize the prefix, without any chat special tokens
    tokens = [bos] + tokenizer.encode(user_input)
    generate_kwargs = {
        "num_samples": 1,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
    }
    print(f"\n{user_input}", end="", flush=True)
    for token_column, token_masks in engine.generate(tokens, **generate_kwargs):
        token = token_column[0] # pop the batch dimension (num_samples=1)
        token_text = tokenizer.decode([token])
        print(token_text, end="", flush=True)
    print()

    # In the prompt mode, we only want a single completion and exit
    if args.prompt:
        break
