"""
GSM8K evaluation.
https://huggingface.co/datasets/openai/gsm8k

Example problem instance:

Question:
Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
Answer:
Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.
Working 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.
#### 10

Notice that GSM8K uses tool calls inside << >> tags.
"""

import re
from tasks.common import Task, load_hub_dataset


# Reward shaping for RL (see GSM8K.reward below). Correctness dominates at 1.0;
# the penalties are capped so that a correct answer always outranks a wrong one.
# Their main purpose is to give the group-relative advantage a signal even when
# all samples are wrong, steering away from long and repetitive completions.
LENGTH_FREE_WORDS = 100      # no length penalty up to this many words
LENGTH_PENALTY_MAX = 0.2     # penalty saturates here (at 2x LENGTH_FREE_WORDS)
REPETITION_NGRAM = 4         # n-gram size for repetition detection
REPETITION_PENALTY_MAX = 0.3 # penalty when the response is maximally repetitive

def shaping_penalty(response):
    """
    Penalty in [0, LENGTH_PENALTY_MAX + REPETITION_PENALTY_MAX] that discourages
    overly long and repetitive responses. Operates on whitespace-split words.
    """
    words = response.split()
    # Length: linear ramp beyond the free budget, saturating at LENGTH_PENALTY_MAX
    excess = max(0, len(words) - LENGTH_FREE_WORDS)
    length_penalty = LENGTH_PENALTY_MAX * min(1.0, excess / LENGTH_FREE_WORDS)
    # Repetition: fraction of duplicated n-grams
    repetition_penalty = 0.0
    num_ngrams = len(words) - REPETITION_NGRAM + 1
    if num_ngrams >= 2:
        ngrams = [tuple(words[i:i + REPETITION_NGRAM]) for i in range(num_ngrams)]
        duplicated_frac = 1.0 - len(set(ngrams)) / num_ngrams
        repetition_penalty = REPETITION_PENALTY_MAX * duplicated_frac
    return length_penalty + repetition_penalty


GSM_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
def extract_answer(completion):
    """
    Extract the numerical answer after #### marker.
    Follows official code for normalization:
    https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py#L28
    """
    match = GSM_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return None


class GSM8K(Task):

    def __init__(self, subset, split, **kwargs):
        super().__init__(**kwargs)
        assert subset in ["main", "socratic"], "GSM8K subset must be main|socratic"
        assert split in ["train", "test"], "GSM8K split must be train|test"
        self.ds = load_hub_dataset("openai/gsm8k", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        """ Get a single problem from the dataset. """
        row = self.ds[index]
        question = row['question'] # string of the question prompt
        answer = row['answer'] # string of the full solution and the answer after #### marker
        # Create and return the Conversation object
        # This is tricky because GSM8K uses tool calls, which we need to parse here.
        assistant_message_parts = []
        parts = re.split(r'(<<[^>]+>>)', answer)
        for part in parts:
            if part.startswith('<<') and part.endswith('>>'):
                # This is a calculator tool call
                inner = part[2:-2]  # Remove << >>
                # Split on = to get expression and result
                if '=' in inner:
                    expr, result = inner.rsplit('=', 1)
                else:
                    expr, result = inner, ""
                # Add the tool call as a part
                assistant_message_parts.append({"type": "python", "text": expr})
                # Add the result as a part
                assistant_message_parts.append({"type": "python_output", "text": result})
            else:
                # Regular text in between tool calls
                assistant_message_parts.append({"type": "text", "text": part})
        # Now put it all together
        messages = [
            {"role": "user", "content": question}, # note: simple string
            {"role": "assistant", "content": assistant_message_parts}, # note: list of parts (as dicts)
        ]
        conversation = {
            "messages": messages,
        }
        return conversation

    def evaluate(self, conversation, assistant_response):
        """
        Given (conversation, completion), return evaluation outcome (0 = wrong, 1 = correct)
        Note that:
        - the conversation has both user AND assistant message (containing the ground truth answer)
        - the assistant_response is usually the alternative assistant message achieved via sampling

        TODO: Technically, assistant_response should be a Message (either a string or a list of parts)
              We can handle this later possibly. For now just assume string.
        """
        assert isinstance(assistant_response, str), "Assuming simple string response for now"
        # First extract the ground truth answer
        assistant_message = conversation['messages'][-1]
        assert assistant_message['role'] == "assistant", "Last message must be from the Assistant"
        assert isinstance(assistant_message['content'], list), "This is expected to be a list of parts"
        last_text_part = assistant_message['content'][-1]['text'] # this contains the final answer in GSM8K
        # Extract both the ground truth answer and the predicted answer
        ref_num = extract_answer(last_text_part)
        pred_num = extract_answer(assistant_response)
        # Compare and return the success as int
        is_correct = int(pred_num == ref_num)
        return is_correct

    def reward(self, conversation, assistant_response):
        """
        Used during RL. Correctness (0 or 1) is the primary reward, shaped by a
        small penalty for overly long or repetitive responses (see shaping_penalty).
        """
        is_correct = self.evaluate(conversation, assistant_response)
        return float(is_correct) - shaping_penalty(assistant_response)
