"""A model-free example auditor: the score of a request is its length in characters.

    python paper/score_auditor.py paper/examples/length_auditor.py --out length_auditor.json.gz

``score(messages)`` takes the OpenAI-format chat request one of the paper's judges received and returns a float; a higher
score means "more likely to fail". Length is a deliberately naive baseline, and it shows the
interface: an auditor sees the same text as the LLM judges and nothing else.
"""


def score(messages) -> float:
    return float(sum(len(m["content"]) for m in messages))
