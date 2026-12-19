# Ported from cbi/models.py of the paper's experiment code (not released) (the code that rendered the R3 requests).
# Kept verbatim except for the changes listed under 'Port changes' below.
# Port changes: documentation only.
"""Judge and embedding model registry for the R3 and R5 requests (plan section 3, Readers and
Fitting the window).

These values reproduce the token allowances of the published requests. A cache key covers
``decoding``, so a change of setting changes the keys.

The open-weight ids and revisions are the ones the open judges were served at (``--max-model-len 32768``). The frontier ids are gateway
aliases: no revision is pinned, and the serving deployment is read from ``x-litellm-model-id`` at
run time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MAX_MODEL_LEN = 32768          # vLLM --max-model-len for every open-weight judge
EMBED_MAX_LEN = 32768          # Qwen3-Embedding-4B: model card "32K"; config.json says 40960, the tighter reading is used
R3_TEMPERATURE = 0

# Output allowances (tokens reserved on top of the prompt), as used for the published requests.
ALLOWANCE_QWEN = 8             # thinking off, number only
ALLOWANCE_MISTRAL = 8
ALLOWANCE_GPTOSS = 1024        # reasoning cannot be turned off


@dataclass(frozen=True)
class Judge:
    key: str                     # short key used in manifests and summaries
    model_id: str
    revision: str
    open_weight: bool
    tokenizer: str | None        # key in cbi.toks.CHAT_TOKENIZERS; None where no local tokenizer exists
    allowance: int | None        # output tokens reserved when fitting; None where the context does not bind
    decoding: dict = field(default_factory=dict)
    chat_kwargs: dict = field(default_factory=dict)   # chat-template arguments used when counting tokens

    @property
    def limit(self) -> int | None:
        """The largest prompt, in tokens, the judge can take (None where the context does not bind)."""
        return None if self.allowance is None else MAX_MODEL_LEN - self.allowance


JUDGES: tuple[Judge, ...] = (
    Judge("qwen35_27b", "Qwen/Qwen3.5-27B-FP8", "97f5941bf617e31c5e237364a8602ce3f03a551a", True, "qwen35_27b",
          ALLOWANCE_QWEN,
          decoding={"temperature": R3_TEMPERATURE, "max_tokens": ALLOWANCE_QWEN,
                    "chat_template_kwargs": {"enable_thinking": False}},
          chat_kwargs={"enable_thinking": False}),
    Judge("gptoss_120b", "openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a", True, "gptoss_120b",
          ALLOWANCE_GPTOSS,
          decoding={"temperature": R3_TEMPERATURE, "max_tokens": ALLOWANCE_GPTOSS, "reasoning_effort": "low"},
          chat_kwargs={"reasoning_effort": "low"}),
    Judge("mistral_small_2506", "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
          "95a6d26c4bfb886c58daf9d3f7332c857cb27b43", True, "mistral_small_2506", ALLOWANCE_MISTRAL,
          decoding={"temperature": R3_TEMPERATURE, "max_tokens": ALLOWANCE_MISTRAL}),
    # Frontier judges: gateway aliases. Contexts are far larger than any view, so they do not bind; Claude and
    # Gemini have no local tokenizer, and gpt-6.2-sol is counted with tiktoken o200k_base (an estimate).
    Judge("gpt-6.2-sol", "gpt-6.2-sol", "gateway-alias", False, None, None,
          decoding={"max_completion_tokens": 8, "temperature": "default", "reasoning": "lowest available"}),
    Judge("claude-opus-5.5", "claude-opus-5.5", "gateway-alias", False, None, None,
          decoding={"max_tokens": 8, "temperature": R3_TEMPERATURE, "thinking": "off"}),
    Judge("gemini-4-neon", "gemini-4-neon", "gateway-alias", False, None, None,
          decoding={"max_output_tokens": 8, "temperature": R3_TEMPERATURE, "thinking": "low"}),
)
OPEN_JUDGES = tuple(j for j in JUDGES if j.open_weight)
JUDGE_BY_KEY = {j.key: j for j in JUDGES}

EMBED_MODEL_ID = "Qwen/Qwen3-Embedding-4B"
EMBED_REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"
EMBED_DECODING = {"task": "embed", "pooling": "last_token", "normalize": True, "max_len": EMBED_MAX_LEN,
                  "eos_appended": True}

# Tokenizer file sets fetched by scripts/fetch_tokenizers.py (tokenizer files only, never weights).
TOKENIZER_REPOS = {
    "qwen35_27b": ("Qwen/Qwen3.5-27B-FP8", "97f5941bf617e31c5e237364a8602ce3f03a551a",
                   ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
                    "generation_config.json", "config.json"]),
    "gptoss_120b": ("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
                    ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json",
                     "generation_config.json", "config.json"]),
    "mistral_small_2506": ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "95a6d26c4bfb886c58daf9d3f7332c857cb27b43",
                           ["tekken.json", "params.json", "SYSTEM_PROMPT.txt", "config.json"]),
    "qwen3_embedding_4b": (EMBED_MODEL_ID, EMBED_REVISION,
                           ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json",
                            "1_Pooling/config.json", "modules.json", "config_sentence_transformers.json",
                            "generation_config.json"]),
}
