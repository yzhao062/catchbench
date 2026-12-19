# Ported from cbi/toks.py of the paper's experiment code (not released) (the code that rendered the R3 requests).
# Kept verbatim except for the changes listed under 'Port changes' below.
# Port changes: imports; snapshot_dir() fetches the pinned tokenizer files when the Hugging Face cache lacks them (the original raised); no global HF_HUB_OFFLINE default.
"""Token counters for the fitting rule (plan section 3, Fitting the window).

Each counter exposes ``count_texts(texts)`` (plain text, no template) and ``count_chats(chats)``
(OpenAI-format messages through the model's own template, generation prompt included). The
open-weight judges use their own tokenizers, and the embedding model counts plain text with its
appended end-of-text token. These counters fit the rendered window; the frontier judges' limits
are far above any view and are not modeled.

The renderer reads the pinned tokenizer files (never weights) from the Hugging Face cache and
downloads missing files on first use. Counts are batched, because the Rust backends and tiktoken
parallelize across a batch.

Mistral. The sbatch serves Mistral-Small-3.2 with ``--tokenizer-mode mistral``, which is
``mistral_common`` with ``tekken.json``. ``mistral_common`` is not installed here, so
``TekkenTok`` rebuilds the same tokenizer from ``tekken.json`` with tiktoken (the first
``default_vocab_size - default_num_special_tokens`` vocabulary entries as mergeable ranks, the
file's pattern, no specials) and counts the instruct format as BOS, ``[SYSTEM_PROMPT]``, text,
``[/SYSTEM_PROMPT]``, ``[INST]``, text, ``[/INST]``. It is a reconstruction; the experiments compared it
with ``mistral_common`` on every request and found no difference.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

from .models import JUDGE_BY_KEY, TOKENIZER_REPOS  # noqa: E402

NUM_THREADS = 8


def snapshot_dir(key: str) -> Path:
    """The pinned snapshot directory in the Hugging Face cache, read directly; missing files are fetched at the
    pinned revision."""
    from huggingface_hub.constants import HF_HUB_CACHE

    repo, revision, files = TOKENIZER_REPOS[key]
    snap = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    missing = [f for f in files if not (snap / f).exists()]
    if missing:
        # port change: fetch the pinned tokenizer files (never weights) instead of raising.
        from huggingface_hub import snapshot_download

        snapshot_download(repo, revision=revision, allow_patterns=list(files))
        missing = [f for f in files if not (snap / f).exists()]
    if missing:
        raise FileNotFoundError(f"{snap}: missing {missing} after fetching {repo}@{revision}")
    return snap


def _hub_file(key: str, filename: str) -> Path:
    return snapshot_dir(key) / filename


def file_digests(key: str) -> dict[str, str]:
    """SHA-256 of every tokenizer file a counter reads, recorded in the manifest summary."""
    repo, revision, files = TOKENIZER_REPOS[key]
    out = {}
    for f in files:
        p = _hub_file(key, f)
        out[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class HFTok:
    """A Hugging Face tokenizer with its chat template (Qwen3.5, gpt-oss) or without (embedding)."""

    def __init__(self, key: str, chat_kwargs: dict | None = None, add_special_tokens: bool = False):
        from transformers import AutoTokenizer

        repo, revision, _ = TOKENIZER_REPOS[key]
        self.name = key
        self.repo, self.revision = repo, revision
        self.tok = AutoTokenizer.from_pretrained(str(snapshot_dir(key)), local_files_only=True)
        self.backend = self.tok.backend_tokenizer
        self.chat_kwargs = dict(chat_kwargs or {})
        self.add_special_tokens = add_special_tokens

    def count_texts(self, texts: Sequence[str], special: bool | None = None) -> list[int]:
        """Token counts of plain texts. ``special`` overrides whether the tokenizer's own special tokens are
        added (the embedding counter appends one end-of-text token per text by default)."""
        if not len(texts):
            return []
        add = self.add_special_tokens if special is None else special
        enc = self.backend.encode_batch(list(texts), add_special_tokens=add)
        return [len(e.ids) for e in enc]

    def count_text(self, text: str) -> int:
        return self.count_texts([text])[0]

    def render_chat(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)

    def count_chats(self, chats: Sequence[list[dict]]) -> list[int]:
        rendered = [self.render_chat(m) for m in chats]
        enc = self.backend.encode_batch(rendered, add_special_tokens=False)
        return [len(e.ids) for e in enc]


class TekkenTok:
    """Mistral tekken (v11) rebuilt with tiktoken; see the module docstring."""

    name = "mistral_small_2506"
    BOS_AND_CONTROLS_SYSTEM = 2    # [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT]
    CONTROLS_USER = 2              # [INST] ... [/INST]

    def __init__(self, key: str = "mistral_small_2506"):
        import tiktoken

        path = _hub_file(key, "tekken.json")
        d = json.loads(path.read_text(encoding="utf-8"))
        cfg = d["config"]
        n_special = cfg["default_num_special_tokens"]
        inner = cfg["default_vocab_size"] - n_special
        ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in d["vocab"][:inner]}
        if len(ranks) != inner:
            raise ValueError("tekken vocabulary has duplicate byte strings")
        self.enc = tiktoken.Encoding("tekken", pat_str=cfg["pattern"], mergeable_ranks=ranks, special_tokens={})
        self.version = cfg.get("version")
        self.n_special = n_special
        self.n_ranks = inner

    def count_texts(self, texts: Sequence[str], special: bool | None = None) -> list[int]:
        if not len(texts):
            return []
        return [len(t) for t in self.enc.encode_ordinary_batch(list(texts), num_threads=NUM_THREADS)]

    def count_text(self, text: str) -> int:
        return self.count_texts([text])[0]

    def count_chats(self, chats: Sequence[list[dict]]) -> list[int]:
        flat, spans = [], []
        for messages in chats:
            start = len(flat)
            for m in messages:
                if m["role"] not in ("system", "user"):
                    raise ValueError(f"unsupported role for the tekken count: {m['role']!r}")
                flat.append(m["content"])
            spans.append((start, len(flat)))
        counts = self.count_texts(flat)
        out = []
        for (a, b), messages in zip(spans, chats):
            out.append(1 + sum(2 + counts[a + i] for i in range(len(messages))))   # 1 = BOS
        return out


class O200kTok:
    """tiktoken ``o200k_base``: content tokens only, no per-message overhead (an estimate for gpt-6.2-sol)."""

    name = "o200k_base"

    def __init__(self):
        import tiktoken

        self.enc = tiktoken.get_encoding("o200k_base")

    def count_texts(self, texts: Sequence[str], special: bool | None = None) -> list[int]:
        if not len(texts):
            return []
        return [len(t) for t in self.enc.encode_ordinary_batch(list(texts), num_threads=NUM_THREADS)]

    def count_text(self, text: str) -> int:
        return self.count_texts([text])[0]

    def count_chats(self, chats: Sequence[list[dict]]) -> list[int]:
        flat, spans = [], []
        for messages in chats:
            start = len(flat)
            flat.extend(m["content"] for m in messages)
            spans.append((start, len(flat)))
        counts = self.count_texts(flat)
        return [sum(counts[a:b]) for a, b in spans]


_CACHE: dict[str, object] = {}


def get_tok(key: str):
    """The counter for a registry key: ``qwen35_27b``, ``gptoss_120b``, ``mistral_small_2506``,
    ``qwen3_embedding_4b`` (plain text plus the appended end-of-text token), or ``o200k_base``."""
    if key not in _CACHE:
        if key == "o200k_base":
            _CACHE[key] = O200kTok()
        elif key == "mistral_small_2506":
            _CACHE[key] = TekkenTok(key)
        elif key == "qwen3_embedding_4b":
            _CACHE[key] = HFTok(key, add_special_tokens=True)
        elif key in ("qwen35_27b", "gptoss_120b"):
            _CACHE[key] = HFTok(key, JUDGE_BY_KEY[key].chat_kwargs)
        else:
            raise KeyError(key)
    return _CACHE[key]


def tokenizer_provenance() -> dict:
    """Repo, revision, and file digests for each counter, plus library versions."""
    import tiktoken
    import tokenizers
    import transformers

    prov = {k: {"repo": r, "revision": rev, "files": file_digests(k)} for k, (r, rev, _) in TOKENIZER_REPOS.items()}
    prov["o200k_base"] = {"library": f"tiktoken {tiktoken.__version__}"}
    prov["libraries"] = {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                         "tiktoken": tiktoken.__version__}
    return prov
