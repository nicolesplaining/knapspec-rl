# longctx.py
# Long-context prompts pulled directly from HF (no local data/ files needed),
# truncated to a target token budget. This is the regime KnapSpec targets and
# where the proxy (TPT) and real throughput diverge most, so it's the decisive
# setting for the reranking hypothesis.

from typing import List

from datasets import load_dataset


# name -> (hf_repo, config, split, text_field)
_SOURCES = {
    "govreport": ("ccdv/govreport-summarization", None, "test", "report"),
    "pg19": ("pg19", None, "test", "text"),
}

_SUMM_TEMPLATE = "Summarize the following text:\n\n{body}\n\nSummary:"


def build_longctx_prompts(tok, name: str, num_prompts: int,
                          target_tokens: int = 8000) -> List[str]:
    """Return `num_prompts` prompts whose tokenized length is ~target_tokens.

    The document body is truncated to target_tokens (minus a margin for the
    instruction wrapper) by tokenizing, slicing, and decoding.
    """
    if name not in _SOURCES:
        raise ValueError(f"unknown longctx source {name!r}; choose from {list(_SOURCES)}")
    repo, config, split, field = _SOURCES[name]

    ds = load_dataset(repo, config, split=split, streaming=True) if config \
        else load_dataset(repo, split=split, streaming=True)

    body_budget = max(256, target_tokens - 32)  # leave room for the wrapper
    prompts: List[str] = []
    for row in ds:
        text = (row.get(field) or "").strip()
        if not text:
            continue
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) < body_budget:
            continue  # skip docs too short to reach the target context
        body = tok.decode(ids[:body_budget], skip_special_tokens=True)
        prompts.append(_SUMM_TEMPLATE.format(body=body))
        if len(prompts) >= num_prompts:
            break

    if not prompts:
        raise RuntimeError(
            f"no documents in {repo} reached {body_budget} tokens; lower --longctx-tokens")
    return prompts
