# Aligned entity scoring (for backbones other than Llama-3.1)
"""
The original pipeline scores an entity inside a context as log P(tokens[ctx_len:]),
with ctx_len = len(tokenize(prefix)). With a trailing space in the prefix this skips the
first entity token (e.g. "▁tr"), while the PMI prior log P(entity | BOS) is computed on
"<bos>" + entity (two BOS tokens, first entity token without its leading-space form).
On Llama-3.1 this mismatch is small (PMI-gap std ~7 nats), on Mistral-7B-v0.3 it makes
the PMI score extremely noisy (std ~40 nats), so no entity-independent rule can be learned.

Aligned scoring (enabled with --aligned_scoring) fixes both sides consistently:
  * in context : score every token after the longest common token prefix of
                 tokenize(prefix) and tokenize(prefix + entity)  (first entity token included)
  * prior      : log P(those same entity tokens | single BOS), the entity tokens being
                 obtained with a canonical prefix (see entity_tokens) -> generate_priors.py --aligned
Llama-3.1 keeps the original (paper) protocol so its numbers stay comparable to the paper.
"""

ALIGNED_SCORING = False


def set_aligned_scoring(flag: bool):
    global ALIGNED_SCORING
    ALIGNED_SCORING = bool(flag)


def common_prefix_len(a, b) -> int:
    k = 0
    n = min(len(a), len(b))
    while k < n and a[k] == b[k]:
        k += 1
    return k


def entity_start(prefix_ids, full_ids) -> int:
    """Index of the first entity token in full_ids (>= 1 so BOS is never scored)."""
    return max(1, min(common_prefix_len(prefix_ids, full_ids), len(full_ids) - 1))


def canonical_prefix(contexts) -> str:
    """Dummy prefix for the prior: ends with a space iff most real prefixes end with whitespace
    (decides whether the first entity token carries its leading-space piece, e.g. '▁tr')."""
    pre = [c.split("[MASK]")[0] for c in contexts if "[MASK]" in c]
    sp = sum(1 for p in pre if p[-1:].isspace())
    return "A " if pre and sp * 2 >= len(pre) else "A"


def entity_tokens(tokenizer, entity: str, dummy_prefix: str):
    """Entity token ids as they appear after the canonical prefix."""
    p = tokenizer(dummy_prefix)["input_ids"]
    f = tokenizer(dummy_prefix + entity)["input_ids"]
    return f[entity_start(p, f):]
