"""Backbone adapters.

Every adapter is loaded with `load_model(...)` and exposes

    text, refine_events = model.answer(image_path, question, config=StepRefineConfig())

plus `model.forward_calls`, the number of language-model forward passes so far.
"""
import importlib
import sys
from pathlib import Path

ADAPTERS = {
    "llada-v": ("llada_v", "LLaDAV"),
    "llada-o": ("llada_o", "LLaDAO"),
    "dream-vl": ("dream_vl", "DreamVL"),
    "lavida": ("lavida", "LaViDa"),
}


def load_model(backbone, model_path, upstream_path=None, vision_tower=None, device="cuda:0"):
    """Load a backbone. `upstream_path` is the model's source code, added to `sys.path`."""
    if upstream_path:
        path = Path(upstream_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)
        sys.path.insert(0, str(path))
    module, name = ADAPTERS[backbone]
    adapter = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    return adapter(model_path, device, vision_tower)


def forbidden_tokens(tokenizer, vocab):
    """Special and end-of-turn tokens that should never be committed."""
    ids = set(getattr(tokenizer, "all_special_ids", ()))
    for name in ("eos_token_id", "bos_token_id", "pad_token_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            ids.add(value)
    for token in ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|eot_id|>"):
        value = tokenizer.convert_tokens_to_ids(token)
        if value is not None and value != getattr(tokenizer, "unk_token_id", None):
            ids.add(value)
    return tuple(sorted(i for i in ids if isinstance(i, int) and 0 <= i < vocab))
