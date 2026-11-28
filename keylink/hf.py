"""Hugging Face model access: loading, hidden-state extraction, injection and greedy decoding.

This is the only module that touches model internals.

Layer index l is the HF ``hidden_states`` index: h[0] is the output of ``model.model.embed_tokens`` and
h[l] (1 <= l <= n_blocks-1) is the output of ``model.model.layers[l-1]``, which is exactly what block l
reads. h[n_blocks] is post-final-norm and is never used. Injection at l overwrites h[l] through a forward
hook on embed_tokens (l = 0) or on layers[l-1] (l >= 1); every later block runs unchanged.
Works for Qwen2ForCausalLM and LlamaForCausalLM (transformers 5.24: blocks return a plain tensor, the cache
kwarg is ``cache``).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from keylink.config import model_dir

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
ENDOFTEXT = "<|endoftext|>"


@dataclass
class LM:
    """A frozen causal LM (eval mode, no grad) with its fast tokenizer and the facts the link needs."""

    key: str
    model: Any
    tok: Any
    n_blocks: int
    d_model: int
    prefix_id: int
    device: torch.device
    dtype: torch.dtype


@dataclass
class Injection:
    """Replacement states for one full forward pass.

    positions: LongTensor [B, n] (per row) or [n] (the same positions for every row); all >= 1, distinct per row.
    vectors:   {layer: Tensor [B, n, d]} (the link uses one layer). Any float dtype and device: the hook casts
               to the residual's dtype and device.
    """

    positions: torch.Tensor
    vectors: dict[int, torch.Tensor]


@dataclass
class DecodeOut:
    """new_ids: LongTensor [B, n_new] on cpu; first_logits: float32 [B, V] on cpu (logits of the first new token)."""

    new_ids: torch.Tensor
    first_logits: torch.Tensor


def resolve_dtype(name: str) -> torch.dtype:
    """torch dtype for a cfg.dtype string ("float32", "float16", "bfloat16")."""
    assert name in DTYPES, f"cfg.dtype must be one of {sorted(DTYPES)}, got {name!r}"
    return DTYPES[name]


def prefix_id_of(tok: Any) -> int:
    """P: the tokenizer's BOS id if it has one, else the id of the single token <|endoftext|>."""
    if tok.bos_token_id is not None:
        return int(tok.bos_token_id)
    pid = tok.convert_tokens_to_ids(ENDOFTEXT)
    assert isinstance(pid, int) and tok.convert_ids_to_tokens(pid) == ENDOFTEXT, (
        f"tokenizer {tok.name_or_path!r} has no BOS and no single {ENDOFTEXT} token, so P is undefined")
    return pid


def wrap_lm(key: str, model: Any, tok: Any) -> LM:
    """Freeze `model` (eval, requires_grad False) and wrap it with `tok`; checks the Qwen2/Llama layout."""
    base = model.model
    n_blocks = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    assert len(base.layers) == n_blocks, f"{key}: {len(base.layers)} blocks in model.model.layers, config says {n_blocks}"
    assert base.embed_tokens.embedding_dim == d_model, f"{key}: embed_tokens width != hidden_size {d_model}"
    assert tok.is_fast, f"{key}: tokenizer {type(tok).__name__} is not a fast tokenizer"
    assert len(tok) <= model.config.vocab_size, f"{key}: tokenizer has {len(tok)} ids, model only {model.config.vocab_size} rows"
    model.eval().requires_grad_(False)
    p = next(model.parameters())
    return LM(key=key, model=model, tok=tok, n_blocks=n_blocks, d_model=d_model, prefix_id=prefix_id_of(tok),
              device=p.device, dtype=p.dtype)


def load_lm_dir(key: str, path: str | Path, dtype: torch.dtype, device: str | torch.device) -> LM:
    """Load the checkpoint and fast tokenizer in local directory `path` in `dtype`, directly onto `device`.

    The weights are materialised on `device` tensor by tensor (device_map {"": device}: one device, so no dispatch
    hooks), so the model in `dtype` is never staged whole in CPU RAM (the 7B in float32 is about 30 GB).
    """
    path = Path(path)
    assert path.is_dir(), f"model directory for {key!r} not found: {path}"
    dev = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=dtype, device_map={"": dev})
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    on = {t.device for t in [*model.parameters(), *model.buffers()]}
    assert len(on) == 1 and _same_device(next(iter(on)), dev), f"{key}: model tensors on {on}, asked for {dev}"
    lm = wrap_lm(key, model, tok)
    assert lm.dtype == dtype, f"{key}: loaded as {lm.dtype}, asked for {dtype}"
    return lm


def _same_device(a: torch.device, b: torch.device) -> bool:
    """a == b, with a bare "cuda" read as the current CUDA device."""
    if b.type == "cuda" and b.index is None and a.type == "cuda":
        return a.index == torch.cuda.current_device()
    return a == b


def load_lm(key: str, cfg: Any, device: str = "cuda:0") -> LM:
    """Load model `key` (keylink.config.model_dir: its local path, or its Hub snapshot) in cfg.dtype onto `device`."""
    path = model_dir(cfg, key, weights=True)
    assert path.is_absolute(), f"models.{key}: model directory must be absolute, got {path}"
    return load_lm_dir(key, path, resolve_dtype(cfg.dtype), device)


def _check_ids(lm: LM, input_ids: torch.Tensor) -> torch.Tensor:
    """Assert input_ids is LongTensor [B, T] with P at position 0 of every row; return it on lm.device."""
    assert isinstance(input_ids, torch.Tensor) and input_ids.dtype == torch.long and input_ids.dim() == 2, (
        f"input_ids must be a LongTensor [B, T], got {getattr(input_ids, 'dtype', type(input_ids))} "
        f"{tuple(getattr(input_ids, 'shape', ()))}")
    assert input_ids.shape[0] >= 1 and input_ids.shape[1] >= 1, f"empty input_ids {tuple(input_ids.shape)}"
    assert bool((input_ids[:, 0] == lm.prefix_id).all()), (
        f"{lm.key}: position 0 of every input must be P={lm.prefix_id}, got {input_ids[:, 0].tolist()}")
    return input_ids.to(lm.device)


def _check_layers(lm: LM, layers: Sequence[int]) -> list[int]:
    """Assert `layers` are distinct ints in 0..n_blocks-1 (never n_blocks: that entry is post-final-norm)."""
    layers = list(layers)
    assert layers, "no layers requested"
    assert len(set(layers)) == len(layers), f"duplicate layers {layers}"
    for l in layers:
        assert isinstance(l, int) and not isinstance(l, bool) and 0 <= l < lm.n_blocks, (
            f"{lm.key}: layer {l!r} outside 0..{lm.n_blocks - 1}")
    return layers


@torch.no_grad()
def get_states(lm: LM, input_ids: torch.Tensor, layers: Sequence[int]) -> dict[int, torch.Tensor]:
    """h[l] for each requested l: {l: Tensor [B, T, d]} in the model dtype on lm.device (one forward pass)."""
    layers = _check_layers(lm, layers)
    ids = _check_ids(lm, input_ids)
    hs = lm.model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
    assert len(hs) == lm.n_blocks + 1, f"{lm.key}: {len(hs)} hidden states, expected {lm.n_blocks + 1}"
    return {l: hs[l] for l in layers}


def _check_injection(lm: LM, injection: Injection) -> torch.Tensor:
    """Validate `injection` against `lm`; return its positions as LongTensor [B, n]."""
    pos, vectors = injection.positions, injection.vectors
    assert isinstance(pos, torch.Tensor) and pos.dtype in (torch.int32, torch.int64) and pos.dim() in (1, 2), (
        f"Injection.positions must be an integer tensor [B, n] or [n], got {getattr(pos, 'dtype', type(pos))}")
    assert vectors, "Injection.vectors is empty"
    _check_layers(lm, list(vectors))
    shapes = {l: tuple(v.shape) for l, v in vectors.items()}
    assert len(set(shapes.values())) == 1, f"vectors of every layer must have the same shape [B, n, d], got {shapes}"
    v0 = next(iter(vectors.values()))
    assert v0.dim() == 3 and v0.shape[2] == lm.d_model and all(v.is_floating_point() for v in vectors.values()), (
        f"{lm.key}: vectors must be float [B, n, {lm.d_model}], got {shapes}")
    B, n = v0.shape[0], v0.shape[1]
    assert B >= 1 and n >= 1, f"empty injection {shapes}"
    pos = pos.long().cpu()
    if pos.dim() == 1:
        pos = pos.unsqueeze(0).expand(B, -1)
    assert tuple(pos.shape) == (B, n), f"positions {tuple(injection.positions.shape)} do not match vectors [B, n] = {(B, n)}"
    assert bool((pos >= 1).all()), f"injection positions must be >= 1 (position 0 is P), got min {int(pos.min())}"
    srt = pos.sort(dim=1).values
    assert bool((srt[:, 1:] > srt[:, :-1]).all()), "injection positions must be distinct within each row"
    return pos


@contextlib.contextmanager
def inject(lm: LM, injection: Injection) -> Iterator[dict[int, int]]:
    """Inside the with-block, every forward pass overwrites h[l] at the injection positions, for each layer l.

    Valid only around a full forward pass that starts at position 0 on an empty cache (a prefill, or a
    use_cache=False pass): a pre-hook on the decoder stack asserts that, and each layer hook asserts the call's
    batch size equals B and T > max position. Hooks are registered with prepend=True (so output_hidden_states
    reports the injected values) and are all removed on exit, also when an exception is raised.
    Yields {layer: number of forward calls modified so far}.
    """
    pos = _check_injection(lm, injection)
    B, need_T = pos.shape[0], int(pos.max()) + 1
    rows = torch.arange(B).unsqueeze(1)  # [B, 1]
    calls = {l: 0 for l in injection.vectors}
    base = lm.model.model

    def guard(module: Any, args: tuple, kwargs: dict) -> None:
        for name in ("cache", "past_key_values"):
            cache = kwargs.get(name)
            assert cache is None or cache.get_seq_length() == 0, (
                "inject() is only valid for a full prefill on an empty cache (positions would be chunk-relative)")
        pids = kwargs.get("position_ids")
        assert pids is None or bool((pids[..., 0] == 0).all()), "inject() needs position ids starting at 0"
        assert 0 not in calls or kwargs.get("inputs_embeds") is None, "a layer-0 injection never fires with inputs_embeds"

    def make_hook(layer: int, vec: torch.Tensor):
        def hook(module: Any, args: tuple, out: Any) -> torch.Tensor:
            assert isinstance(out, torch.Tensor) and out.dim() == 3, (
                f"expected a plain [B, T, d] tensor from {type(module).__name__}, got {type(out).__name__}")
            assert out.shape[0] == B, f"injection built for batch size {B}, forward call has {out.shape[0]}"
            assert out.shape[1] >= need_T, f"sequence length {out.shape[1]} does not cover position {need_T - 1}"
            h = out.clone()
            h[rows.to(h.device), pos.to(h.device)] = vec.to(device=h.device, dtype=h.dtype)
            calls[layer] += 1
            return h
        return hook

    handles = []
    try:
        handles.append(base.register_forward_pre_hook(guard, with_kwargs=True, prepend=True))
        for layer, vec in injection.vectors.items():
            target = base.embed_tokens if layer == 0 else base.layers[layer - 1]
            handles.append(target.register_forward_hook(make_hook(layer, vec), prepend=True))
        yield calls
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def greedy_decode(lm: LM, input_ids: torch.Tensor, n_new: int = 6, injection: Injection | None = None) -> DecodeOut:
    """Greedy decoding of exactly n_new tokens for an equal-length batch input_ids [B, T] (no attention mask).

    One prefill on the full prompt with the injection hooks active and use_cache=True, then n_new - 1
    single-token steps through the cache with the hooks removed (the injection persists in the KV cache).
    """
    assert isinstance(n_new, int) and n_new >= 1, f"n_new must be an int >= 1, got {n_new!r}"
    ids = _check_ids(lm, input_ids)
    if injection is None:
        out = lm.model(input_ids=ids, use_cache=True, logits_to_keep=1)
    else:
        with inject(lm, injection) as calls:
            out = lm.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        assert all(c == 1 for c in calls.values()), f"injection hooks fired {calls} times in the prefill, expected 1 each"
    logits = out.logits[:, -1]
    first_logits = logits.float().cpu()
    cache = out.cache
    nxt = logits.argmax(-1, keepdim=True)
    new = [nxt]
    for _ in range(n_new - 1):
        out = lm.model(input_ids=nxt, cache=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        new.append(nxt)
    new_ids = torch.cat(new, dim=1).cpu()
    assert tuple(new_ids.shape) == (ids.shape[0], n_new)
    return DecodeOut(new_ids=new_ids, first_logits=first_logits)
