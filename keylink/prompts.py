"""Token-id prompt assembly, slot positions and length buckets.

Prompts are built from separately tokenised pieces, never by re-tokenising a joined string:

- ``msg_ids = tok(message)``, ``qry_ids = tok(" " + query)``, both with ``add_special_tokens=False``;
- text prompt ``[P] + msg_ids + qry_ids``; no-message prompt ``[P] + qry_ids``; sender input ``[P] + msg_ids``;
- link prompt ``[P] + [filler] * n + qry_ids``; the slots are positions ``1..n``.

P is the model's prefix id (``LM.prefix_id``) and is never a slot. The same ``qry_ids`` appear in every
condition, so prompts of one item differ only before the query.
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Enc:
    """One item under one tokenizer: message token ids and query token ids (query tokenised with a leading space)."""

    msg_ids: list[int]
    qry_ids: list[int]


def _ids(tok: Any, text: str) -> list[int]:
    """Token ids of `text` with add_special_tokens=False."""
    return list(tok(text, add_special_tokens=False).input_ids)


def encode(tok: Any, message: str, query: str) -> Enc:
    """msg_ids = tok(message), qry_ids = tok(" " + query); both pieces must be non-empty and unpadded by whitespace."""
    for name, s in (("message", message), ("query", query)):
        assert isinstance(s, str) and s and s == s.strip(), f"{name} must be a non-empty string without surrounding whitespace, got {s!r}"
    e = Enc(msg_ids=_ids(tok, message), qry_ids=_ids(tok, " " + query))
    assert e.msg_ids and e.qry_ids, f"empty tokenisation of message {message!r} or query {query!r}"
    return e


def text_ids(P: int, e: Enc) -> list[int]:
    """Text prompt [P] + msg_ids + qry_ids (the ceiling condition)."""
    return [P] + e.msg_ids + e.qry_ids


def nomsg_ids(P: int, e: Enc) -> list[int]:
    """No-message prompt [P] + qry_ids (the floor condition)."""
    return [P] + e.qry_ids


def sender_ids(P: int, e: Enc) -> list[int]:
    """Sender input [P] + msg_ids; its positions 1..n are the states that get sent."""
    return [P] + e.msg_ids


def link_ids(P: int, e: Enc, filler_id: int, n_slots: int | None = None) -> list[int]:
    """Link prompt [P] + [filler_id] * n + qry_ids, with n = n_slots (default len(e.msg_ids)), n >= 1."""
    n = len(e.msg_ids) if n_slots is None else n_slots
    assert isinstance(n, int) and n >= 1, f"n_slots must be an int >= 1, got {n!r}"
    assert isinstance(filler_id, int) and filler_id >= 0, f"filler_id must be a token id, got {filler_id!r}"
    return [P] + [filler_id] * n + e.qry_ids


def slot_positions(n: int) -> list[int]:
    """Slot positions [1, ..., n] of a link prompt (position 0 is P and never a slot)."""
    assert isinstance(n, int) and n >= 1, f"slot count must be an int >= 1, got {n!r}"
    return list(range(1, n + 1))


def filler_id(tok: Any, P: int, spec: str) -> int:
    """Filler token id: P for spec "prefix", else the id of the literal string `spec`, which must be exactly one token."""
    if spec == "prefix":
        return P
    assert isinstance(spec, str) and spec, f"filler spec must be 'prefix' or a non-empty literal string, got {spec!r}"
    ids = _ids(tok, spec)
    assert len(ids) == 1, f"filler {spec!r} is {len(ids)} tokens {ids} under {tok.name_or_path!r}, must be exactly one"
    return ids[0]


def length_buckets(keys: Sequence[Hashable], batch_size: int) -> list[list[int]]:
    """Indices of `keys` grouped by identical key, each group cut into chunks of at most batch_size.

    Deterministic: groups in order of first appearance of their key, indices ascending within a group.
    Every index appears in exactly one chunk.
    """
    assert isinstance(batch_size, int) and batch_size >= 1, f"batch_size must be an int >= 1, got {batch_size!r}"
    groups: dict[Hashable, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    return [idx[s:s + batch_size] for idx in groups.values() for s in range(0, len(idx), batch_size)]
