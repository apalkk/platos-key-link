"""Evaluation loop: equal-length batches -> greedy decode -> one scored raw row per item."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from keylink.hf import LM, Injection, greedy_decode
from keylink.metrics import is_correct

OUTPUT_FIELDS = ("gen_ids", "gen_text", "correct", "pool_logits", "pool_correct")


@dataclass
class Batch:
    """input_ids: LongTensor [B, T] (equal-length prompts); injection: None or for the same B rows.

    meta: one dict per row. Required: "item_id", "answer". Optional: "alt_answers" {name: str},
    "pool_first_ids" list[int] with "answer_first_id" int (restricted choice over the pool).
    """

    input_ids: torch.Tensor
    injection: Injection | None
    meta: list[dict]


def _pool_fields(logits: torch.Tensor, meta: dict) -> dict:
    """pool_logits (floats in pool order) and pool_correct from one row's first-step logits [V].

    pool_correct is True iff the answer's first token has a strictly larger logit than every other pool
    entry (a tie counts as wrong).
    """
    pool, ans = meta["pool_first_ids"], meta.get("answer_first_id")
    assert ans is not None, f"item {meta['item_id']!r}: pool_first_ids given without answer_first_id"
    assert len(pool) >= 2 and len(set(pool)) == len(pool), f"item {meta['item_id']!r}: pool ids must be >= 2 distinct ids"
    assert ans in pool, f"item {meta['item_id']!r}: answer_first_id {ans} is not in pool_first_ids"
    assert all(0 <= i < logits.shape[0] for i in pool), f"item {meta['item_id']!r}: pool id outside the vocabulary"
    pl = logits[torch.tensor(pool)]
    a = pool.index(ans)
    others = torch.cat([pl[:a], pl[a + 1:]])
    return {"pool_logits": pl.tolist(), "pool_correct": bool(pl[a] > others.max())}


def run_rows(lm: LM, batches: Iterable[Batch], n_new: int = 6, extra: dict | None = None) -> list[dict]:
    """Decode every batch and return one raw row per item, in batch order.

    Row = extra + meta (minus pool_first_ids) + gen_ids, gen_text, correct, correct_<name> per alt answer,
    and pool_logits, pool_correct when the row has a pool. A key in both extra and meta must have the same
    value; no meta or extra key may shadow an output field. Full-vocabulary logits are reduced to the pool
    entries immediately and never kept.
    """
    extra = dict(extra or {})
    rows: list[dict] = []
    for batch in batches:
        B = batch.input_ids.shape[0]
        assert len(batch.meta) == B, f"batch has {B} rows but {len(batch.meta)} meta dicts"
        out = greedy_decode(lm, batch.input_ids, n_new=n_new, injection=batch.injection)
        for i, meta in enumerate(batch.meta):
            assert "item_id" in meta and "answer" in meta, f"meta row {i} lacks item_id or answer: {sorted(meta)}"
            kept = {k: v for k, v in meta.items() if k != "pool_first_ids"}
            alts = meta.get("alt_answers", {})
            new_fields = set(OUTPUT_FIELDS) | {f"correct_{name}" for name in alts}
            clash = {k for k in kept.keys() & extra.keys() if kept[k] != extra[k]} | ((kept.keys() | extra.keys()) & new_fields)
            assert not clash, f"item {meta['item_id']!r}: meta/extra keys {sorted(clash)} conflict with other row fields"
            gen_ids = out.new_ids[i].tolist()
            gen_text = lm.tok.decode(gen_ids, skip_special_tokens=True)
            row = {**extra, **kept, "gen_ids": gen_ids, "gen_text": gen_text,
                   "correct": is_correct(gen_text, meta["answer"])}
            for name, alt in alts.items():
                row[f"correct_{name}"] = is_correct(gen_text, alt)
            if "pool_first_ids" in meta:
                row.update(_pool_fields(out.first_logits[i], meta))
            rows.append(row)
        del out  # drop the [B, V] first-step logits before the next batch
    return rows
