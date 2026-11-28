"""WikiText-103 map-fitting text: download, detokeniser, passages and fit-position selection.

The text is the train split of WikiText-103 (raw), two parquet files fetched from the Hugging Face Hub on first use
(``ensure_wikitext``). Candidate positions are positions 1..passage_tokens of every passage; position 0 (the prefix P)
is never a candidate. ``select_positions`` is a pure function on arrays so it can be tested without a model.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILES = {  # file name -> sha256
    "train-00000-of-00002.parquet": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "train-00001-of-00002.parquet": "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**24), b""):
            h.update(block)
    return h.hexdigest()


def ensure_wikitext(root: Path) -> None:
    """Download the WikiText-103 (raw) train parquet files into `root` unless they are there already.

    Each file comes from the dataset repository WIKITEXT_REPO at WIKITEXT_REVISION (through the Hugging Face Hub
    cache), is checked against its sha256 and is then copied into `root`.
    """
    root = Path(root)
    missing = [name for name in WIKITEXT_FILES if not (root / name).is_file()]
    if not missing:
        return
    from huggingface_hub import hf_hub_download  # deferred: only needed for the first download

    root.mkdir(parents=True, exist_ok=True)
    for name in missing:
        src = Path(hf_hub_download(WIKITEXT_REPO, f"wikitext-103-raw-v1/{name}", repo_type="dataset",
                                   revision=WIKITEXT_REVISION))
        tmp = root / f".{name}.partial"
        shutil.copyfile(src, tmp)
        sha = _sha256(tmp)
        if sha != WIKITEXT_FILES[name]:
            tmp.unlink()
            raise ValueError(f"{name}: sha256 {sha}, expected {WIKITEXT_FILES[name]}")
        os.replace(tmp, root / name)


def detokenize(text: str) -> str:
    """Standard WikiText detokeniser (lm-evaluation-harness ``wikitext_detokenizer``, rule for rule)."""
    s = text
    # contractions
    s = s.replace("s '", "s'")
    s = re.sub(r"/' [0-9]/", r"/'[0-9]/", s)
    # number separators
    s = s.replace(" @-@ ", "-")
    s = s.replace(" @,@ ", ",")
    s = s.replace(" @.@ ", ".")
    # punctuation
    s = s.replace(" : ", ": ")
    s = s.replace(" ; ", "; ")
    s = s.replace(" . ", ". ")
    s = s.replace(" ! ", "! ")
    s = s.replace(" ? ", "? ")
    s = s.replace(" , ", ", ")
    # double brackets
    s = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", s)
    s = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", s)
    s = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", s)
    s = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', s)
    s = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", s)
    # miscellaneous
    s = s.replace("= = = =", "====")
    s = s.replace("= = =", "===")
    s = s.replace("= =", "==")
    s = s.replace(" " + chr(176) + " ", chr(176))
    s = s.replace(" \n", "\n")
    s = s.replace("\n ", "\n")
    s = s.replace(" N ", " 1 ")
    s = s.replace(" 's", "'s")
    return s


def _is_paragraph(row: str) -> bool:
    """False for empty rows and for title / heading rows (`` = Title = ``, `` = = Section = = ``)."""
    t = row.strip()
    return bool(t) and not (t.startswith("=") and t.endswith("="))


class _Rows:
    """Random access to the ``text`` column of the train parquet files, one row group at a time (the files are
    downloaded first if they are missing, see ensure_wikitext)."""

    def __init__(self, root: Path) -> None:
        ensure_wikitext(root)
        files = sorted(root.glob("train-*.parquet"))
        assert files, f"no train-*.parquet files under {root}"
        self.files = [pq.ParquetFile(f) for f in files]
        groups = [(fi, g) for fi, pf in enumerate(self.files) for g in range(pf.metadata.num_row_groups)]
        sizes = [self.files[fi].metadata.row_group(g).num_rows for fi, g in groups]
        self.groups = groups
        self.starts = np.concatenate([[0], np.cumsum(sizes)])        # [n_groups + 1] global row offsets
        self.n_rows = int(self.starts[-1])

    def read(self, rows: np.ndarray) -> list[str]:
        """Texts of the global row indices ``rows`` [k], in the given order (each row group read once)."""
        assert rows.ndim == 1 and (rows >= 0).all() and (rows < self.n_rows).all(), "row index out of range"
        gi = np.searchsorted(self.starts, rows, side="right") - 1
        out = [""] * len(rows)
        for g in np.unique(gi):
            sel = np.flatnonzero(gi == g)
            fi, rg = self.groups[g]
            col = self.files[fi].read_row_group(rg, columns=["text"]).column("text")
            for k, t in zip(sel, col.take(rows[sel] - self.starts[g]).to_pylist(), strict=True):
                out[k] = t
        return out


def load_passages(cfg: Any, tok: PreTrainedTokenizerFast, P: int) -> torch.Tensor:
    """``cfg.fit.n_passages`` passages as LongTensor [n_passages, passage_tokens + 1]; column 0 is P.

    Paragraph rows are visited in a seeded random order (a permutation of row indices, ``cfg.fit.seed``);
    headings and empty rows are skipped; each row is detokenised and stripped, rows with fewer than
    ``passage_tokens`` tokens are skipped, and a passage is the first ``passage_tokens`` tokens.
    """
    n_target, L = int(cfg.fit.n_passages), int(cfg.fit.passage_tokens)
    assert n_target > 0 and L > 0, f"need positive n_passages and passage_tokens, got {n_target}, {L}"
    raw = Path(cfg.fit.raw)
    rows = _Rows(raw if raw.is_absolute() else cfg.path("root") / raw)
    order = np.random.default_rng(cfg.fit.seed).permutation(rows.n_rows)
    passages: list[list[int]] = []
    pos = 0
    while len(passages) < n_target:
        if pos >= rows.n_rows:
            raise RuntimeError(f"only {len(passages)} of {n_target} paragraphs with >= {L} tokens in {rows.n_rows} rows")
        k = min(rows.n_rows - pos, max(64, 4 * (n_target - len(passages))))   # read size only; not the result
        texts = rows.read(order[pos:pos + k])
        pos += k
        paras = [detokenize(t).strip() for t in texts if _is_paragraph(t)]
        if not paras:
            continue
        for ids in tok(paras, add_special_tokens=False)["input_ids"]:
            if len(ids) >= L:
                passages.append([P] + ids[:L])
                if len(passages) == n_target:
                    break
    out = torch.tensor(passages, dtype=torch.long)
    assert out.shape == (n_target, L + 1)
    assert bool((out[:, 1:] != P).all()), "the prefix token P occurs inside a passage"
    return out


def select_positions(norms: dict[str, np.ndarray], token_ids: np.ndarray, cfg: Any) -> dict[str, Any]:
    """Choose fit and holdout positions from the candidate list (in this order: outlier, cap, sample).

    norms: {model_key: [n_cand, n_grid_layers]} state norms of every candidate; token_ids: [n_cand].
    (1) drop a candidate whose norm exceeds ``fit.outlier_factor`` x that layer's median (over all
    candidates) at any layer in any model; (2) keep at most ``fit.token_cap`` candidates per token id,
    chosen at random (``token_cap: null`` disables the cap); (3) sample ``n_positions`` fit and a further
    ``n_holdout`` holdout candidates without replacement. If fewer than their sum remain, both shrink in
    proportion and ``stats["shrunk"]`` is True. Returns ``{"fit": idx, "holdout": idx, "stats": {...}}``,
    idx sorted int64 arrays of candidate indices; all randomness comes from ``fit.seed``.
    """
    fc = cfg.fit
    tid = np.asarray(token_ids)
    assert tid.ndim == 1 and np.issubdtype(tid.dtype, np.integer), f"token_ids must be a 1-D int array, got {tid.shape} {tid.dtype}"
    n_cand = len(tid)
    assert norms, "norms is empty"
    assert fc.outlier_factor > 0, f"fit.outlier_factor must be positive, got {fc.outlier_factor}"
    n_req_fit, n_req_hold = int(fc.n_positions), int(fc.n_holdout)
    assert n_req_fit > 0 and n_req_hold >= 0, f"bad sizes n_positions={n_req_fit}, n_holdout={n_req_hold}"
    rng = np.random.default_rng(fc.seed)

    outlier = np.zeros(n_cand, dtype=bool)
    medians, n_outlier_by_model = {}, {}
    for key in sorted(norms):
        a = np.asarray(norms[key], dtype=np.float64)
        assert a.ndim == 2 and a.shape[0] == n_cand and a.shape[1] >= 1, \
            f"norms[{key!r}] has shape {a.shape}; expected [{n_cand}, n_grid_layers]"
        assert np.isfinite(a).all(), f"norms[{key!r}] has non-finite values"
        med = np.median(a, axis=0)                                           # [n_grid_layers]
        out_k = (a > fc.outlier_factor * med).any(axis=1)                    # [n_cand]
        medians[key] = [float(m) for m in med]
        n_outlier_by_model[key] = int(out_k.sum())
        outlier |= out_k
    survivors = np.flatnonzero(~outlier)

    if fc.token_cap is None:
        kept = survivors
    else:
        assert fc.token_cap > 0, f"fit.token_cap must be positive or null, got {fc.token_cap}"
        perm = survivors[rng.permutation(len(survivors))]
        order = np.argsort(tid[perm], kind="stable")
        sorted_ids = tid[perm][order]
        new_group = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]
        group_start = np.flatnonzero(new_group)
        rank = np.arange(len(sorted_ids)) - np.repeat(group_start, np.diff(np.r_[group_start, len(sorted_ids)]))
        kept = np.sort(perm[order[rank < fc.token_cap]])
    n_after_cap = len(kept)

    shrunk = n_after_cap < n_req_fit + n_req_hold
    if shrunk:
        n_fit = n_after_cap * n_req_fit // (n_req_fit + n_req_hold)
        n_hold = n_after_cap - n_fit
    else:
        n_fit, n_hold = n_req_fit, n_req_hold
    assert n_fit > 0, f"no fit positions left ({n_cand} candidates, {int(outlier.sum())} outliers, {n_after_cap} after cap)"
    pick = kept[rng.permutation(n_after_cap)[:n_fit + n_hold]]
    stats = dict(n_cand=n_cand, n_outlier=int(outlier.sum()), n_outlier_by_model=n_outlier_by_model,
                 n_capped=int(len(survivors) - n_after_cap), n_after_cap=n_after_cap,
                 n_fit=n_fit, n_holdout=n_hold, n_fit_requested=n_req_fit, n_holdout_requested=n_req_hold,
                 shrunk=bool(shrunk), layer_medians=medians,
                 outlier_factor=float(fc.outlier_factor), token_cap=fc.token_cap, seed=fc.seed)
    return {"fit": np.sort(pick[:n_fit]).astype(np.int64), "holdout": np.sort(pick[n_fit:]).astype(np.int64),
            "stats": stats}
