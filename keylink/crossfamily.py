"""The link between two model families with different tokenizers. scripts/run_link_crossfamily.py runs it.

Pair: llama8 (meta-llama/Llama-3.1-8B) and q7 (Qwen/Qwen2.5-7B), both directions, llama8 -> q7 first. The experiment
is that of scripts/run_link.py with these two models; what differs from the same-tokenizer case is how fit positions
pair up and how prompts are counted.

Paired fit positions (the map is fitted on the last sub-token of each whitespace-delimited word):

- Passages: the WikiText paragraphs scripts/fit_map.py uses (load_passage_texts: keylink.data.wikitext's row reader,
  detokeniser, seeded row order and ">= fit.passage_tokens tokens" filter, under the tokenizer fit_map.py used), kept
  as text.
- Cut (cut_to_words): each paragraph is cut after a whole number of whitespace-delimited words, the largest number
  for which both tokenisations (add_special_tokens=False) have at most fit.passage_tokens tokens. Model input:
  [P] + tok(cut text), P the model's own prefix (keylink.hf.prefix_id_of: BOS 128000 for Llama, <|endoftext|> for
  Qwen). Position 0 is never a fit position.
- Pairing (final_tokens, pair_passage): words are the \\S+ spans of the cut text. For each word and tokenisation, the
  word-final token is the LAST token whose character span ends exactly at the word's last character (fast-tokenizer
  offsets; byte-level BPE can split one character into several tokens with the same end). A word is kept iff both
  tokenisations have one and neither breaks a rule; drop reasons, counted per tokenizer (a word can have several):
    no_end    no token ends exactly at the word's last character;
    straddle  the word-final token starts inside an earlier word (it covers non-whitespace text before the word);
    extends   the next token starts before the word's end, so the word's last character continues into a token that
              extends past the word.
  The candidate is (passage, word, position in [P_A] + ids_A, position in [P_B] + ids_B, token ids).

Fit cache (one forward pass per model; scripts/run_link_crossfamily.py --stage cache): every candidate's h[l] at the
grid layers, float16 memmaps <cache>/xfam/{A,B}.npy [n_cand, n_layers, d], plus norms. Selection as fit_map.py does it:
keylink.data.wikitext.select_positions on both models' norms (global outlier filter: a pair is dropped if either
model's state is an outlier at any grid layer, so pairs stay aligned), the token cap on the joint token type (the
(id_A, id_B) pair of the word-final tokens) and the seeded sample of fit.n_positions + fit.n_holdout pairs.
positions.json is written last and marks the cache complete (XCache reads it).

Prompts in the experiment (keylink.conditions.build_batches does almost all of it, see build_xbatches):
  link conditions (link, empty_slots, mean_only, wrong_message, shuffled_rotation, random_rotation, random_states):
      [P_B] + [filler_B] * n_A + qry_B, n_A = the SENDER's token count of the message, slots 1..n_A;
  self_link: [P_B] + [filler_B] * n_B + qry_B with the receiver's own states (its own tokenisation and count);
  text [P_B] + msg_B + qry_B, no_message [P_B] + qry_B. qry_B, the answer pools and scoring use the receiver's
  tokenizer; the wrong-message partner has the same token count under the sender's tokenizer (wrong_id_llama for a
  Llama sender, wrong_id for a Qwen sender); length buckets use the receiver prompt's real length (and n).
keylink.conditions asserts len(msg_B) == n_A for self_link (it assumes one tokenizer), so build_xbatches builds
self_link with ctx.sender = None, which makes keylink.conditions use the receiver's own count. Everything else is
build_batches unchanged. run_xcondition is keylink.runner.run_condition plus per-row token counts and prompt length.

Eligible layers ("20 percent depth or deeper", per model): la >= depth_min(blocks of the sender), lb >= depth_min(blocks
of the receiver), depth_min(n) = ceil(eligible_frac * n): 7 for Llama's 32 blocks, 6 for Qwen's 28.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from keylink.conditions import Ctx, build_batches
from keylink.data.madeup import first_token_id
from keylink.data.wikitext import _is_paragraph, _Rows, detokenize
from keylink.evalloop import Batch, run_rows
from keylink.hf import LM, get_states
from keylink.io import load_json, log, write_jsonl
from keylink.prompts import encode, length_buckets
from keylink.runner import MapStore, control_seed, dslug

WORD_RE = re.compile(r"\S+")
REASONS = ("no_end", "straddle", "extends")
FP16_MAX = float(torch.finfo(torch.float16).max)
SLOT_FROM_SENDER = ("link", "empty_slots", "mean_only", "wrong_message", "shuffled_rotation", "random_rotation",
                    "random_states")
FIT_SOURCE = "wikitext103 word-final pairs (keylink.crossfamily)"
READ_ROWS_BYTES = 2**28            # cache bytes read per step (256 MB)


def save_compact(path: Path, obj: Any) -> None:
    """JSON without indentation, written atomically (large arrays: candidates.json, positions.json)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    os.replace(tmp, path)


class Ticker:
    """log(msg) at most every `every` seconds (and always when forced): progress lines at least once a minute."""

    def __init__(self, every: float = 30.0) -> None:
        self.every = every
        self.t0 = self.last = time.time()

    def __call__(self, msg: str, force: bool = False) -> None:
        now = time.time()
        if force or now - self.last >= self.every:
            log(f"{msg} ({now - self.t0:.0f}s)")
            self.last = now


# ----------------------------------------------------------------------------- passages


def load_passage_texts(cfg: Any, tok: Any, P: int) -> tuple[list[str], Tensor]:
    """The paragraphs keylink.data.wikitext.load_passages picks, as text, and its passage tensor.

    The same code path, rule for rule (seeded row permutation cfg.fit.seed, headings and empty rows skipped,
    detokenised and stripped, rows with fewer than fit.passage_tokens tokens under `tok` skipped, the first
    fit.n_passages kept). Returns (texts, passages): passages is exactly what load_passages(cfg, tok, P) returns
    (LongTensor [n_passages, passage_tokens + 1], column 0 is P), so a test can compare the two.
    """
    n_target, L = int(cfg.fit.n_passages), int(cfg.fit.passage_tokens)
    assert n_target > 0 and L > 0, f"need positive n_passages and passage_tokens, got {n_target}, {L}"
    raw = Path(cfg.fit.raw)
    rows = _Rows(raw if raw.is_absolute() else cfg.path("root") / raw)
    order = np.random.default_rng(cfg.fit.seed).permutation(rows.n_rows)
    texts: list[str] = []
    passages: list[list[int]] = []
    pos = 0
    while len(passages) < n_target:
        if pos >= rows.n_rows:
            raise RuntimeError(f"only {len(passages)} of {n_target} paragraphs with >= {L} tokens in {rows.n_rows} rows")
        k = min(rows.n_rows - pos, max(64, 4 * (n_target - len(passages))))
        got = rows.read(order[pos:pos + k])
        pos += k
        paras = [detokenize(t).strip() for t in got if _is_paragraph(t)]
        if not paras:
            continue
        for para, ids in zip(paras, tok(paras, add_special_tokens=False)["input_ids"], strict=True):
            if len(ids) >= L:
                texts.append(para)
                passages.append([P] + ids[:L])
                if len(passages) == n_target:
                    break
    return texts, torch.tensor(passages, dtype=torch.long)


def word_spans(text: str) -> list[tuple[int, int]]:
    """Character spans [start, end) of the whitespace-delimited words of `text`."""
    return [m.span() for m in WORD_RE.finditer(text)]


def _offsets(tok: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(enc.input_ids), [(int(s), int(e)) for s, e in enc.offset_mapping]


def cut_to_words(text: str, toks: Sequence[Any], max_tokens: int) -> tuple[str, int]:
    """(text[:end of word k], k) for the largest k whose cut text has at most max_tokens tokens under every tokenizer.

    The count for each k is estimated from the full text's offsets (tokens ending at or before the word's end) and then
    checked by tokenising the cut text; k is lowered until the check passes.
    """
    spans = word_spans(text)
    assert spans, "a passage without words"
    w_end = np.array([e for _, e in spans])
    ok = np.ones(len(spans), dtype=bool)
    for tok in toks:
        _, offs = _offsets(tok, text)
        ends = np.maximum.accumulate(np.array([e for _, e in offs])) if offs else np.zeros(0, dtype=np.int64)
        ok &= np.searchsorted(ends, w_end, side="right") <= max_tokens
    k = int(np.argmin(ok)) if not ok.all() else len(spans)        # counts never decrease, so ok is True...False
    while k > 0:
        cut = text[:spans[k - 1][1]]
        if all(len(tok(cut, add_special_tokens=False).input_ids) <= max_tokens for tok in toks):
            return cut, k
        k -= 1
    raise ValueError(f"not even one word of {text[:60]!r}... fits in {max_tokens} tokens")


def final_tokens(text: str, offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]
                 ) -> list[tuple[int | None, str | None]]:
    """Per word span: (index of its word-final token, None) or (None, drop reason); see the module docstring."""
    last: dict[int, int] = {}
    for i, (s, e) in enumerate(offsets):
        if e > s:
            last[e] = i                              # the last token with this end wins
    out: list[tuple[int | None, str | None]] = []
    for ws, we in spans:
        i = last.get(we)
        if i is None:
            out.append((None, "no_end"))
            continue
        s = offsets[i][0]
        if s < ws and text[s:ws].strip():
            out.append((None, "straddle"))
        elif i + 1 < len(offsets) and offsets[i + 1][0] < we:
            out.append((None, "extends"))
        else:
            out.append((i, None))
    return out


@dataclass
class PassagePairs:
    """One cut passage under every tokenizer: ids (no prefix), the kept words and their word-final token indices."""

    text: str
    n_words: int
    ids: dict[str, list[int]]               # key -> token ids of `text` (without P)
    word: list[int]                         # indices (into word_spans(text)) of the kept words
    tok_index: dict[str, list[int]]         # key -> index in ids[key] of each kept word's final token
    drops: Counter                          # "<reason>:<key>" -> words with that problem
    n_dropped: int


def pair_passage(text: str, toks: Mapping[str, Any]) -> PassagePairs:
    """Word-final token pairs of `text` under the tokenizers `toks` ({key: tokenizer}), module docstring rules."""
    spans = word_spans(text)
    ids, finals = {}, {}
    for key, tok in toks.items():
        ids[key], offs = _offsets(tok, text)
        finals[key] = final_tokens(text, offs, spans)
    word: list[int] = []
    tok_index: dict[str, list[int]] = {key: [] for key in toks}
    drops: Counter = Counter()
    n_dropped = 0
    for w in range(len(spans)):
        bad = [f"{finals[key][w][1]}:{key}" for key in toks if finals[key][w][0] is None]
        if bad:
            drops.update(bad)
            n_dropped += 1
            continue
        word.append(w)
        for key in toks:
            tok_index[key].append(int(finals[key][w][0]))
    return PassagePairs(text=text, n_words=len(spans), ids=ids, word=word, tok_index=tok_index, drops=drops,
                        n_dropped=n_dropped)


@dataclass
class Candidates:
    """Every kept word pair of every passage. Positions index the model inputs [P_key] + ids[key] (so they are >= 1)."""

    keys: tuple[str, str]
    prefix: dict[str, int]
    texts: list[str]                         # cut passage texts
    ids: dict[str, list[list[int]]]          # key -> per passage [P] + token ids
    passage: np.ndarray                      # [N] passage index (non-decreasing)
    word: np.ndarray                         # [N] word index within the passage
    pos: dict[str, np.ndarray]               # key -> [N] position in that model's input
    tok_id: dict[str, np.ndarray]            # key -> [N] token id at that position
    stats: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.passage)

    def joint_ids(self) -> np.ndarray:
        """[N] int64: one id per distinct (tok_id[A], tok_id[B]) pair, the "token type" the token cap counts."""
        a, b = self.keys
        pairs = np.stack([self.tok_id[a], self.tok_id[b]], axis=1)
        return np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)

    def to_json(self) -> dict:
        return {"keys": list(self.keys), "prefix": self.prefix, "texts": self.texts, "ids": self.ids,
                "passage": self.passage.tolist(), "word": self.word.tolist(),
                "pos": {k: v.tolist() for k, v in self.pos.items()},
                "tok_id": {k: v.tolist() for k, v in self.tok_id.items()}, "stats": self.stats}

    def sha1(self) -> str:
        d = self.to_json()
        d.pop("stats")
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()


def build_candidates(paragraphs: Sequence[str], toks: Mapping[str, Any], prefix: Mapping[str, int],
                     max_tokens: int) -> Candidates:
    """Cut every paragraph to whole words within max_tokens tokens under both tokenizers, then pair word-final tokens.

    stats: passages, words, kept and dropped words, drops by reason and tokenizer, cut words (after the cut), passage
    token counts per model, kept pairs whose two word-final tokens have the same surface string.
    """
    keys = tuple(toks)
    assert len(keys) == 2 and keys[0] != keys[1], f"need two tokenizers, got {keys}"
    texts: list[str] = []
    ids: dict[str, list[list[int]]] = {k: [] for k in keys}
    passage, word = [], []
    pos: dict[str, list[int]] = {k: [] for k in keys}
    tok_id: dict[str, list[int]] = {k: [] for k in keys}
    drops: Counter = Counter()
    n_words = n_kept = n_dropped = n_cut_words = 0
    for p, para in enumerate(paragraphs):
        cut, k = cut_to_words(para, [toks[key] for key in keys], max_tokens)
        n_cut_words += len(word_spans(para)) - k
        pp = pair_passage(cut, toks)
        assert pp.n_words == k, f"passage {p}: {pp.n_words} words after the cut, expected {k}"
        texts.append(cut)
        for key in keys:
            P = int(prefix[key])
            assert P not in pp.ids[key], f"passage {p}: the prefix token {P} of {key} occurs inside the passage"
            assert 1 <= len(pp.ids[key]) <= max_tokens, f"passage {p}: {len(pp.ids[key])} {key} tokens"
            full = [P] + pp.ids[key]
            ids[key].append(full)
            for t in pp.tok_index[key]:
                pos[key].append(t + 1)
                tok_id[key].append(full[t + 1])
        passage += [p] * len(pp.word)
        word += pp.word
        drops.update(pp.drops)
        n_words += pp.n_words
        n_kept += len(pp.word)
        n_dropped += pp.n_dropped
    a, b = keys
    same = sum(toks[a].decode([x]) == toks[b].decode([y]) for x, y in zip(tok_id[a], tok_id[b], strict=True))
    stats = {"n_passages": len(texts), "max_tokens": max_tokens, "n_words": n_words, "n_kept": n_kept,
             "n_dropped": n_dropped, "drops": dict(sorted(drops.items())), "n_words_after_cut": n_cut_words,
             "passage_tokens": {k: {"min": min(map(len, ids[k])) - 1, "max": max(map(len, ids[k])) - 1,
                                    "mean": sum(map(len, ids[k])) / len(ids[k]) - 1} for k in keys},
             "same_surface_final_token": int(same),
             "rule": "kept iff both tokenisations have a word-final token (the last token ending exactly at the "
                     "word's last character) that neither starts inside an earlier word nor is followed by a token "
                     "starting inside the word"}
    return Candidates(keys=keys, prefix={k: int(v) for k, v in prefix.items()}, texts=texts, ids=ids,
                      passage=np.asarray(passage, dtype=np.int64), word=np.asarray(word, dtype=np.int64),
                      pos={k: np.asarray(v, dtype=np.int64) for k, v in pos.items()},
                      tok_id={k: np.asarray(v, dtype=np.int64) for k, v in tok_id.items()}, stats=stats)


# ----------------------------------------------------------------------------- fit cache


@torch.no_grad()
def write_pair_states(lm: LM, cands: Candidates, key: str, layers: Sequence[int], path: Path, batch_size: int,
                      label: str = "cache") -> np.ndarray:
    """One forward pass of `lm` over every passage ([P] + ids, batched by exact length, no padding): h[l] at every
    candidate's position for `key`, as a float16 memmap [n_cand, len(layers), d] at `path` (written to
    path + ".partial" and renamed when complete). Raises before casting if a state is not finite or exceeds the float16
    range. Returns the float32 state norms [n_cand, len(layers)]."""
    layers = list(layers)
    ids = cands.ids[key]
    assert ids and all(x[0] == lm.prefix_id for x in ids), f"{key}: passages must start with P={lm.prefix_id}"
    n_pass, N = len(ids), cands.n
    assert bool((np.diff(cands.passage) >= 0).all()), "candidates must be ordered by passage"
    starts = np.searchsorted(cands.passage, np.arange(n_pass + 1))
    pos = cands.pos[key]
    tmp = path.with_name(path.name + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(N, len(layers), lm.d_model))
    norms = np.full((N, len(layers)), np.nan, dtype=np.float32)
    buckets = length_buckets([len(x) for x in ids], batch_size)
    tick = Ticker()
    for b, idx in enumerate(buckets, 1):
        rows = np.concatenate([np.arange(starts[p], starts[p + 1]) for p in idx])
        if len(rows):
            st = get_states(lm, torch.tensor([ids[p] for p in idx], dtype=torch.long), layers)
            bi = np.concatenate([np.full(starts[p + 1] - starts[p], j) for j, p in enumerate(idx)])
            bi_t, pi_t = torch.from_numpy(bi).to(lm.device), torch.from_numpy(pos[rows]).to(lm.device)
            vals = torch.stack([st[l][bi_t, pi_t].float() for l in layers], dim=1)      # [k, n_layers, d]
            del st
            amax = vals.abs().amax(dim=-1)                                              # [k, n_layers]
            bad = ~torch.isfinite(amax) | (amax > FP16_MAX)
            if bool(bad.any()):
                r, li = (int(x) for x in bad.nonzero()[0])
                c = int(rows[r])
                raise ValueError(
                    f"{key}: state not representable in float16 (max |h| {amax[r, li].item():.6g} > {FP16_MAX:g} or "
                    f"not finite) at passage {cands.passage[c]}, position {pos[c]}, layer {layers[li]} "
                    f"(token {cands.tok_id[key][c]}); {int(bad.any(dim=1).sum())} candidates of this batch affected. "
                    "The cache cannot hold it; nothing was written as complete")
            norms[rows] = torch.linalg.vector_norm(vals, dim=-1).cpu().numpy()
            mm[rows] = vals.to(torch.float16).cpu().numpy()
        tick(f"{label} {key}: batch {b}/{len(buckets)}", force=b == len(buckets))
    assert np.isfinite(norms).all(), f"{key}: some candidate rows were never written"
    mm.flush()
    del mm
    os.replace(tmp, path)
    return norms


class XCache:
    """The cross-family fit cache in `dir` (scripts/run_link_crossfamily.py --stage cache): {key}.npy float16
    [n_cand, n_layers, d] with one row per candidate, and positions.json (written last: cache_id, settings, layers,
    shape, fit and holdout candidate indices). fit_rows has keylink.runner.FitCache's interface, so
    keylink.runner.MapStore.shuffled can fit the shuffled control from it."""

    def __init__(self, dir: Path) -> None:
        self.dir = Path(dir)
        pos_path = self.dir / "positions.json"
        if not pos_path.exists():
            raise FileNotFoundError(f"no complete cross-family fit cache in {self.dir} (positions.json missing); run "
                                    "scripts/run_link_crossfamily.py --stage cache")
        pos = load_json(pos_path)
        self.pos = pos
        self.cache_id: str = pos["cache_id"]
        self.settings: dict = pos["settings"]
        self.layers = [int(l) for l in pos["layers"]]
        self.fit_idx = np.asarray(pos["fit"]["cand"], dtype=np.int64)
        self.hold_idx = np.asarray(pos["holdout"]["cand"], dtype=np.int64)
        self.n_fit, self.n_holdout = len(self.fit_idx), len(self.hold_idx)
        assert (self.n_fit, self.n_holdout) == (int(pos["n_fit"]), int(pos["n_holdout"])), f"{pos_path}: bad counts"
        self.shape = {k: tuple(v) for k, v in pos["shape"].items()}

    def mm(self, key: str) -> np.ndarray:
        assert key in self.shape, f"model {key!r} is not in the cross-family cache (has {sorted(self.shape)})"
        mm = np.load(self.dir / f"{key}.npy", mmap_mode="r")
        assert mm.dtype == np.float16 and mm.shape == self.shape[key], (
            f"{self.dir / f'{key}.npy'} is {mm.dtype} {mm.shape}, positions.json says float16 {self.shape[key]}")
        return mm

    def fit_rows(self, key: str, layer: int) -> np.ndarray:
        """The fit rows of `key` at `layer`, in fit order: float16 [n_fit, d] (only that layer's slices are read)."""
        assert layer in self.layers, f"layer {layer} is not cached (cache layers {self.layers})"
        mm, li = self.mm(key), self.layers.index(layer)
        out = np.empty((self.n_fit, mm.shape[2]), dtype=np.float16)
        step = max(1, READ_ROWS_BYTES // (mm.shape[2] * 16))     # rows are strided: smaller steps, regular progress
        tick = Ticker()
        for r0 in range(0, self.n_fit, step):
            out[r0:r0 + step] = mm[self.fit_idx[r0:r0 + step], li]
            tick(f"reading {key} fit rows at layer {layer}: {min(r0 + step, self.n_fit)}/{self.n_fit}")
        return out

    def rows(self, key: str, layers: Sequence[int], device: torch.device | str, label: str = "fit") -> dict[int, Tensor]:
        """{l: float16 [n_fit + n_holdout, d] on `device`} (fit rows first, then holdout), reading every needed cache row
        once, whole rows in increasing order, ~256 MB at a time."""
        mm = self.mm(key)
        n_layers, d = mm.shape[1], mm.shape[2]
        bad = [l for l in layers if l not in self.layers]
        assert not bad, f"layers {bad} are not cached (cache layers {self.layers})"
        idx = np.concatenate([self.fit_idx, self.hold_idx])
        order = np.argsort(idx, kind="stable")
        srt = idx[order]
        out = {l: torch.empty(len(idx), d, dtype=torch.float16, device=device) for l in layers}
        step = max(1, READ_ROWS_BYTES // (n_layers * d * 2))
        tick = Ticker()
        for r0 in range(0, len(srt), step):
            blk = mm[srt[r0:r0 + step]]                                              # [k, n_layers, d]
            dest = torch.from_numpy(order[r0:r0 + step]).to(device)
            for l in layers:
                out[l][dest] = torch.from_numpy(np.ascontiguousarray(blk[:, self.layers.index(l)])).to(device)
            tick(f"{label}: reading {key} rows {min(r0 + step, len(srt))}/{len(srt)}", force=r0 + step >= len(srt))
        return out


class XMapStore(MapStore):
    """keylink.runner.MapStore for the cross-family pair: link maps from <maps_root>/generic/<A0>_<B0>/ (reversed for
    the reverse direction), the shuffled control fitted by MapStore.shuffled from the cross-family cache (cached under
    <maps_root>/shuffled/), the random control MapStore.random (random_map of the link map, seed cfg.fit.seed), exactly
    as scripts/run_link.py builds them."""

    def __init__(self, cfg: Any, device: str | torch.device, pair: tuple[str, str], maps_root: Path, cache_dir: Path,
                 smoke: bool = False) -> None:
        # MapStore.__init__ reads the fit pair from cfg.directions; the cross-family pair is another, so set the fields here.
        self.cfg = cfg
        self.device = torch.device(device)
        self.smoke = smoke
        self.pair = (str(pair[0]), str(pair[1]))
        self.generic_dir = Path(maps_root) / "generic" / dslug(self.pair)
        self.shuffled_dir = Path(maps_root) / "shuffled"
        self.seed = control_seed(cfg)
        self._cache: XCache | None = None
        self._cache_dir = Path(cache_dir)

    def link(self, d: tuple[str, str], la: int, lb: int):
        path = self.generic_path(d, la, lb)
        if not path.exists():
            raise FileNotFoundError(f"cross-family map {path} is missing; run scripts/run_link_crossfamily.py --stage fit"
                                    f"{' --smoke' if self.smoke else ''}")
        return super().link(d, la, lb)

    def cache(self) -> XCache:
        if self._cache is None:
            self._cache = XCache(self._cache_dir)
        return self._cache


# ----------------------------------------------------------------------------- eligibility and selection


def depth_min(n_blocks: int, frac: float) -> int:
    """Smallest layer at frac of the depth or deeper: ceil(frac * n_blocks) (7 for 32 blocks, 6 for 28 at 0.2)."""
    assert 0.0 <= frac <= 1.0 and n_blocks >= 1, f"bad frac {frac} or n_blocks {n_blocks}"
    return int(math.ceil(frac * n_blocks - 1e-9))


def is_eligible(p: tuple[int, int], mins: tuple[int, int]) -> bool:
    return p[0] >= mins[0] and p[1] >= mins[1]


def select_pair_x(counts: Mapping[tuple[int, int], int], mins: tuple[int, int] | None = None) -> tuple[int, int]:
    """keylink.runner.select_pair with per-model minima: the pair with the most correct items among pairs with
    la >= mins[0] and lb >= mins[1] (all pairs if None); ties go to the larger lb, then the larger la."""
    pool = [p for p in counts if mins is None or is_eligible(p, mins)]
    if not pool:
        raise ValueError(f"no pair with la >= {mins[0]} and lb >= {mins[1]} among {sorted(counts)}")
    return max(pool, key=lambda p: (counts[p], p[1], p[0]))


# ----------------------------------------------------------------------------- conditions


def build_xbatches(cond: str, items: list[dict], ctx: Ctx, batch_size: int, states: dict | None = None
                   ) -> Iterator[Batch]:
    """keylink.conditions.build_batches for a cross-tokenizer direction. Only self_link differs: it is built with
    ctx.sender = None, so its slot count is the receiver's own token count of the message (build_batches asserts the
    sender's count otherwise) and its vectors are the receiver's own states. Every other condition gets ctx as is:
    the sender's count n_A, the receiver's query, pools and filler, and the sender-tokenizer wrong-message partner."""
    if cond == "self_link":
        ctx = dataclasses.replace(ctx, sender=None)
    return build_batches(cond, items, ctx, batch_size, states)


def token_counts(snd_tok: Any, rec_tok: Any, items: Sequence[dict]) -> dict[str, tuple[int, int]]:
    """{item id: (n_A, n_B)}: the message's token count under the sender's and the receiver's tokenizer."""
    return {it["id"]: (len(encode(snd_tok, it["message"], it["query"]).msg_ids),
                       len(encode(rec_tok, it["message"], it["query"]).msg_ids)) for it in items}


def run_xcondition(lm: LM, cond: str, items: list[dict], ctx: Ctx, states: dict | None, path: Path, extra: dict,
                   done: set[str], batch_size: int, n_new: int, tick: Ticker | None = None) -> int:
    """keylink.runner.run_condition with build_xbatches, adding to every row n_tokens_sender (n_A),
    n_tokens_receiver (n_B) and prompt_len (the receiver prompt's length), and asserting the slot count (n_A for the
    link conditions, n_B for self_link). Decodes the items not in `done` and appends their rows to `path`."""
    assert ctx.receiver is lm and ctx.sender is not None, "ctx.receiver must decode and ctx.sender must be set"
    todo = {it["id"] for it in items} - done
    if not todo:
        return 0
    counts = token_counts(ctx.sender.tok, ctx.receiver.tok, items)
    rows: list[dict] = []
    for batch in build_xbatches(cond, items, ctx, batch_size, states):
        if todo.isdisjoint(m["item_id"] for m in batch.meta):
            continue
        T = int(batch.input_ids.shape[1])
        for r in run_rows(lm, [batch], n_new=n_new, extra=extra):
            if r["item_id"] not in todo:
                continue
            n_a, n_b = counts[r["item_id"]]
            if cond == "self_link":
                assert r["n_slots"] == n_b, f"{r['item_id']}: self_link has {r['n_slots']} slots, receiver count {n_b}"
            elif cond in SLOT_FROM_SENDER:
                assert r["n_slots"] == n_a, f"{r['item_id']}: {cond} has {r['n_slots']} slots, sender count {n_a}"
            rows.append({**r, "n_tokens_sender": n_a, "n_tokens_receiver": n_b, "prompt_len": T})
        if tick is not None:
            tick(f"  {cond}: {len(rows)}/{len(todo)} rows decoded")
    assert sorted(r["item_id"] for r in rows) == sorted(todo), f"{cond}: decoded rows do not cover the missing items"
    write_jsonl(path, rows, append=True)
    return len(rows)


def check_partners(items: Sequence[dict], snd_tok: Any, rec_tok: Any, fld: str) -> list[str]:
    """Problems with the wrong-message partners of `items` for this direction (empty if none): the partner `fld` must
    be another item of the set, same relation, same token count under the sender's tokenizer, an answer with a different
    first token under the receiver's tokenizer (what keylink.conditions asserts later, checked here without weights)."""
    by_id = {it["id"]: it for it in items}
    errors = []
    for it in items:
        pid = it.get(fld)
        p = by_id.get(pid)
        if pid == it["id"] or p is None:
            errors.append(f"item {it['id']}: partner {fld}={pid!r} is the item itself or not among the items")
            continue
        if p["relation"] != it["relation"]:
            errors.append(f"item {it['id']}: partner {pid} has another relation")
        na = len(encode(snd_tok, it["message"], it["query"]).msg_ids)
        npa = len(encode(snd_tok, p["message"], p["query"]).msg_ids)
        if na != npa:
            errors.append(f"item {it['id']}: {na} sender tokens, partner {pid} ({fld}) has {npa}")
        if first_token_id(rec_tok, p["answer"]) == first_token_id(rec_tok, it["answer"]):
            errors.append(f"item {it['id']}: partner answer {p['answer']!r} shares the receiver first token")
    return errors
