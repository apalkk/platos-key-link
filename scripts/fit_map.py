"""Fit the Plato's Key map on generic WikiText states, for every layer pair of the grid (same-tokenizer pair).

    python scripts/fit_map.py --config configs/link.yaml [--set a.b=value ...] [--device cuda:0] [--smoke]
                              [--stage cache|fit|all] [--pairs la:lb,...]

The pair is the primary direction cfg.directions[0] = [A, B] (q15 -> q7). Maps are fitted A -> B only; the
B -> A map is LinkMap.reverse() of the same fit. WikiText-103 is downloaded on first use (fit.raw).

--stage cache (loads both models on --device, positions pair one to one because the tokenizers are identical):
  pass 1  ||h[l]|| at the grid layers for every candidate (positions 1..passage_tokens of every passage), then
          keylink.data.wikitext.select_positions (outliers at any grid layer of either model, token cap, sample);
          the same positions serve every layer pair and both directions.
  pass 2  h[l] at fit.cache_layers for the selected positions, written one passage batch at a time to
          <cache>/fit/{A,B}.npy: float16 [n_fit + n_holdout, n_cache_layers, d]. Rows [0, n_fit) are the fit
          positions, rows [n_fit, n_fit + n_holdout) the holdout positions, each block sorted by (passage, position).
  Then <cache>/fit/norm_stats.json and, last because it marks the cache complete, <cache>/fit/positions.json.
--stage fit (no models): the Procrustes map A -> B for every grid pair (la, lb), or only for --pairs, in float64 on
  --device from the fit rows (each layer is read and centred once) -> <results>/maps/generic/{A}_{B}/L{la}_L{lb}.pt.
  Holdout metrics for both directions -> <results>/maps/generic/fitlog.jsonl (two rows per pair); then
  <results>/maps/generic/summary.json (holdout matrices per direction) is regenerated from fitlog.jsonl.
--stage all (default): cache, then fit. --pairs implies --stage fit and fits only the pairs given (any cache layers).

Resumable: a complete cache built with the same settings is reused; one built with other settings is an error (it
names the directories to delete). A pair whose map file and both fitlog rows exist is skipped.
--smoke: fit.n_passages, fit.n_positions and the grid come from cfg.smoke (n_passages, n_positions, layers), and
fit.n_holdout becomes min(fit.n_holdout, smoke.n_positions // 4). Outputs go to <cache>/smoke/fit and
<results>/smoke/maps/generic instead (keylink.runner.fit_cache_dir / maps_dir), where run_link.py --smoke reads
them, so a smoke run never touches or blocks the real cache and maps.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:      # the keylink package is in the repository root
    sys.path.insert(0, _ROOT)

from keylink.config import Cfg, load_config
from keylink.data.wikitext import load_passages, select_positions
from keylink.hf import LM, get_states, load_lm
from keylink.io import load_json, log, provenance, read_jsonl, save_json, write_jsonl
from keylink.maps import LinkMap, eval_map, save_map
from keylink.runner import fit_cache_dir, maps_dir

SCRIPT = "fit_map"
STAGES = ("cache", "fit", "all")
READ_BLOCK_BYTES = 2**28   # bytes of cache rows read per step in the fit stage (256 MB)
SV_TOP = (1, 10, 100)      # summary: share of sum(S) held by the top-k singular values
METRICS = ("mean_cosine", "rel_residual", "mean_cosine_uncentred", "norm_ratio")
REFIT_NOTE = ("A refit also invalidates every row made with the old maps: scripts/run_link.py (<results>/link and its "
              "--variant subdirectories) refuses to add rows there after a refit.")


@dataclass(frozen=True)
class Paths:
    """Output locations for the pair A -> B."""

    A: str
    B: str
    cache: Path   # <cache>/fit
    maps: Path    # <results>/maps/generic

    def npy(self, key: str) -> Path:
        return self.cache / f"{key}.npy"

    @property
    def positions(self) -> Path:
        return self.cache / "positions.json"

    @property
    def norm_stats(self) -> Path:
        return self.cache / "norm_stats.json"

    @property
    def map_dir(self) -> Path:
        return self.maps / f"{self.A}_{self.B}"

    def map_file(self, la: int, lb: int) -> Path:
        return self.map_dir / f"L{la}_L{lb}.pt"

    @property
    def fitlog(self) -> Path:
        return self.maps / "fitlog.jsonl"

    @property
    def summary(self) -> Path:
        return self.maps / "summary.json"


# ----------------------------------------------------------------------------------------------- setup


def parse_pairs(text: str) -> list[tuple[int, int]]:
    """Parse "la:lb,la:lb,..." into [(la, lb), ...] (non-negative integers)."""
    pairs = []
    for part in text.split(","):
        bits = part.strip().split(":")
        if len(bits) != 2 or not all(b.strip().isdigit() for b in bits):
            raise argparse.ArgumentTypeError(f"--pairs entry {part!r} is not of the form la:lb (integers)")
        pairs.append((int(bits[0]), int(bits[1])))
    return pairs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/link.yaml", help="YAML config")
    p.add_argument("--set", action="append", default=[], metavar="A.B=VALUE", help="config override")
    p.add_argument("--device", default="cuda:0", help="device for the models and the fits")
    p.add_argument("--smoke", action="store_true", help="cfg.smoke sizes and grid")
    p.add_argument("--stage", choices=STAGES, help="cache | fit | all (default all; fit with --pairs)")
    p.add_argument("--pairs", type=parse_pairs, help="extra pairs la:lb,... fitted from the cache (implies --stage fit)")
    args = p.parse_args(argv)
    if args.pairs is not None and args.stage not in (None, "fit"):
        p.error("--pairs fits from the cache only; it cannot be combined with --stage cache or all")
    args.stage = args.stage or ("fit" if args.pairs is not None else "all")
    return args


def apply_smoke(cfg: Cfg) -> None:
    """Shrink cfg.fit and cfg.grid in place to the cfg.smoke sizes (see the module docstring)."""
    sm = cfg.smoke
    cfg.fit.n_passages = int(sm.n_passages)
    cfg.fit.n_positions = int(sm.n_positions)
    cfg.fit.n_holdout = min(int(cfg.fit.n_holdout), int(sm.n_positions) // 4)
    cfg.grid.layers = [int(l) for l in sm.layers]


def pair_of(cfg: Cfg) -> tuple[str, str]:
    """(A, B) = cfg.directions[0]; every configured direction must be A -> B or B -> A."""
    A, B = (str(k) for k in cfg.directions[0])
    assert A != B, f"directions[0] = {[A, B]} needs two different models"
    for d in cfg.directions:
        assert list(d) in ([A, B], [B, A]), f"fit_map fits {A}<->{B} only; direction {list(d)} is neither"
    return A, B


def cache_settings(cfg: Cfg, A: str, B: str, smoke: bool) -> dict:
    """Everything the cache content depends on; a cache is reused only if these match exactly."""
    f = cfg.fit
    assert f.source == "wikitext103", f"fit.source {f.source!r}: only wikitext103 is implemented"
    layers = [int(l) for l in f.cache_layers]
    grid = [int(l) for l in cfg.grid.layers]
    assert layers == sorted(set(layers)), f"fit.cache_layers must be distinct and increasing, got {layers}"
    missing = sorted(set(grid) - set(layers))
    assert not missing, f"grid layers {missing} are not in fit.cache_layers {layers}"
    assert int(f.n_holdout) >= 2, f"fit.n_holdout must be >= 2 (holdout metrics), got {f.n_holdout}"
    return {"source": f.source, "raw": str(f.raw), "n_passages": int(f.n_passages),
            "passage_tokens": int(f.passage_tokens), "n_positions": int(f.n_positions), "n_holdout": int(f.n_holdout),
            "outlier_factor": float(f.outlier_factor), "token_cap": None if f.token_cap is None else int(f.token_cap),
            "seed": int(f.seed), "cache_layers": layers, "filter_layers": grid,
            "models": {A: str(cfg.models[A].id), B: str(cfg.models[B].id)}, "dtype": str(cfg.dtype), "smoke": smoke}


def cache_state(paths: Paths, settings: dict) -> dict | None:
    """positions.json of a complete cache built with `settings`; None if there is no complete cache.

    Raises if the complete cache was built with other settings or a cache file does not match positions.json.
    """
    if not paths.positions.exists():
        return None
    pos = load_json(paths.positions)
    if pos["settings"] != settings:
        diff = sorted(k for k in set(settings) | set(pos["settings"]) if settings.get(k) != pos["settings"].get(k))
        raise RuntimeError(
            f"the cache in {paths.cache} was built with other settings (differing: "
            + ", ".join(f"{k}: cache {pos['settings'].get(k)!r} vs now {settings.get(k)!r}" for k in diff)
            + f"). Delete {paths.cache} and the maps fitted on it ({paths.maps}), or pass matching --set / --smoke. "
            + REFIT_NOTE)
    for key in (paths.A, paths.B):
        mm = np.load(paths.npy(key), mmap_mode="r")
        want = tuple(pos["shape"][key])
        assert mm.shape == want and mm.dtype == np.float16, \
            f"{paths.npy(key)} is {mm.dtype} {mm.shape}, positions.json says float16 {want}"
    return pos


# ----------------------------------------------------------------------------------------------- cache stage


def check_pair(lmA: LM, lmB: LM, layers: list[int]) -> None:
    """Same tokenizer and prefix (positions pair one to one) and every layer below both block counts."""
    assert lmA.prefix_id == lmB.prefix_id, f"prefix ids differ: {lmA.key} {lmA.prefix_id}, {lmB.key} {lmB.prefix_id}"
    assert lmA.tok.backend_tokenizer.to_str() == lmB.tok.backend_tokenizer.to_str(), \
        f"{lmA.key} and {lmB.key} have different tokenizers, so token positions would not pair"
    for lm in (lmA, lmB):
        assert max(layers) < lm.n_blocks, f"{lm.key}: layer {max(layers)} >= n_blocks {lm.n_blocks}"


def log_every(n_batches: int) -> int:
    """Progress is logged every this many batches (about ten lines per pass)."""
    return max(1, n_batches // 10)


@torch.no_grad()
def candidate_norms(lm: LM, passages: Tensor, layers: list[int], batch_size: int) -> np.ndarray:
    """||h[l]|| at positions 1..L of every passage [n_pass, L + 1] -> float32 [n_pass * L, len(layers)], passage-major."""
    n_pass, L = passages.shape[0], passages.shape[1] - 1
    out = []
    n_batches = math.ceil(n_pass / batch_size)
    for b, b0 in enumerate(range(0, n_pass, batch_size)):
        st = get_states(lm, passages[b0:b0 + batch_size], layers)
        nrm = torch.stack([torch.linalg.vector_norm(st[l][:, 1:].float(), dim=-1) for l in layers], dim=-1)
        out.append(nrm.reshape(-1, len(layers)).cpu())
        if (b + 1) % log_every(n_batches) == 0 or b + 1 == n_batches:
            log(f"pass 1 {lm.key}: batch {b + 1}/{n_batches}")
    norms = torch.cat(out).numpy()
    assert norms.shape == (n_pass * L, len(layers)) and np.isfinite(norms).all(), f"{lm.key}: bad norms {norms.shape}"
    return norms


@torch.no_grad()
def write_states(lm: LM, passages: Tensor, cand: np.ndarray, layers: list[int], path: Path,
                 batch_size: int) -> np.ndarray:
    """h[l] (l in layers) at candidates cand [N] -> float16 .npy memmap [N, len(layers), d] at `path`, row j = cand[j].

    Candidate c is passage c // L at position c % L + 1. Rows are written one passage batch at a time (never all in
    RAM); the file appears at `path` only when complete. Returns the float32 state norms [N, len(layers)].
    """
    n_pass, L = passages.shape[0], passages.shape[1] - 1
    N = len(cand)
    pas, pos = cand // L, cand % L + 1
    assert (pas < n_pass).all() and (pos >= 1).all() and (pos <= L).all(), "candidate index out of range"
    order = np.argsort(pas, kind="stable")
    pas_sorted = pas[order]
    tmp = path.with_name(path.name + ".partial")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(N, len(layers), lm.d_model))
    norms = np.full((N, len(layers)), np.nan, dtype=np.float32)
    n_batches = math.ceil(n_pass / batch_size)
    for b, b0 in enumerate(range(0, n_pass, batch_size)):
        b1 = min(b0 + batch_size, n_pass)
        lo, hi = np.searchsorted(pas_sorted, [b0, b1])
        rows = order[lo:hi]                                                     # cache rows from passages b0..b1-1
        st = get_states(lm, passages[b0:b1], layers)
        bi = torch.from_numpy(pas[rows] - b0).to(lm.device)
        pi = torch.from_numpy(pos[rows]).to(lm.device)
        vals = torch.stack([st[l][bi, pi].float() for l in layers], dim=1)      # [k, n_layers, d]
        norms[rows] = torch.linalg.vector_norm(vals, dim=-1).cpu().numpy()
        v16 = vals.to(torch.float16)
        bad = ~torch.isfinite(v16).all(dim=-1)                                  # [k, n_layers]
        if bool(bad.any()):
            r, li = (int(x) for x in bad.nonzero()[0])
            raise ValueError(f"{lm.key}: state not representable in float16 at passage {pas[rows[r]]}, position "
                             f"{pos[rows[r]]}, layer {layers[li]} (max |h| {vals[r, li].abs().max().item():.4g}); "
                             f"{int(bad.any(dim=1).sum())} rows affected in this batch. If layer {layers[li]} is not a "
                             f"grid layer, rerun with --set fit.cache_layers=[...] without it (cache layers now "
                             f"{list(layers)}; the grid layers must stay)")
        mm[rows] = v16.cpu().numpy()
        if (b + 1) % log_every(n_batches) == 0 or b + 1 == n_batches:
            log(f"pass 2 {lm.key}: batch {b + 1}/{n_batches}")
    assert np.isfinite(norms).all(), f"{lm.key}: some cache rows were never written"
    mm.flush()
    del mm
    os.replace(tmp, path)
    return norms


def cache_id_of(settings: dict, passages: Tensor, fit: np.ndarray, hold: np.ndarray) -> str:
    """sha1 identifying the cache content: settings, passage token ids and the selected candidates."""
    h = hashlib.sha1(json.dumps(settings, sort_keys=True).encode())
    for a in (passages.numpy().astype(np.int64), fit.astype(np.int64), hold.astype(np.int64)):
        h.update(a.tobytes())
    return h.hexdigest()


def build_cache(cfg: Cfg, settings: dict, paths: Paths, device: torch.device, smoke: bool) -> None:
    """The cache stage (see the module docstring); skipped if a complete cache with these settings exists."""
    if cache_state(paths, settings) is not None:
        log(f"cache: complete cache with these settings in {paths.cache}; skipping")
        return
    leftovers = [p.name for p in paths.cache.glob("*")] if paths.cache.exists() else []
    if leftovers:
        log(f"cache: incomplete cache in {paths.cache} (no positions.json; found {sorted(leftovers)}); rebuilding")
    A, B = paths.A, paths.B
    layers, grid = settings["cache_layers"], settings["filter_layers"]
    bs = int(cfg.fit.batch_size)
    t0 = time.time()
    lms = {key: load_lm(key, cfg, str(device)) for key in (A, B)}
    check_pair(lms[A], lms[B], layers)
    log(f"cache: loaded {A} (d {lms[A].d_model}, {lms[A].n_blocks} blocks) and {B} (d {lms[B].d_model}, "
        f"{lms[B].n_blocks} blocks) on {device} in {time.time() - t0:.0f}s")
    passages = load_passages(cfg, lms[A].tok, lms[A].prefix_id)                 # [n_passages, L + 1]
    n_pass, L = passages.shape[0], passages.shape[1] - 1
    log(f"cache: {n_pass} passages x {L} tokens = {n_pass * L} candidates")

    norms = {key: candidate_norms(lms[key], passages, grid, bs) for key in (A, B)}
    sel = select_positions(norms, passages[:, 1:].reshape(-1).numpy(), cfg)
    st = sel["stats"]
    log(f"selection: {st['n_cand']} candidates, {st['n_outlier']} outliers {st['n_outlier_by_model']}, "
        f"{st['n_capped']} capped, {st['n_fit']} fit + {st['n_holdout']} holdout" + (" (SHRUNK)" if st["shrunk"] else ""))
    fit, hold = sel["fit"], sel["holdout"]
    assert len(np.intersect1d(fit, hold)) == 0 and len(hold) >= 2, "fit and holdout overlap, or < 2 holdout rows"
    cand = np.concatenate([fit, hold])                                          # cache row j <- candidate cand[j]

    paths.cache.mkdir(parents=True, exist_ok=True)
    sel_norms = {}
    for key in (A, B):
        sel_norms[key] = write_states(lms[key], passages, cand, layers, paths.npy(key), bs)
        log(f"cache: wrote {paths.npy(key)} {(len(cand), len(layers), lms[key].d_model)} float16")
    dims = {key: (lms[key].d_model, lms[key].n_blocks) for key in (A, B)}
    del lms

    save_json(paths.norm_stats, {
        "rows": "all cache rows (fit and holdout)", "n_rows": len(cand), "layers": layers,
        "median": {k: {str(l): float(np.median(v[:, i])) for i, l in enumerate(layers)} for k, v in sel_norms.items()},
        "mean": {k: {str(l): float(v[:, i].mean()) for i, l in enumerate(layers)} for k, v in sel_norms.items()},
    })
    tok_ids = passages[:, 1:].reshape(-1).numpy()

    def block(idx: np.ndarray) -> dict:
        return {"passage": (idx // L).tolist(), "position": (idx % L + 1).tolist(), "token_id": tok_ids[idx].tolist()}

    save_json(paths.positions, {
        "cache_id": cache_id_of(settings, passages, fit, hold),
        "settings": settings,
        "rows": "rows [0, n_fit) are the fit positions and rows [n_fit, n_fit + n_holdout) the holdout positions, "
                "each block sorted by (passage, position); position p is h[l] at index p of [P] + passage",
        "n_fit": len(fit), "n_holdout": len(hold), "layers": layers, "dtype": "float16",
        "shape": {k: [len(cand), len(layers), d] for k, (d, _) in dims.items()},
        "models": {k: {"id": settings["models"][k], "d_model": d, "n_blocks": nb, "file": paths.npy(k).name}
                   for k, (d, nb) in dims.items()},
        "n_passages": n_pass, "passage_tokens": L,
        "passages_sha1": hashlib.sha1(passages.numpy().astype(np.int64).tobytes()).hexdigest(),
        "selection": st,
        "fit": block(fit), "holdout": block(hold),
        "provenance": provenance(cfg, stage="cache", smoke=smoke, device=str(device)),
    })
    log(f"cache: complete in {time.time() - t0:.0f}s ({paths.positions})")


# ----------------------------------------------------------------------------------------------- fit stage


def done_pairs(paths: Paths, cache_id: str) -> set[tuple[int, int]]:
    """Pairs (la, lb) of A -> B with a map file and both fitlog rows; raises on rows fitted on another cache."""
    rows = read_jsonl(paths.fitlog)
    foreign = sorted({r["cache_id"] for r in rows} - {cache_id})
    if foreign:
        raise RuntimeError(f"{paths.fitlog} has rows fitted on another cache (cache_id {foreign}, current {cache_id}); "
                           f"delete {paths.maps} to refit on the current cache. {REFIT_NOTE}")
    fwd = {(r["la"], r["lb"]) for r in rows if r["direction"] == f"{paths.A}->{paths.B}"}
    rev = {(r["lb"], r["la"]) for r in rows if r["direction"] == f"{paths.B}->{paths.A}"}
    return {p for p in fwd & rev if paths.map_file(*p).exists()}


def read_layers(mm: np.ndarray, index: dict[int, int], device: torch.device) -> dict[int, Tensor]:
    """{l: mm[:, index[l]] as Tensor [N, d] float16 on device} from mm [N, n_cache_layers, d], one pass over row blocks."""
    N, n_layers, d = mm.shape
    out = {l: torch.empty(N, d, dtype=torch.float16, device=device) for l in index}
    step = max(1, READ_BLOCK_BYTES // (n_layers * d * mm.itemsize))
    for r0 in range(0, N, step):
        blk = mm[r0:r0 + step]                                                  # [k, n_layers, d] view of the file
        for l, i in index.items():
            out[l][r0:r0 + blk.shape[0]] = torch.from_numpy(np.ascontiguousarray(blk[:, i]))
    return out


def centre(Z: Tensor) -> tuple[Tensor, Tensor, float]:
    """Z [N, d] -> (Z - mu as float64 [N, d], mu float64 [d], ||Z - mu||_F^2)."""
    Zc = Z.to(torch.float64)
    mu = Zc.mean(dim=0)
    Zc -= mu
    sq = torch.linalg.vector_norm(Zc).item() ** 2
    assert math.isfinite(sq) and sq > 0, f"centred states have squared norm {sq}"
    return Zc, mu, sq


def sv_summary(S: Tensor, M_shape: tuple[int, int], sq_A: float, sq_B: float) -> dict:
    """Summary of the singular values S [k] (descending) of M = ZcB^T ZcA [d_B, d_A]."""
    S = S.detach().to("cpu", torch.float64)
    tot = S.sum().item()
    p = S / tot
    p = p[p > 0]
    tol = S[0].item() * max(M_shape) * torch.finfo(torch.float64).eps
    return {"k": len(S), "max": S[0].item(), "median": S.median().item(), "min": S[-1].item(), "sum": tot,
            "alignment": tot / math.sqrt(sq_A * sq_B),                      # sum(S) / (||ZcA||_F ||ZcB||_F), in [0, 1]
            "rank": int((S > tol).sum().item()),
            "eff_rank": math.exp(-(p * p.log()).sum().item()),               # exp(entropy of S / sum(S))
            "top_frac": {str(t): S[:t].sum().item() / tot for t in SV_TOP if t <= len(S)}}


def fit_one(ZcA: Tensor, ZcB: Tensor, sq_A: float, sq_B: float) -> tuple[Tensor, float, Tensor]:
    """Procrustes on centred fit rows ZcA [N, d_A], ZcB [N, d_B] (float64): M = ZcB^T ZcA [d_B, d_A]; U S Vh = svd(M);
    R = U Vh [d_B, d_A]; s = ||ZcB||_F / ||ZcA||_F. The same map as keylink.maps.fit_procrustes. Returns (R, s, S)."""
    M = ZcB.T @ ZcA
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ Vh, math.sqrt(sq_B / sq_A), S


def cpu32(t: Tensor) -> Tensor:
    """t as a contiguous float32 CPU tensor (LinkMap storage)."""
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous()


def fit_pairs(cfg: Cfg, pos: dict, todo: list[tuple[int, int]], paths: Paths, device: torch.device) -> None:
    """Fit, evaluate and save every pair in `todo`; each needed layer is read from the cache and centred once."""
    A, B = paths.A, paths.B
    n_fit, cid = int(pos["n_fit"]), pos["cache_id"]
    index = {l: i for i, l in enumerate(pos["layers"])}
    LA, LB = sorted({la for la, _ in todo}), sorted({lb for _, lb in todo})
    t0 = time.time()
    A16 = read_layers(np.load(paths.npy(A), mmap_mode="r"), {l: index[l] for l in LA}, device)
    ZcA, mu_A, sq_A, hold_A = {}, {}, {}, {}
    for la in LA:
        t = A16.pop(la)
        ZcA[la], mu_A[la], sq_A[la] = centre(t[:n_fit])
        hold_A[la] = t[n_fit:].clone()
        del t
    B16 = read_layers(np.load(paths.npy(B), mmap_mode="r"), {l: index[l] for l in LB}, device)
    log(f"fit: read and centred {A} layers {LA} and read {B} layers {LB} ({n_fit} fit rows) in {time.time() - t0:.0f}s")
    todo_set, k = set(todo), 0
    for lb in LB:
        t = B16.pop(lb)
        ZcB, mu_B, sq_B = centre(t[:n_fit])
        hold_B = t[n_fit:].clone()
        del t
        for la in LA:
            if (la, lb) not in todo_set:
                continue
            t1 = time.time()
            R, s, S = fit_one(ZcA[la], ZcB, sq_A[la], sq_B)
            sv = sv_summary(S, tuple(R.shape), sq_A[la], sq_B)
            if sv["rank"] < min(R.shape):
                log(f"WARNING L{la}->L{lb}: M has rank {sv['rank']} < {min(R.shape)}; R is not unique on its null space")
            m = LinkMap(R=cpu32(R), s=s, mu_A=cpu32(mu_A[la]), mu_B=cpu32(mu_B), meta={
                "kind": "procrustes", "la": la, "lb": lb, "sender": A, "receiver": B, "n_fit": n_fit,
                "fit_source": cfg.fit.source, "seed": None, "cache_id": cid,
                "diagnostics": {"n": n_fit, "alignment": sv["alignment"], "rank": sv["rank"], "singular_values": sv}})
            rev = m.reverse()
            ev_f, ev_r = eval_map(m, hold_A[la], hold_B, device), eval_map(rev, hold_B, hold_A[la], device)
            m.meta["diagnostics"]["holdout"] = ev_f
            save_map(paths.map_file(la, lb), m)
            secs = time.time() - t1
            base = {"script": SCRIPT, "split": "holdout", "n_fit": n_fit, "n_holdout": ev_f["n"], "cache_id": cid,
                    "map_file": str(paths.map_file(la, lb).relative_to(paths.maps)), "sv": sv, "fit_seconds": secs}
            rows = [{"direction": f"{mp.meta['sender']}->{mp.meta['receiver']}", "la": mp.meta["la"],
                     "lb": mp.meta["lb"], "sender": mp.meta["sender"], "receiver": mp.meta["receiver"],
                     "reversed": mp is rev, "s": mp.s, **{name: ev[name] for name in METRICS}, **base}
                    for mp, ev in ((m, ev_f), (rev, ev_r))]
            write_jsonl(paths.fitlog, rows, append=True)
            k += 1
            log(f"fit {k}/{len(todo)} {A} L{la} -> {B} L{lb}: s {s:.4g}, alignment {sv['alignment']:.3f}, holdout cos "
                f"{ev_f['mean_cosine']:.3f} (reverse {ev_r['mean_cosine']:.3f}), rel_res "
                f"{ev_f['rel_residual']:.3f} (reverse {ev_r['rel_residual']:.3f}), {secs:.1f}s")
        del ZcB
    log(f"fit: {k} pairs in {time.time() - t0:.0f}s")


def write_summary(cfg: Cfg, grid: list[int], paths: Paths, pos: dict, smoke: bool) -> None:
    """summary.json from fitlog.jsonl (the last row per direction and pair): grid matrices and the extra pairs."""
    last = {(r["direction"], r["la"], r["lb"]): r for r in read_jsonl(paths.fitlog)}
    directions = {}
    for d in (f"{paths.A}->{paths.B}", f"{paths.B}->{paths.A}"):
        got = {(la, lb): last.get((d, la, lb)) for la in grid for lb in grid}
        directions[d] = {
            **{metric: [[None if got[la, lb] is None else got[la, lb][metric] for lb in grid] for la in grid]
               for metric in METRICS},
            "s": [[None if got[la, lb] is None else got[la, lb]["s"] for lb in grid] for la in grid],
            "missing": [[la, lb] for (la, lb), r in got.items() if r is None],
        }
    extra = [{k: r[k] for k in ("direction", "la", "lb", "s", *METRICS)} for (d, la, lb), r in sorted(last.items())
             if not (la in grid and lb in grid)]
    save_json(paths.summary, {
        "layers": grid,
        "index": "matrix[i][j] is the map from sender layer layers[i] to receiver layer layers[j]; metrics on the "
                 "holdout rows (keylink.maps.eval_map); the reverse direction is LinkMap.reverse() of the A->B fit",
        "directions": directions, "extra_pairs": extra,
        "n_fit": pos["n_fit"], "n_holdout": pos["n_holdout"], "cache_id": pos["cache_id"],
        "provenance": provenance(cfg, stage="fit", smoke=smoke),
    })
    n_missing = len(directions[f"{paths.A}->{paths.B}"]["missing"])
    log(f"summary: {paths.summary} ({len(grid) ** 2 - n_missing}/{len(grid) ** 2} grid pairs, {len(extra)} extra rows)")


def fit_stage(cfg: Cfg, settings: dict, pairs: list[tuple[int, int]], paths: Paths, device: torch.device,
              smoke: bool) -> None:
    """The fit stage (see the module docstring)."""
    pos = cache_state(paths, settings)
    if pos is None:
        raise RuntimeError(f"no complete cache in {paths.cache} (positions.json missing); run --stage cache first")
    pairs = list(dict.fromkeys(pairs))
    bad = sorted({l for p in pairs for l in p} - set(pos["layers"]))
    assert not bad, f"layers {bad} are not cached (cache layers {pos['layers']})"
    done = done_pairs(paths, pos["cache_id"])
    todo = [p for p in pairs if p not in done]
    log(f"fit: {len(pairs)} pairs requested, {len(pairs) - len(todo)} already done (skipped), {len(todo)} to fit")
    if todo:
        fit_pairs(cfg, pos, todo, paths, device)
    write_summary(cfg, list(settings["filter_layers"]), paths, pos, smoke)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.smoke:
        apply_smoke(cfg)
    A, B = pair_of(cfg)
    settings = cache_settings(cfg, A, B, args.smoke)
    paths = Paths(A=A, B=B, cache=fit_cache_dir(cfg, args.smoke), maps=maps_dir(cfg, args.smoke) / "generic")
    device = torch.device(args.device)
    grid = settings["filter_layers"]
    log(f"fit_map: stage {args.stage}, {A}->{B}, grid {grid}, device {device}" + (", SMOKE" if args.smoke else ""))
    if args.stage in ("cache", "all"):
        build_cache(cfg, settings, paths, device, args.smoke)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.stage in ("fit", "all"):
        pairs = args.pairs if args.pairs is not None else [(la, lb) for la in grid for lb in grid]
        fit_stage(cfg, settings, pairs, paths, device, args.smoke)
    log("fit_map: done")


if __name__ == "__main__":
    main()
