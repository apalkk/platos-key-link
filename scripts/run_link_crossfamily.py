"""The link between two model families with different tokenizers (design in keylink/crossfamily.py): fit the map on
paired word-final WikiText states, then run the message as rotated states against text and controls.

    python scripts/run_link_crossfamily.py --config configs/link.yaml --stage STAGES [--set a.b=value ...]
                                           [--device cuda:0] [--fit-device DEV] [--smoke] [--pair la,lb]
                                           [--directions A:B,...]

STAGES is one stage or a comma-separated list run in this order in one process (models are loaded once):
cache, fit, grid, test, summary; "all" = cache,fit,grid,test.
Directions: xfam.directions (default [[llama8, q7], [q7, llama8]], llama8 -> q7 first; maps are fitted for the first
and reversed for the second). The fit stage logs its median seconds per pair.

--stage cache  one forward pass per model over the WikiText passages of scripts/fit_map.py, cut to whole words
               within fit.passage_tokens tokens under both tokenizers; h[l] at the grid layers at every paired
               word-final position, float16 memmaps <cache>/xfam/{A,B}.npy [n_cand, n_layers, d] with norms; then
               keylink.data.wikitext.select_positions (outlier filter on both models, token cap on the
               (id_A, id_B) type, seeded sample of fit.n_positions + fit.n_holdout pairs); positions.json last.
               Resume: a model whose file and done-marker match is not rerun; a complete cache is skipped; a cache
               of other settings is refused.
--stage fit    (no model) keylink.maps.fit_procrustes A -> B for every (la, lb) of grid.layers x grid.layers from
               the fit rows, on --fit-device (default --device) -> <results>/link_crossfamily/maps/generic/A_B/
               L{la}_L{lb}.pt; holdout mean cosine and relative residual for both directions -> fitlog.jsonl (two
               rows per pair) and summary.json. Resume per pair.
--stage grid   per direction, the link condition at every grid pair on the validation split (sender states once per
               direction); resume per (direction, la, lb). Selection: among pairs with la >= ceil(eligible_frac *
               sender blocks) and lb >= ceil(eligible_frac * receiver blocks) (7 for Llama-3.1-8B, 6 for Qwen2.5-7B
               at 0.2), the most correct validation items, ties to the larger lb, then the larger la (run_link.py's
               rule); the unrestricted best pair likewise over all pairs.
--stage test   per direction, the ten conditions (keylink.conditions) at the selected pair on the test split, and at the
               unrestricted best pair if it is not eligible and has strictly more correct validation items (role
               "unrestricted", reported, never gated). Refuses unless the validation grid of every direction to run
               is complete, or --pair la,lb is given (then that pair for every direction, selection "--pair").
               Shuffled control: fit_shuffled on the cross-family fit rows of the direction (cached under
               <results>/link_crossfamily/maps/shuffled/); random control: random_map of the link map; seed
               cfg.fit.seed.
--stage summary  rewrite summary.json and examples.json from the raw rows (no model).
Every invocation with grid, test or summary ends by rewriting summary.json and examples.json.

Prompts (keylink.crossfamily.build_xbatches over keylink.conditions): the link conditions use [P_B] + [filler_B] * n_A +
qry_B with n_A the SENDER's token count of the message; self_link uses the receiver's own count and states; the
wrong-message partner has the sender-tokenizer count (wrong_id_llama for a Llama sender, wrong_id for a Qwen sender);
pools and scoring use the receiver's tokenizer; length buckets use the receiver prompt's real length.

Summary per direction (as run_link.py): validation heatmaps, selected and unrestricted pair; on test accuracy per
condition with intervals, margin = link - best control with its paired bootstrap interval (best control re-selected
per resample), link score, retention, restricted choice, OPE / OME / CAG, wrong-answer rates, norms, token counts of
the messages under both tokenizers, accuracy per condition split by n_A == n_B (by_count_match), the verdict
keylink.metrics.link_verdict (GO iff margin >= gates.go_margin with lo > 0, else RESCUE). Gated only at an eligible
pair selected on validation with rows from one map fit. Overall GO iff a gated direction is GO; else RESCUE if every
direction has a verdict; else INCOMPLETE (None if none).

Outputs: <cache>/xfam/ (candidates.json, {A,B}.npy, {A,B}.norms.npy, {A,B}.done.json, norm_stats.json,
positions.json); <results>/link_crossfamily/ (maps/generic/A_B/*.pt, maps/generic/fitlog.jsonl,
maps/generic/summary.json (rewritten by every summary from the fitlog),
maps/shuffled/, raw/grid_<A>_<B>.jsonl, raw/test_<A>_<B>.jsonl, settings.json, maps.json, summary.json,
examples.json). --smoke: cfg.smoke sizes (fit.n_passages, fit.n_positions, fit.n_holdout <= n_positions // 4,
grid.layers = smoke.layers, smoke.n_items items closed under partners) and every output under <cache>/smoke/xfam and
<results>/smoke/link_crossfamily; if no smoke pair is eligible, the minima are lowered to the largest smoke layer
(logged).
Raw rows: script, direction, sender, receiver, la, lb, condition, variant ("main"), split, item_id, filler, filler_id,
madeup_seed, maps_cache_id, maps_n_fit (test rows also role and selection), the keylink.conditions meta, the run_rows
fields (gen_ids, gen_text, correct, ...), n_tokens_sender, n_tokens_receiver, prompt_len. n_slots is n_A in the link
conditions and n_B in self_link; in text and no_message (no slots) keylink.conditions records n_A there.

Settings (config section xfam, optional; defaults here; override with --set xfam.KEY=VALUE):
xfam.directions, xfam.eligible_frac (0.2), xfam.passage_tok (model key whose tokenizer selects the WikiText rows;
default cfg.directions[0][0], the tokenizer scripts/fit_map.py uses). Other --set keys go to keylink.config.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import statistics
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:      # the keylink package is in the repository root
    sys.path.insert(0, _ROOT)

from keylink.conditions import CONDITIONS, Ctx, collect_states
from keylink.config import Cfg, load_config, model_dir
from keylink.crossfamily import (FIT_SOURCE, Candidates, Ticker, XCache, XMapStore, build_candidates, check_partners,
                                 depth_min, is_eligible, load_passage_texts, run_xcondition, save_compact,
                                 select_pair_x, token_counts, write_pair_states)
from keylink.data.madeup import first_token_id, pool_first_ids
from keylink.data.wikitext import ensure_wikitext, select_positions
from keylink.hf import LM, load_lm, prefix_id_of
from keylink.io import load_json, log, provenance, read_jsonl, save_json, write_jsonl
from keylink.maps import LinkMap, eval_map, fit_procrustes, save_map
from keylink.metrics import acc_by, link_verdict
from keylink.prompts import filler_id
from keylink.runner import (Data, Direction, cap_settings, check_settings, condition_summary, control_seed, dname,
                            done_items, dslug, index_rows, json_safe, load_data, pair_counts, partner_field_of,
                            states_to, unit_rows)

SCRIPT = "run_link_crossfamily"
OUT_DIR = "link_crossfamily"     # <results>/link_crossfamily
STAGES = ("cache", "fit", "grid", "test", "summary")
ALL_STAGES = ("cache", "fit", "grid", "test")
ROW_STAGES = ("grid", "test", "summary")         # stages that write or read raw rows (settings.json is checked)
MAIN = "main"
ROLES = ("selected", "unrestricted")
GRID_COND = "link"
MAPS_FILE = "maps.json"
N_EXAMPLES = 20
XFAM_DEFAULTS: dict[str, Any] = {"directions": [["llama8", "q7"], ["q7", "llama8"]], "eligible_frac": 0.2,
                                 "passage_tok": None}
FIT_METRICS = ("mean_cosine", "rel_residual", "mean_cosine_uncentred", "norm_ratio")
Pair = tuple[int, int]
_TOK_CACHE: dict[str, Any] = {}                # tokenizer directory -> fast tokenizer (read-only use)


def parse_pair(text: str) -> Pair:
    """'la,lb' -> (la, lb)."""
    bits = text.split(",")
    if len(bits) != 2 or not all(b.strip().isdigit() for b in bits):
        raise argparse.ArgumentTypeError(f"--pair {text!r} is not of the form la,lb (non-negative integers)")
    return int(bits[0]), int(bits[1])


def parse_stages(text: str) -> list[str]:
    """'all' or a comma-separated list of STAGES -> the stages in STAGES order."""
    if text.strip() == "all":
        return list(ALL_STAGES)
    got = [s.strip() for s in text.split(",") if s.strip()]
    bad = [s for s in got if s not in STAGES]
    if not got or bad:
        raise argparse.ArgumentTypeError(f"--stage {text!r}: use 'all' or a comma-separated subset of {list(STAGES)}")
    return [s for s in STAGES if s in got]


# ----------------------------------------------------------------------------- settings


def xfam_settings(cfg: Cfg, overrides: list[str]) -> dict:
    """XFAM_DEFAULTS, then cfg.xfam if the config has that section, then the xfam.KEY=VALUE overrides (YAML values)."""
    xs = copy.deepcopy(XFAM_DEFAULTS)
    if "xfam" in cfg:
        sec = cfg["xfam"]
        sec = sec.to_dict() if isinstance(sec, Cfg) else dict(sec)
        bad = sorted(set(sec) - set(xs))
        assert not bad, f"config section xfam has unknown keys {bad} (known: {sorted(xs)})"
        xs.update(sec)
    for ov in overrides:
        key, _, text = ov.partition("=")
        name = key.strip()[len("xfam."):]
        if not _ or name not in xs:
            raise KeyError(f"--set {ov!r}: unknown cross-family setting (known: {['xfam.' + k for k in xs]})")
        xs[name] = yaml.safe_load(text)
    xs["eligible_frac"] = float(xs["eligible_frac"])
    assert 0.0 <= xs["eligible_frac"] <= 1.0, f"xfam.eligible_frac must be in [0, 1], got {xs['eligible_frac']}"
    if xs["passage_tok"] is None:
        xs["passage_tok"] = str(cfg.directions[0][0])
    return xs


def xfam_directions(xs: dict, cfg: Cfg) -> list[Direction]:
    """xfam.directions as tuples: [A, B] and optionally [B, A], two different configured models."""
    dirs = [(str(a), str(b)) for a, b in xs["directions"]]
    assert dirs and len(set(dirs)) == len(dirs), f"xfam.directions must be distinct and non-empty, got {dirs}"
    a0, b0 = dirs[0]
    assert a0 != b0 and all(d in ((a0, b0), (b0, a0)) for d in dirs), (
        f"xfam.directions must be [A, B] and optionally [B, A], got {dirs}")
    for k in (a0, b0):
        assert k in cfg.models, f"xfam.directions names {k!r}, which is not in cfg.models ({sorted(cfg.models)})"
    return dirs


def parse_directions(spec: str | None, allowed: list[Direction]) -> list[Direction]:
    """--directions "A:B,B:A" (or "A->B") -> the listed xfam directions; None -> all of them."""
    if spec is None:
        return list(allowed)
    out: list[Direction] = []
    for part in spec.split(","):
        part = part.strip()
        bits = part.split("->") if "->" in part else part.split(":")
        if len(bits) != 2 or not all(b.strip() for b in bits):
            raise ValueError(f"--directions entry {part!r} is not of the form A:B or A->B")
        d = (bits[0].strip(), bits[1].strip())
        if d not in allowed:
            raise ValueError(f"--directions entry {part!r} is not one of {[dname(x) for x in allowed]}")
        if d in out:
            raise ValueError(f"--directions lists {dname(d)} twice")
        out.append(d)
    return out


def apply_smoke_sizes(cfg: Cfg) -> None:
    """--smoke, in place: fit sizes and the grid from cfg.smoke (as scripts/fit_map.py --smoke)."""
    sm = cfg.smoke
    cfg.fit.n_passages = int(sm.n_passages)
    cfg.fit.n_positions = int(sm.n_positions)
    cfg.fit.n_holdout = min(int(cfg.fit.n_holdout), int(sm.n_positions) // 4)
    cfg.grid.layers = [int(l) for l in sm.layers]


# ----------------------------------------------------------------------------- the run


@dataclass
class Run:
    """Settings of one invocation, plus tokenizers, models and data loaded at most once."""

    cfg: Cfg
    xs: dict
    smoke: bool
    device: str
    fit_device: str
    stages: list[str]
    out: Path                         # <results>[/smoke]/link_crossfamily
    cache_dir: Path                   # <cache>[/smoke]/xfam
    dirs: list[Direction]             # directions to run (--directions)
    all_dirs: list[Direction]         # xfam.directions, all summarised
    layers: list[int]
    blocks: dict[str, int]            # model key -> number of blocks (config.json)
    model_min: dict[str, int]         # model key -> smallest eligible layer
    pair_arg: Pair | None
    _lms: dict[str, LM] = field(default_factory=dict)
    _toks: dict[str, Any] = field(default_factory=dict)
    _data: dict[tuple[str, str], Data] = field(default_factory=dict)
    _cands: Candidates | None = None
    _ref_passages: Any = None

    @property
    def pair(self) -> Direction:
        return self.all_dirs[0]

    @property
    def pairs(self) -> list[Pair]:
        return [(la, lb) for la in self.layers for lb in self.layers]

    @property
    def maps_root(self) -> Path:
        return self.out / "maps"

    def mins(self, d: Direction) -> tuple[int, int]:
        """(smallest eligible sender layer, smallest eligible receiver layer) of direction d."""
        return self.model_min[d[0]], self.model_min[d[1]]

    def store(self, device: torch.device | str) -> XMapStore:
        return XMapStore(self.cfg, device, self.pair, self.maps_root, self.cache_dir, smoke=self.smoke)

    def lm(self, key: str) -> LM:
        """Model `key`, loaded on first use (each model once per run)."""
        if key not in self._lms:
            t0 = time.time()
            lm = load_lm(key, self.cfg, self.device)
            log(f"loaded {key} ({self.cfg.models[key].id}): {lm.n_blocks} blocks, d_model {lm.d_model}, {lm.dtype}, "
                f"{time.time() - t0:.0f}s")
            self._lms[key] = lm
        return self._lms[key]

    def tok(self, key: str) -> Any:
        """The tokenizer of model `key` (no weights; one load per directory and process)."""
        if key not in self._toks:
            path = str(model_dir(self.cfg, key))
            if path not in _TOK_CACHE:
                _TOK_CACHE[path] = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self._toks[key] = _TOK_CACHE[path]
        return self._toks[key]

    def data(self, split: str, d: Direction) -> Data:
        """The items of `split` for direction d (smoke subsets are closed under d's sender partner field)."""
        fld = partner_field_of(self.cfg, d[0])
        if (split, fld) not in self._data:
            self._data[(split, fld)] = load_data(self.cfg, split, smoke_n=int(self.cfg.smoke.n_items) if self.smoke
                                                 else None, partner_field=fld)
        return self._data[(split, fld)]

    def grid_path(self, d: Direction) -> Path:
        return self.out / "raw" / f"grid_{dslug(d)}.jsonl"

    def test_path(self, d: Direction) -> Path:
        return self.out / "raw" / f"test_{dslug(d)}.jsonl"

    def extra(self, d: Direction, la: int, lb: int, split: str, fid: int) -> dict:
        """Fields every raw row of d at (la, lb) carries besides the conditions meta."""
        return {"script": SCRIPT, "direction": dname(d), "sender": d[0], "receiver": d[1], "la": la, "lb": lb,
                "variant": MAIN, "split": split, "filler": str(self.cfg.filler), "filler_id": fid,
                "madeup_seed": self.data(split, d).info["seed"]}

    def later(self, stage: str) -> list[str]:
        """The stages of this invocation after `stage`."""
        return self.stages[self.stages.index(stage) + 1:] if stage in self.stages else []

    def free(self) -> None:
        self._lms.clear()
        gc.collect()
        if torch.device(self.device).type == "cuda":
            torch.cuda.empty_cache()


def make_run(args: argparse.Namespace) -> Run:
    x_sets = [s for s in args.set if s.strip().startswith("xfam.")]
    cfg = load_config(args.config, [s for s in args.set if not s.strip().startswith("xfam.")])
    xs = xfam_settings(cfg, x_sets)
    all_dirs = xfam_directions(xs, cfg)
    if args.smoke:
        apply_smoke_sizes(cfg)
    layers = [int(l) for l in cfg.grid.layers]
    assert layers and layers == sorted(set(layers)) and layers[0] >= 0, f"grid.layers must be increasing ints >= 0: {layers}"
    keys = list(dict.fromkeys(k for d in all_dirs for k in d))
    blocks = {k: int(load_json(model_dir(cfg, k) / "config.json")["num_hidden_layers"]) for k in keys}
    model_min = {k: depth_min(blocks[k], xs["eligible_frac"]) for k in keys}
    if args.smoke and not any(is_eligible(p, (model_min[d[0]], model_min[d[1]])) for d in all_dirs
                              for p in [(la, lb) for la in layers for lb in layers]):
        low = {k: min(v, max(layers)) for k, v in model_min.items()}
        log(f"SMOKE: no smoke pair of {layers} is eligible under the minima {model_min}; lowered to {low} for this "
            "smoke run")
        model_min = low
    base_r = cfg.path("results") / ("smoke" if args.smoke else "")
    base_c = cfg.path("cache") / ("smoke" if args.smoke else "")
    return Run(cfg=cfg, xs=xs, smoke=args.smoke, device=args.device, fit_device=args.fit_device or args.device,
               stages=args.stage, out=base_r / OUT_DIR, cache_dir=base_c / "xfam", dirs=parse_directions(args.directions, all_dirs),
               all_dirs=all_dirs, layers=layers, blocks=blocks, model_min=model_min, pair_arg=args.pair)


# ----------------------------------------------------------------------------- cache


def cache_settings(run: Run) -> dict:
    """Everything the cache content depends on; a complete cache is reused only if these match exactly."""
    f, cfg = run.cfg.fit, run.cfg
    assert f.source == "wikitext103", f"fit.source {f.source!r}: only wikitext103 is implemented"
    assert int(f.n_holdout) >= 2, f"fit.n_holdout must be >= 2 (holdout metrics), got {f.n_holdout}"
    A, B = run.pair
    pt = run.xs["passage_tok"]
    return {"source": f.source, "raw": str(f.raw), "n_passages": int(f.n_passages),
            "passage_tokens": int(f.passage_tokens), "n_positions": int(f.n_positions), "n_holdout": int(f.n_holdout),
            "outlier_factor": float(f.outlier_factor), "token_cap": None if f.token_cap is None else int(f.token_cap),
            "seed": int(f.seed), "layers": run.layers, "models": {A: str(cfg.models[A].id), B: str(cfg.models[B].id)},
            "dtype": str(cfg.dtype), "passage_tok": {pt: str(cfg.models[pt].id)},
            "pairing": "word-final, legs_xfam v1",     # version tag of the pairing rule (part of the cache id)
            "smoke": run.smoke}


def _sha1_json(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def candidates(run: Run) -> Candidates:
    """The paired candidates (computed once per run from the tokenizers and WikiText; no model)."""
    if run._cands is None:
        cfg, (A, B), pt = run.cfg, run.pair, run.xs["passage_tok"]
        t0 = time.time()
        texts, ref = load_passage_texts(cfg, run.tok(pt), prefix_id_of(run.tok(pt)))
        run._ref_passages = ref
        toks = {A: run.tok(A), B: run.tok(B)}
        run._cands = build_candidates(texts, toks, {k: prefix_id_of(t) for k, t in toks.items()}, int(cfg.fit.passage_tokens))
        st = run._cands.stats
        log(f"cache: {st['n_passages']} passages (cut to whole words within {st['max_tokens']} tokens under both "
            f"tokenizers; {st['n_words_after_cut']} words cut off); {st['n_words']} words: {st['n_kept']} kept, "
            f"{st['n_dropped']} dropped {st['drops'] or ''}; passage tokens {st['passage_tokens']}; "
            f"{time.time() - t0:.0f}s")
    return run._cands


def fit_maps_passages(run: Run) -> dict:
    """Whether the passages are those of scripts/fit_map.py: sha1 of the load_passages tensor against the fit cache's
    positions.json (<cache>[/smoke]/fit), if that cache exists."""
    candidates(run)
    sha = hashlib.sha1(run._ref_passages.numpy().astype(np.int64).tobytes()).hexdigest()
    path = run.cfg.path("cache") / ("smoke" if run.smoke else "") / "fit" / "positions.json"
    other = load_json(path).get("passages_sha1") if path.exists() else None
    return {"sha1": sha, "fit_maps_positions": str(path), "fit_maps_sha1": other,
            "same": None if other is None else other == sha}


def _cache_files(run: Run, key: str) -> dict[str, Path]:
    return {"npy": run.cache_dir / f"{key}.npy", "norms": run.cache_dir / f"{key}.norms.npy",
            "done": run.cache_dir / f"{key}.done.json"}


def complete_cache(run: Run, settings: dict) -> dict | None:
    """positions.json of a complete cache with these settings; None if there is none; raises if it has others."""
    pos_path = run.cache_dir / "positions.json"
    if not pos_path.exists():
        return None
    pos = load_json(pos_path)
    if pos["settings"] != settings:
        diff = sorted(k for k in set(settings) | set(pos["settings"]) if settings.get(k) != pos["settings"].get(k))
        raise RuntimeError(f"the cross-family cache in {run.cache_dir} was built with other settings ("
                           + ", ".join(f"{k}: cache {pos['settings'].get(k)!r} vs now {settings.get(k)!r}" for k in diff)
                           + f"). Delete {run.cache_dir} and the maps fitted on it ({run.maps_root}), and every row "
                           f"made with them ({run.out / 'raw'}), or pass matching --set / --smoke")
    for key, shape in pos["shape"].items():
        mm = np.load(run.cache_dir / f"{key}.npy", mmap_mode="r")
        assert mm.shape == tuple(shape) and mm.dtype == np.float16, (
            f"{run.cache_dir / f'{key}.npy'} is {mm.dtype} {mm.shape}, positions.json says float16 {shape}")
    return pos


def stage_cache(run: Run) -> None:
    """The cache stage (module docstring)."""
    cfg, (A, B) = run.cfg, run.pair
    settings = cache_settings(run)
    if complete_cache(run, settings) is not None:
        log(f"cache: complete cache with these settings in {run.cache_dir}; skipping")
        return
    t0 = time.time()
    cands = candidates(run)
    ref = fit_maps_passages(run)
    log(f"cache: passages {'identical to' if ref['same'] else 'NOT checked against' if ref['same'] is None else 'DIFFERENT from'}"
        f" scripts/fit_map.py's ({ref['fit_maps_positions']}); load_passages sha1 {ref['sha1']}")
    run.cache_dir.mkdir(parents=True, exist_ok=True)
    cand_sha, set_sha = cands.sha1(), _sha1_json(settings)
    cpath = run.cache_dir / "candidates.json"
    if not cpath.exists() or load_json(cpath).get("sha1") != cand_sha:
        save_compact(cpath, {"sha1": cand_sha, "settings_sha1": set_sha, **cands.to_json()})
    layers, bs = run.layers, int(cfg.fit.batch_size)
    dims, plan = {}, {}
    for key in (A, B):
        files = _cache_files(run, key)
        dims[key] = int(load_json(model_dir(cfg, key) / "config.json")["hidden_size"])
        want = {"settings_sha1": set_sha, "candidates_sha1": cand_sha, "shape": [cands.n, len(layers), dims[key]],
                "layers": layers}
        ok = False
        if (files["done"].exists() and load_json(files["done"]) == want and files["npy"].exists()
                and files["norms"].exists()):
            mm = np.load(files["npy"], mmap_mode="r")
            ok = list(mm.shape) == want["shape"] and mm.dtype == np.float16
        plan[key] = (files, want, ok)
    for key, (files, want, ok) in plan.items():
        if ok:
            log(f"cache: {files['npy']} is complete (done marker matches); not recomputed")
            continue
        d = dims[key]
        files["done"].unlink(missing_ok=True)
        lm = run.lm(key)
        assert lm.d_model == d and lm.prefix_id == cands.prefix[key], f"{key}: model does not match its config/tokenizer"
        t1 = time.time()
        norms = write_pair_states(lm, cands, key, layers, files["npy"], bs)
        tmp = files["norms"].with_name(files["norms"].name + ".partial.npy")
        np.save(tmp, norms)
        os.replace(tmp, files["norms"])
        save_json(files["done"], want)
        log(f"cache: wrote {files['npy']} {tuple(want['shape'])} float16 in {time.time() - t1:.0f}s")
    norms = {key: np.load(_cache_files(run, key)["norms"]) for key in (A, B)}
    sel = select_positions(norms, cands.joint_ids(), cfg)
    st = sel["stats"]
    log(f"selection: {st['n_cand']} candidate pairs, {st['n_outlier']} outliers {st['n_outlier_by_model']}, "
        f"{st['n_capped']} capped (token cap {st['token_cap']} per (id_A, id_B) type), {st['n_fit']} fit + "
        f"{st['n_holdout']} holdout" + (" (SHRUNK: fewer pairs than requested)" if st["shrunk"] else ""))
    fit, hold = sel["fit"], sel["holdout"]
    assert len(np.intersect1d(fit, hold)) == 0 and len(hold) >= 2, "fit and holdout overlap, or < 2 holdout rows"
    rows_all = np.concatenate([fit, hold])
    save_json(run.cache_dir / "norm_stats.json", {
        "rows": "the selected fit and holdout pairs", "n_rows": len(rows_all), "layers": layers,
        "median": {k: {str(l): float(np.median(v[rows_all, i])) for i, l in enumerate(layers)} for k, v in norms.items()},
        "mean": {k: {str(l): float(v[rows_all, i].mean()) for i, l in enumerate(layers)} for k, v in norms.items()}})

    def block(idx: np.ndarray) -> dict:
        return {"cand": idx.tolist(), "passage": cands.passage[idx].tolist(), "word": cands.word[idx].tolist(),
                **{f"pos_{k}": cands.pos[k][idx].tolist() for k in (A, B)},
                **{f"token_id_{k}": cands.tok_id[k][idx].tolist() for k in (A, B)}}

    cid = _sha1_json({"settings": settings, "candidates": cand_sha, "fit": fit.tolist(), "holdout": hold.tolist()})
    save_compact(run.cache_dir / "positions.json", {
        "cache_id": cid, "settings": settings, "keys": [A, B], "n_cand": cands.n, "n_fit": len(fit),
        "n_holdout": len(hold), "layers": layers, "dtype": "float16",
        "shape": {k: [cands.n, len(layers), dims[k]] for k in (A, B)},
        "models": {k: {"id": str(cfg.models[k].id), "d_model": dims[k], "n_blocks": run.blocks[k],
                       "prefix_id": cands.prefix[k], "file": f"{k}.npy"} for k in (A, B)},
        "rows": "row c of {key}.npy is candidate c of candidates.json: h[l] at position pos[key][c] of "
                "[P_key] + ids[key][passage[c]]; fit / holdout list the selected candidate indices",
        "candidates_sha1": cand_sha, "pairing": cands.stats, "selection": st, "fit_maps_passages": ref,
        "fit": block(fit), "holdout": block(hold),
        "provenance": provenance(cfg, stage="cache", smoke=run.smoke, device=str(run.device)),
    })
    log(f"cache: complete in {time.time() - t0:.0f}s ({run.cache_dir / 'positions.json'})")


# ----------------------------------------------------------------------------- fit


def fitlog_path(run: Run) -> Path:
    """The fitlog the fit stage appends to: <results>/link_crossfamily/maps/generic/fitlog.jsonl."""
    return run.maps_root / "generic" / "fitlog.jsonl"


def fitlog_files(run: Run) -> list[Path]:
    """[fitlog_path(run)] if it exists, else []."""
    return [p for p in [fitlog_path(run)] if p.exists()]


def fitlog_rows(run: Run) -> list[dict]:
    """The rows of the fitlog (fitlog_files), in file order."""
    return [r for p in fitlog_files(run) for r in read_jsonl(p)]


def done_pairs(run: Run, store: XMapStore, cache_id: str) -> set[Pair]:
    """Pairs (la, lb) of A -> B with a map file and both fitlog rows; raises on rows fitted on another cache."""
    rows = fitlog_rows(run)
    foreign = sorted({r["cache_id"] for r in rows} - {cache_id})
    if foreign:
        raise RuntimeError(f"{[str(p) for p in fitlog_files(run)]} have rows fitted on another cache (cache_id "
                           f"{foreign}, current {cache_id}); delete {run.maps_root} and the rows made with those maps "
                           f"({run.out / 'raw'})")
    A, B = run.pair
    fwd = {(r["la"], r["lb"]) for r in rows if r["direction"] == f"{A}->{B}"}
    rev = {(r["lb"], r["la"]) for r in rows if r["direction"] == f"{B}->{A}"}
    return {p for p in fwd & rev if store.generic_path(run.pair, *p).exists()}


def stage_fit(run: Run) -> None:
    """The fit stage (module docstring)."""
    cfg, (A, B) = run.cfg, run.pair
    cache = XCache(run.cache_dir)
    if cache.settings != cache_settings(run):
        raise RuntimeError(f"the cross-family cache in {run.cache_dir} was built with other settings than this run's; "
                           "run --stage cache with the same settings (or delete that cache)")
    store = run.store("cpu")
    done = done_pairs(run, store, cache.cache_id)
    todo = [p for p in run.pairs if p not in done]
    log(f"fit: {len(run.pairs)} pairs, {len(run.pairs) - len(todo)} already done, {len(todo)} to fit on "
        f"{run.fit_device} ({cache.n_fit} fit + {cache.n_holdout} holdout pairs, cache {cache.cache_id[:12]})")
    if todo:
        if not any(s in ("grid", "test") for s in run.later("fit")):
            run.free()
        dev = torch.device(run.fit_device)
        LA, LB = sorted({la for la, _ in todo}), sorted({lb for _, lb in todo})
        t0 = time.time()
        ZA, ZB = cache.rows(A, LA, dev), cache.rows(B, LB, dev)
        log(f"fit: read {A} layers {LA} and {B} layers {LB} onto {dev} in {time.time() - t0:.0f}s")
        n = cache.n_fit
        t0 = time.time()
        times: list[float] = []
        for k, (la, lb) in enumerate(todo, 1):
            t1 = time.time()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m = fit_procrustes(ZA[la][:n], ZB[lb][:n], device=dev)
            for w in caught:
                log(f"WARNING L{la}->L{lb}: {w.message}")
            m.meta.update(la=la, lb=lb, sender=A, receiver=B, fit_source=FIT_SOURCE, cache_id=cache.cache_id)
            rev = m.reverse()
            ev_f = eval_map(m, ZA[la][n:], ZB[lb][n:], dev)
            ev_r = eval_map(rev, ZB[lb][n:], ZA[la][n:], dev)
            m.meta["diagnostics"]["holdout"] = ev_f
            path = store.generic_path(run.pair, la, lb)
            save_map(path, m)
            secs = time.time() - t1
            times.append(secs)
            diag = {k2: m.meta["diagnostics"][k2] for k2 in ("rel_residual", "alignment", "rank")}
            base = {"script": SCRIPT, "split": "holdout", "n_fit": n, "n_holdout": ev_f["n"], "cache_id": cache.cache_id,
                    "map_file": str(path.relative_to(run.maps_root / "generic")), "fit_diagnostics": diag,
                    "fit_seconds": secs}
            write_jsonl(fitlog_path(run), [
                {"direction": f"{mp.meta['sender']}->{mp.meta['receiver']}", "la": mp.meta["la"], "lb": mp.meta["lb"],
                 "sender": mp.meta["sender"], "receiver": mp.meta["receiver"], "reversed": mp is rev, "s": mp.s,
                 **{name: ev[name] for name in FIT_METRICS}, **base} for mp, ev in ((m, ev_f), (rev, ev_r))], append=True)
            el = time.time() - t0
            log(f"fit {k}/{len(todo)} {A} L{la} -> {B} L{lb}: s {m.s:.4g}, rank {diag['rank']}, fit rel_res "
                f"{diag['rel_residual']:.3f}; holdout cos {ev_f['mean_cosine']:.3f} (reverse {ev_r['mean_cosine']:.3f}), "
                f"rel_res {ev_f['rel_residual']:.3f} (reverse {ev_r['rel_residual']:.3f}); {secs:.1f}s, "
                f"~{el / k * (len(todo) - k):.0f}s left")
        d_a, d_b = int(ZA[todo[0][0]].shape[1]), int(ZB[todo[0][1]].shape[1])
        rest = times[1:] or times                            # the first fit also pays the solver's warm-up
        per, mean = statistics.median(rest), statistics.fmean(rest)
        log(f"fit: {len(todo)} pairs fitted in {time.time() - t0:.0f}s, median {per:.1f}s, mean {mean:.1f}s per pair "
            f"({d_b} x {d_a}, {n} fit rows)")
        del ZA, ZB
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    write_fit_summary(run, cache)


def write_fit_summary(run: Run, cache: XCache) -> None:
    """<results>/link_crossfamily/maps/generic/summary.json from the fitlog (the last row per direction and pair)."""
    last = {(r["direction"], r["la"], r["lb"]): r for r in fitlog_rows(run)}
    out = {}
    for d in (run.pair, run.pair[::-1]):
        got = {(la, lb): last.get((dname(d), la, lb)) for la in run.layers for lb in run.layers}
        out[dname(d)] = {
            **{mt: [[None if got[la, lb] is None else got[la, lb][mt] for lb in run.layers] for la in run.layers]
               for mt in (*FIT_METRICS, "s")},
            "missing": [[la, lb] for (la, lb), r in got.items() if r is None]}
    save_json(run.maps_root / "generic" / "summary.json", {
        "layers": run.layers, "directions": out, "n_fit": cache.n_fit, "n_holdout": cache.n_holdout,
        "cache_id": cache.cache_id, "fit_source": FIT_SOURCE, "fitlogs": [p.name for p in fitlog_files(run)],
        "index": "matrix[i][j] is the map from sender layer layers[i] to receiver layer layers[j]; metrics on the "
                 "holdout pairs (keylink.maps.eval_map); the reverse direction is LinkMap.reverse() of the A->B fit",
        "provenance": provenance(run.cfg, stage="fit", smoke=run.smoke)})
    log(f"fit: {run.maps_root / 'generic' / 'summary.json'} "
        f"({len(run.pairs) - len(out[dname(run.pair)]['missing'])}/{len(run.pairs)} pairs)")


# ----------------------------------------------------------------------------- grid


def map_fields(m: LinkMap) -> dict:
    return {"maps_cache_id": m.meta.get("cache_id"), "maps_n_fit": m.meta.get("n_fit")}


def check_maps(run: Run, d: Direction, la: int, lb: int) -> dict:
    """map_fields of the map serving d at (la, lb), read before any model is loaded; refuses (MAPS_FILE) if the run
    directory already holds rows made with maps of another fit (as run_link.py)."""
    ident = map_fields(run.store("cpu").link(d, la, lb))
    try:
        check_settings(run.out / MAPS_FILE, ident)
    except RuntimeError as e:
        raise RuntimeError(f"run_link_crossfamily: the maps were refitted since the rows in {run.out} were made: {e}") from None
    return ident


def same_maps(m: LinkMap, ident: dict, d: Direction, la: int, lb: int) -> None:
    if map_fields(m) != ident:
        raise RuntimeError(f"run_link_crossfamily: the map of {dname(d)} at L{la}->L{lb} is from another fit ({map_fields(m)}) "
                           f"than the run's other maps ({ident}); refit all maps (--stage fit)")


def grid_unit(d: Direction, p: Pair) -> tuple:
    return (dname(d), p[0], p[1], GRID_COND, MAIN)


def stage_grid(run: Run) -> None:
    """The link condition at every grid pair on validation, per direction."""
    cfg = run.cfg
    bs, n_new, seed = int(cfg.decode.batch_size), int(cfg.decode.n_new), control_seed(cfg)
    for d in run.dirs:
        data, path = run.data("val", d), run.grid_path(d)
        done, want = done_items(path), set(data.ids)
        todo = [p for p in run.pairs if not want <= done.get(grid_unit(d, p), set())]
        log(f"grid {dname(d)}: {len(run.pairs) - len(todo)} of {len(run.pairs)} pairs done, {len(todo)} to run, "
            f"{len(data.items)} items, eligible la >= {run.mins(d)[0]} and lb >= {run.mins(d)[1]}")
        if not todo:
            continue
        ident = check_maps(run, d, *todo[0])            # before any model is loaded
        sender, receiver = run.lm(d[0]), run.lm(d[1])
        t0 = time.time()
        S = states_to(collect_states(sender, data.items, run.layers, bs), receiver.device)
        log(f"grid {dname(d)}: {sender.key} states at layers {run.layers} for {len(S)} items in {time.time() - t0:.0f}s")
        store = run.store(receiver.device)
        fid = filler_id(receiver.tok, receiver.prefix_id, str(cfg.filler))
        t0 = time.time()
        for k, (la, lb) in enumerate(todo, 1):
            link = store.link(d, la, lb)
            same_maps(link, ident, d, la, lb)
            ctx = Ctx(sender=sender, receiver=receiver, la=la, lb=lb, maps={"link": link}, filler=fid, seed=seed,
                      pools=data.pools)
            n = run_xcondition(receiver, GRID_COND, data.items, ctx, {"sender": S}, path,
                               run.extra(d, la, lb, "val", fid) | ident, done.get(grid_unit(d, (la, lb)), set()),
                               bs, n_new, Ticker())
            el = time.time() - t0
            log(f"grid {dname(d)} [{k}/{len(todo)}] L{la}->L{lb}: {n} new rows; {el:.0f}s elapsed, "
                f"~{el / k * (len(todo) - k):.0f}s left")
        del S


def grid_selection(run: Run, d: Direction) -> dict | None:
    """Counts, selected and unrestricted best pair from the raw grid rows of d; None if the grid is incomplete."""
    data = run.data("val", d)
    index = index_rows(read_jsonl(run.grid_path(d)), str(run.grid_path(d)))
    counts = pair_counts(index, dname(d), GRID_COND, MAIN, data.ids, run.pairs)
    if counts is None:
        return None
    sel, unr = select_pair_x(counts, run.mins(d)), select_pair_x(counts)
    beats = not is_eligible(unr, run.mins(d)) and counts[unr] > counts[sel]
    return {"index": index, "counts": counts, "n_items": len(data.ids), "selected": sel, "unrestricted": unr,
            "unrestricted_beats_selected": beats}


# ----------------------------------------------------------------------------- test


def test_plan(run: Run, d: Direction) -> list[tuple[str, int, int, str]]:
    """[(role, la, lb, selection)] for d: the --pair, or the grid selection (plus the unrestricted pair if it beats it)."""
    if run.pair_arg is not None:
        return [("selected", run.pair_arg[0], run.pair_arg[1], "--pair")]
    g = grid_selection(run, d)
    if g is None:
        raise SystemExit(f"run_link_crossfamily --stage test: the validation grid of {dname(d)} in {run.grid_path(d)} is "
                         "incomplete, so there is no selected pair. Run --stage grid first, or pass --pair la,lb.")
    plan = [("selected", *g["selected"], "grid")]
    if g["unrestricted_beats_selected"]:
        plan.append(("unrestricted", *g["unrestricted"], "grid"))
    return plan


def check_test_rows(run: Run, d: Direction, plan: list[tuple[str, int, int, str]]) -> None:
    """Refuse to mix test rows of a role at two pairs (as run_link.py)."""
    have = {(r["role"], r["la"], r["lb"], r["selection"]) for r in read_jsonl(run.test_path(d))}
    planned = {role: (la, lb, sel) for role, la, lb, sel in plan}
    for role, la, lb, sel in have:
        clash = [(r, p) for r, p in planned.items() if (r == role and p != (la, lb, sel)) or (r != role and p[:2] == (la, lb))]
        if clash:
            raise SystemExit(f"{run.test_path(d)} has {role} rows at L{la}->L{lb} ({sel}); this run plans {clash}. "
                             "Test numbers are computed once: move that file away or use another paths.results.")


def stage_test(run: Run) -> None:
    """All ten conditions at the planned pairs on the test split, per direction."""
    cfg = run.cfg
    bs, n_new, seed = int(cfg.decode.batch_size), int(cfg.decode.n_new), control_seed(cfg)
    plans = {d: test_plan(run, d) for d in run.dirs}       # refuses before any model is loaded
    for d in run.dirs:
        check_test_rows(run, d, plans[d])
    for d in run.dirs:
        data, path = run.data("test", d), run.test_path(d)
        done, want = done_items(path), set(data.ids)
        todo = [(role, la, lb, sel, c) for role, la, lb, sel in plans[d] for c in CONDITIONS
                if not want <= done.get((dname(d), la, lb, c, MAIN), set())]
        log(f"test {dname(d)}: pairs {[(role, la, lb) for role, la, lb, _ in plans[d]]}, {len(todo)} of "
            f"{len(CONDITIONS) * len(plans[d])} condition runs to do, {len(data.items)} items, items sha256 "
            f"{data.info['sha256']}")
        if not todo:
            continue
        ident = check_maps(run, d, todo[0][1], todo[0][2])      # before any model is loaded
        sender, receiver = run.lm(d[0]), run.lm(d[1])
        las, lbs = sorted({t[1] for t in todo}), sorted({t[2] for t in todo})
        t0 = time.time()
        states = {"sender": states_to(collect_states(sender, data.items, las, bs), receiver.device),
                  "receiver": states_to(collect_states(receiver, data.items, lbs, bs), receiver.device)}
        log(f"test {dname(d)}: {sender.key} states at {las}, {receiver.key} states at {lbs} in {time.time() - t0:.0f}s")
        store = run.store(receiver.device)
        fid = filler_id(receiver.tok, receiver.prefix_id, str(cfg.filler))
        ctxs: dict[Pair, Ctx] = {}
        for k, (role, la, lb, sel, cond) in enumerate(todo, 1):
            if (la, lb) not in ctxs:
                maps = store.controls(d, la, lb)
                same_maps(maps["link"], ident, d, la, lb)
                ctxs[(la, lb)] = Ctx(sender=sender, receiver=receiver, la=la, lb=lb, maps=maps, filler=fid, seed=seed,
                                     pools=data.pools)
            t1 = time.time()
            extra = run.extra(d, la, lb, "test", fid) | {"role": role, "selection": sel} | ident
            n = run_xcondition(receiver, cond, data.items, ctxs[(la, lb)], states, path, extra,
                               done.get((dname(d), la, lb, cond, MAIN), set()), bs, n_new, Ticker())
            log(f"test {dname(d)} [{k}/{len(todo)}] {role} L{la}->L{lb} {cond}: {n} new rows, {time.time() - t1:.1f}s")
        del states


# ----------------------------------------------------------------------------- summary


def _matrix(run: Run, index: dict, d: Direction, ids: list[str], fld: str) -> list[list[float | None]]:
    out = []
    for la in run.layers:
        row = []
        for lb in run.layers:
            rows = unit_rows(index, grid_unit(d, (la, lb)), ids)
            row.append(None if rows is None else sum(bool(r[fld]) for r in rows) / len(rows))
        out.append(row)
    return out


def _fits(rows) -> list[dict]:
    got = {(r.get("maps_cache_id"), r.get("maps_n_fit")) for r in rows}
    return [{"cache_id": c, "n_fit": n} for c, n in sorted(got, key=str)]


def grid_summary(run: Run, d: Direction) -> dict:
    data = run.data("val", d)
    g = grid_selection(run, d)
    index = g["index"] if g else index_rows(read_jsonl(run.grid_path(d)), str(run.grid_path(d)))
    mins = run.mins(d)
    out = {"items": data.info, "layers": run.layers,
           "eligible": {"la_min": mins[0], "lb_min": mins[1], "frac": run.xs["eligible_frac"],
                        "blocks": {d[0]: run.blocks[d[0]], d[1]: run.blocks[d[1]]}},
           "complete": g is not None,
           "index": "acc[i][j]: link accuracy from sender layer layers[i] to receiver layer layers[j]",
           "acc": _matrix(run, index, d, data.ids, "correct"), "pool_acc": _matrix(run, index, d, data.ids, "pool_correct"),
           "maps_fits": _fits(r for k, v in index.items() if k[0] == dname(d) and k[4] == MAIN for r in v.values()),
           "selected": None, "unrestricted": None, "unrestricted_beats_selected": None}
    if g is not None:
        n = g["n_items"]
        for role in ROLES:
            la, lb = g[role]
            out[role] = {"la": la, "lb": lb, "n_correct": g["counts"][(la, lb)], "acc": g["counts"][(la, lb)] / n,
                         "eligible": is_eligible((la, lb), mins)}
        out["unrestricted_beats_selected"] = g["unrestricted_beats_selected"]
        out["note"] = ("the unrestricted best pair is below the eligible depth and beats the eligible pair; it is "
                       "tested too (role unrestricted) but never gated" if g["unrestricted_beats_selected"] else None)
    return out


def _token_counts(run: Run, d: Direction) -> dict:
    items = run.data("test", d).items
    c = token_counts(run.tok(d[0]), run.tok(d[1]), items)
    na, nb = [v[0] for v in c.values()], [v[1] for v in c.values()]
    return {"n_items": len(items), "sender_mean": sum(na) / len(na), "receiver_mean": sum(nb) / len(nb),
            "n_differ": sum(a != b for a, b in zip(na, nb)),
            "sender_minus_receiver": {str(k): v for k, v in sorted(Counter(a - b for a, b in zip(na, nb)).items())},
            "note": "message token counts on the test split; link conditions get n_A slots, self_link n_B"}


def count_match_split(got: dict[str, list[dict]]) -> dict:
    """Accuracy per condition on the items whose message has the same token count under both tokenizers (n_A == n_B)
    and on the others (keylink.metrics.acc_by; reported, not gated)."""
    aug = [{**r, "counts_match": r["n_tokens_sender"] == r["n_tokens_receiver"]} for v in got.values() for r in v]
    acc = acc_by(aug, ["condition", "counts_match"])
    n_match = sum(r["n_tokens_sender"] == r["n_tokens_receiver"] for r in got["link"])
    return {"n_match": n_match, "n_differ": len(got["link"]) - n_match,
            "acc": {c: {"match": acc.get((c, True)), "differ": acc.get((c, False))} for c in got},
            "note": "items with n_A != n_B get n_A slots in the link conditions and n_B in self_link"}


def test_summary(run: Run, d: Direction, grid: dict) -> dict:
    """Per role: the pair, completeness, condition_summary and (selected only) the verdict, as in run_link.py."""
    data, path = run.data("test", d), run.test_path(d)
    rows = [r for r in read_jsonl(path) if r["variant"] == MAIN]
    index = index_rows(rows, str(path))
    out: dict = {"items": data.info, "maps_fits": _fits(rows), "token_counts": _token_counts(run, d)}
    fits = {(f["cache_id"], f["n_fit"]) for f in out["maps_fits"] + grid["maps_fits"]}
    mins = run.mins(d)
    for role in ROLES:
        found = sorted({(r["la"], r["lb"], r["selection"]) for r in rows if r["role"] == role})
        assert len(found) <= 1, f"{path}: {role} rows at several pairs {found}"
        if not found:
            out[role] = None
            continue
        la, lb, sel = found[0]
        if sel == "grid" and grid["complete"]:
            g = grid[role]
            assert (la, lb) == (g["la"], g["lb"]), f"{path}: {role} rows at L{la}->L{lb} but the grid gives L{g['la']}->L{g['lb']}"
        got = {c: unit_rows(index, (dname(d), la, lb, c, MAIN), data.ids) for c in CONDITIONS}
        missing = [c for c, v in got.items() if v is None]
        vsel = (grid["selected"]["la"], grid["selected"]["lb"]) if grid["complete"] else None
        from_val = sel == "grid" or (vsel is not None and (la, lb) == vsel)
        entry = {"la": la, "lb": lb, "selection": sel, "complete": not missing, "missing": missing, "val_acc": None,
                 "summary": None, "verdict": None, "eligible": is_eligible((la, lb), mins),
                 "from_validation": from_val}
        if grid["complete"] and la in run.layers and lb in run.layers:
            entry["val_acc"] = grid["acc"][run.layers.index(la)][run.layers.index(lb)]
        if not missing:
            s = condition_summary([r for v in got.values() for r in v], run.cfg)
            entry["summary"] = s
            entry["by_count_match"] = count_match_split(got)
            if role == "selected":
                verdict = link_verdict(s["margin"]["point"], s["margin"]["lo"], run.cfg)
                ungated = ([f"pair L{la}->L{lb} is below the eligible depth (la >= {mins[0]}, lb >= {mins[1]})"]
                           * (not entry["eligible"])
                           + ["the pair is not the validation selection (--pair)"] * (not from_val)
                           + [f"the rows come from {len(fits)} map fits {sorted(fits, key=str)}"] * (len(fits) > 1))
                if ungated:
                    entry["ungated"], entry["verdict_if_gated"] = ungated, verdict
                else:
                    entry["verdict"] = verdict
        out[role] = entry
    return out


def examples(run: Run, d: Direction, entry: dict | None) -> dict | None:
    """The first N_EXAMPLES test items by id: message, query, both tokenisations, the partner and the generation under
    every condition at the selected pair."""
    if entry is None:
        return None
    data, path = run.data("test", d), run.test_path(d)
    la, lb = entry["la"], entry["lb"]
    index = index_rows([r for r in read_jsonl(path) if r["variant"] == MAIN], str(path))
    by_id, fld = {it["id"]: it for it in data.items}, partner_field_of(run.cfg, d[0])
    ts, tr = run.tok(d[0]), run.tok(d[1])
    out = []
    for iid in sorted(by_id)[:N_EXAMPLES]:
        it, partner = by_id[iid], by_id[by_id[iid][fld]]
        gen = {}
        for c in CONDITIONS:
            r = index.get((dname(d), la, lb, c, MAIN), {}).get(iid)
            gen[c] = None if r is None else {k: r[k] for k in ("gen_text", "correct", "correct_wrong", "n_slots",
                                                                "prompt_len") if k in r}
        sp = [ts.decode([i]) for i in ts(it["message"], add_special_tokens=False).input_ids]
        rp = [tr.decode([i]) for i in tr(it["message"], add_special_tokens=False).input_ids]
        out.append({"item_id": iid, "relation": it["relation"], "name": it["name"], "answer": it["answer"],
                    "message": it["message"], "query": it["query"], "sender_tokens": sp, "receiver_tokens": rp,
                    "n_tokens_sender": len(sp), "n_tokens_receiver": len(rp), "wrong_field": fld,
                    "wrong_item_id": partner["id"], "wrong_answer": partner["answer"], "wrong_message": partner["message"],
                    "conditions": gen})
    return {"la": la, "lb": lb, "selection": entry["selection"],
            "prompts": {"text": "[P_B] + receiver tokens of the message + query", "no_message": "[P_B] + query",
                        "self_link": "[P_B] + [filler] * n_tokens_receiver + query, the receiver's own states at lb",
                        "other slot conditions": "[P_B] + [filler] * n_tokens_sender + query, the slots overwritten at lb"},
            "items": out}


def write_summary(run: Run, stage: str) -> dict:
    """summary.json and examples.json for every direction, from the raw rows of the current items (and the fit
    summary maps/generic/summary.json again from the fitlog)."""
    if (run.cache_dir / "positions.json").exists() and fitlog_files(run):
        write_fit_summary(run, XCache(run.cache_dir))
    grid, test, ex = {}, {}, {}
    for d in run.all_dirs:
        grid[dname(d)] = grid_summary(run, d)
        test[dname(d)] = test_summary(run, d, grid[dname(d)])
        ex[dname(d)] = examples(run, d, test[dname(d)]["selected"])
    verdicts = {dn: t["selected"]["verdict"] for dn, t in test.items()
                if t["selected"] is not None and t["selected"]["verdict"] is not None}
    undecided = [dn for dn in test if dn not in verdicts]
    if "GO" in verdicts.values():
        overall = "GO"
    elif not verdicts:
        overall = None
    else:
        overall = "INCOMPLETE" if undecided else "RESCUE"
    g = run.cfg.gates
    pos_path = run.cache_dir / "positions.json"
    cache = None
    if pos_path.exists():
        pos = load_json(pos_path)
        cache = {k: pos[k] for k in ("cache_id", "n_cand", "n_fit", "n_holdout", "pairing", "selection",
                                     "fit_maps_passages", "settings")}
    fit_sum = run.maps_root / "generic" / "summary.json"
    summary = {
        "script": SCRIPT, "variant": MAIN, "smoke": run.smoke, "pair_arg": run.pair_arg,
        "directions": [dname(d) for d in run.all_dirs], "xfam_settings": run.xs,
        "eligible_min": {k: v for k, v in run.model_min.items()}, "blocks": run.blocks,
        "thresholds": {"go_margin": float(g.go_margin)},
        "verdict": {"overall": overall, "by_direction": verdicts, "undecided": undecided,
                    "rule": f"per direction at the selected pair (la, lb at or deeper than "
                            f"{run.xs['eligible_frac']} of each model's depth, selected on validation): GO iff margin >= "
                            f"{float(g.go_margin)} with lo > 0, else RESCUE. Overall GO iff a direction is GO; RESCUE "
                            "iff every direction has a verdict and none is GO; INCOMPLETE while one has none."},
        "cache": cache, "maps": {"summary": str(fit_sum), "exists": fit_sum.exists()},
        "grid": grid, "test": test,
        "provenance": provenance(run.cfg, stage=stage, smoke=run.smoke),
    }
    save_json(run.out / "summary.json", json_safe(summary))
    save_json(run.out / "examples.json", json_safe({"script": SCRIPT, "split": "test", "n_per_direction": N_EXAMPLES,
                                                    "directions": ex}))
    for dn in grid:
        sel = test[dn]["selected"]
        margin = None if sel is None or sel["summary"] is None else sel["summary"]["margin"]
        log(f"summary {dn}: grid complete {grid[dn]['complete']}, selected {grid[dn]['selected']}, unrestricted "
            f"{grid[dn]['unrestricted']}; test {None if sel is None else (sel['la'], sel['lb'], sel['complete'])}, "
            f"margin {margin}, verdict {verdicts.get(dn)}")
        if sel is not None and sel.get("ungated"):
            log(f"WARNING: summary {dn}: the test at L{sel['la']}->L{sel['lb']} ({sel['selection']}) is NOT gated: "
                f"{'; '.join(sel['ungated'])} (verdict if gated: {sel['verdict_if_gated']})")
    log(f"summary: overall verdict {overall} -> {run.out / 'summary.json'}, examples.json")
    return summary


# ----------------------------------------------------------------------------- checks before any model is loaded


def _shuffled_ready(run: Run, store: XMapStore, d: Direction, pair: Pair) -> str | None:
    """None if the shuffled control can be made for d at `pair`, else why not."""
    link = store.link(d, *pair)
    cid = link.meta.get("cache_id")
    if list((store.shuffled_dir / dslug(d)).glob(f"L{pair[0]}_L{pair[1]}_seed{store.seed}_{str(cid)[:16]}.pt")):
        return None
    pos = run.cache_dir / "positions.json"
    if not pos.exists():
        return (f"the shuffled control needs the cross-family cache {run.cache_dir} (--stage cache"
                f"{' --smoke' if run.smoke else ''}) or a cached shuffled map under {store.shuffled_dir / dslug(d)}")
    if load_json(pos).get("cache_id") != cid:
        return f"the cache in {run.cache_dir} is not the one the maps were fitted on (cache_id {cid})"
    return None


def validate(run: Run) -> None:
    """Everything that can be checked without weights, before any model is loaded: model configs and layers,
    eligibility, tokenizers, prefix and filler ids, the WikiText files, the made-up items (partners under the sender
    tokenizer, pools under the receiver tokenizer), and the files the first stage needs. Raises SystemExit."""
    cfg, stages, errors = run.cfg, run.stages, []
    keys = list(dict.fromkeys(k for d in run.all_dirs for k in d))
    need = run.layers + (list(run.pair_arg) if run.pair_arg else [])
    for k in keys:
        if max(need) >= run.blocks[k]:
            errors.append(f"{k} has {run.blocks[k]} blocks; layers {need} must be < {run.blocks[k]}")
    for d in run.all_dirs:
        if not any(is_eligible(p, run.mins(d)) for p in run.pairs):
            errors.append(f"{dname(d)}: no grid pair has la >= {run.mins(d)[0]} and lb >= {run.mins(d)[1]} "
                          f"(layers {run.layers})")
    if run.xs["passage_tok"] not in cfg.models:
        errors.append(f"xfam.passage_tok {run.xs['passage_tok']!r} is not in cfg.models")
    if errors:
        raise SystemExit("run_link_crossfamily: refusing to start:\n  " + "\n  ".join(errors))
    for k in keys:
        tok = run.tok(k)
        if not tok.is_fast:
            errors.append(f"{k}: tokenizer is not a fast tokenizer (offsets are needed)")
    for d in run.all_dirs:
        tok = run.tok(d[1])
        try:
            filler_id(tok, prefix_id_of(tok), str(cfg.filler))
        except AssertionError as e:
            errors.append(f"{dname(d)}: filler: {e}")
    pos_path = run.cache_dir / "positions.json"
    if "cache" not in stages and pos_path.exists():
        cache_layers = [int(l) for l in load_json(pos_path)["layers"]]
        if cache_layers != run.layers:        # e.g. a summary without the --set grid.layers of the cache and fit runs
            errors.append(f"the cross-family cache {run.cache_dir} (and the maps fitted on it) has layers "
                          f"{cache_layers}, this run {run.layers}: pass --set \"grid.layers={cache_layers}\" as for the "
                          "cache and fit stages")
    if "cache" in stages:
        raw = Path(cfg.fit.raw)
        ensure_wikitext(raw if raw.is_absolute() else cfg.path("root") / raw)    # downloaded on first use
    if any(s in stages for s in ROW_STAGES):
        for d in run.all_dirs:
            for split in ("val", "test"):
                data = run.data(split, d)
                fld = partner_field_of(cfg, d[0])
                errors += [f"{dname(d)} {split}: {e}" for e in check_partners(data.items, run.tok(d[0]), run.tok(d[1]), fld)][:5]
                for rel in sorted({it["relation"] for it in data.items}):
                    try:
                        ids = pool_first_ids(run.tok(d[1]), data.pools[rel])
                    except (ValueError, KeyError) as e:
                        errors.append(f"{dname(d)}: pool {rel}: {e}")
                        continue
                    bad = [it["id"] for it in data.items if it["relation"] == rel
                           and first_token_id(run.tok(d[1]), it["answer"]) not in ids]
                    if bad:
                        errors.append(f"{dname(d)}: answers of {bad[:3]} are not in the {rel} pool")
    first = stages[0]
    store = run.store("cpu")
    if first == "fit":
        try:
            c = XCache(run.cache_dir)
            if c.settings != cache_settings(run):
                errors.append(f"the cache in {run.cache_dir} was built with other settings; run --stage cache")
        except FileNotFoundError as e:
            errors.append(str(e))
    if first in ("grid", "test"):
        for d in run.dirs:
            if first == "grid":
                pairs = run.pairs
            else:
                try:
                    pairs = [(la, lb) for _, la, lb, _ in test_plan(run, d)]
                except SystemExit as e:
                    errors.append(str(e))
                    continue
            missing = [str(store.generic_path(d, *p)) for p in pairs if not store.generic_path(d, *p).exists()]
            if missing:
                errors.append(f"{dname(d)}: {len(missing)} maps missing, e.g. {missing[:2]} (--stage fit"
                              f"{' --smoke' if run.smoke else ''})")
                continue
            m = store.link(d, *pairs[0])
            dims = tuple(int(load_json(model_dir(cfg, k) / "config.json")["hidden_size"]) for k in (d[1], d[0]))
            if (m.d_B, m.d_A) != dims:
                errors.append(f"{dname(d)}: map is {m.d_B} x {m.d_A}, the models need {dims[0]} x {dims[1]}")
            if first == "test":
                for p in pairs:
                    why = _shuffled_ready(run, store, d, p)
                    if why:
                        errors.append(f"{dname(d)}: {why}")
    if "test" in stages and first != "test" and "cache" not in stages and not (run.cache_dir / "positions.json").exists():
        if not any((store.shuffled_dir / dslug(d)).glob("*.pt") for d in run.dirs):
            errors.append(f"the test stage's shuffled control needs the cross-family cache {run.cache_dir} "
                          f"(positions.json missing; --stage cache{' --smoke' if run.smoke else ''})")
    if errors:
        raise SystemExit("run_link_crossfamily: refusing to start:\n  " + "\n  ".join(errors))


# ----------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/link.yaml")
    p.add_argument("--set", action="append", default=[], metavar="A.B=VALUE",
                   help="config override; xfam.KEY=VALUE sets a cross-family setting")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fit-device", help="device of the fit stage (default: --device)")
    p.add_argument("--smoke", action="store_true", help="cfg.smoke sizes; outputs under the smoke subdirectories")
    p.add_argument("--stage", type=parse_stages, required=True,
                   help="all, or a comma-separated subset of cache,fit,grid,test,summary (run in that order)")
    p.add_argument("--pair", type=parse_pair, help="la,lb: test at this pair instead of the grid selection")
    p.add_argument("--directions", help="subset of xfam.directions, e.g. llama8:q7 (or 'llama8->q7', quoted)")
    args = p.parse_args(argv)
    if args.pair is not None and "test" not in args.stage:
        p.error("--pair applies to the test stage only")
    if args.pair is not None and "grid" in args.stage:
        p.error("--pair replaces the grid selection; run the grid stage separately")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    run = make_run(args)
    log(f"run_link_crossfamily: stages {run.stages}, directions {[dname(d) for d in run.dirs]} (of "
        f"{[dname(d) for d in run.all_dirs]}), layers {run.layers}, eligible minima {run.model_min}, out {run.out}, "
        f"cache {run.cache_dir}" + (", SMOKE" if run.smoke else ""))
    validate(run)
    if any(s in run.stages for s in ROW_STAGES):
        d0 = run.all_dirs[0]
        keys = list(dict.fromkeys(k for d in run.all_dirs for k in d))
        check_settings(run.out / "settings.json", {
            "models": {k: str(run.cfg.models[k].id) for k in keys}, "dtype": str(run.cfg.dtype),
            "filler": str(run.cfg.filler), "madeup_seed": run.data("val", d0).info["seed"],
            "items_sha256": run.data("val", d0).info["sha256"], "n_new": int(run.cfg.decode.n_new),
            "control_seed": control_seed(run.cfg), "smoke": run.smoke, "directions": [list(d) for d in run.all_dirs],
            "eligible_frac": run.xs["eligible_frac"]} | cap_settings(run.cfg))
    for stage in run.stages:
        t1 = time.time()
        log(f"run_link_crossfamily: stage {stage}")
        if stage == "cache":
            stage_cache(run)
        elif stage == "fit":
            stage_fit(run)
        elif stage == "grid":
            stage_grid(run)
        elif stage == "test":
            stage_test(run)
        log(f"run_link_crossfamily: stage {stage} done in {time.time() - t1:.0f}s")
    run.free()
    if any(s in run.stages for s in ROW_STAGES):
        write_summary(run, ",".join(run.stages))
    log(f"run_link_crossfamily: done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
