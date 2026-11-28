"""What scripts/run_link.py and scripts/run_link_crossfamily.py share.

- directions and smoke settings: config_directions, parse_directions, apply_smoke, grid_layers, control_seed;
- data: load_data (one split of the made-up facts, the pools and the sha256 of the items file; smoke subsets and
  paraphrased queries), spread, close_under, partner_field_of;
- maps: FitCache (the fit cache of scripts/fit_map.py) and MapStore (generic, shuffled and random maps for a direction
  and a layer pair);
- running: run_condition (one condition for one Ctx, resumable by item), done_items, states_to, check_settings;
- summaries: index_rows, unit_rows, condition_summary, pair_counts, select_pair, json_safe.

Directions are (sender, receiver) model keys. Maps are fitted for the fit pair cfg.directions[0] = (A0, B0) only
(scripts/fit_map.py): <results>/maps/generic/A0_B0/L{i}_L{j}.pt sends A0's h[i] to B0's h[j] (a --smoke run of every
script uses <results>/smoke/maps and <cache>/smoke/fit instead, see maps_dir and fit_cache_dir). Direction (A0, B0) at
(la, lb) uses L{la}_L{lb}; direction (B0, A0) at (la, lb) uses L{lb}_L{la}.reverse(). The shuffled control is
fit_shuffled on the fit-cache rows of the direction itself (ZA = sender rows at la, ZB = receiver rows at lb), cached
under <results>/maps/shuffled/; the random control is random_map of the link map. Both take cfg.fit.seed, and so does
Ctx.seed (the random_states draws).

Raw rows carry ROW_UNIT + item_id; a unit is complete when it has one row for every current item.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from keylink.conditions import CONDITIONS, FAMILY, Ctx, States, build_batches
from keylink.config import Cfg, model_dir
from keylink.data.madeup import WRONG_FIELD, dataset_dir, file_sha256, load_items, load_pools
from keylink.evalloop import run_rows
from keylink.hf import LM
from keylink.io import load_json, log, read_jsonl, save_json, write_jsonl
from keylink.maps import LinkMap, fit_shuffled, load_map, random_map, save_map
from keylink.metrics import (AUDIT_CONDITIONS, MARGIN_CONTROLS, aligned_correct, audit_decomposition, link_score,
                             paired_bootstrap, restricted_choice_acc, retention)

Direction = tuple[str, str]
ROW_UNIT = ("direction", "la", "lb", "condition", "variant")   # a raw row's unit; with item_id its resume key
STATS_RTOL = 1e-5            # shuffled vs link map: means and scale come from the same cache rows


# ----------------------------------------------------------------------------- directions, smoke, seeds


def dname(d: Direction) -> str:
    """'A->B'."""
    return f"{d[0]}->{d[1]}"


def dslug(d: Direction) -> str:
    """'A_B' (file names)."""
    return f"{d[0]}_{d[1]}"


def config_directions(cfg: Cfg) -> list[Direction]:
    """cfg.directions as tuples; [0] is the fit pair and every other entry must be its reverse."""
    dirs = [(str(a), str(b)) for a, b in cfg.directions]
    assert dirs and len(set(dirs)) == len(dirs), f"directions must be distinct and non-empty, got {dirs}"
    a0, b0 = dirs[0]
    assert a0 != b0 and all(d in ((a0, b0), (b0, a0)) for d in dirs), (
        f"directions must be [A, B] and optionally [B, A] (maps are fitted for directions[0] only), got {dirs}")
    return dirs


def parse_directions(spec: str | None, cfg: Cfg) -> list[Direction]:
    """--directions "A:B,B:A" (or "A->B,...", quoted in a shell) -> the listed cfg.directions; None -> all of them."""
    allowed = config_directions(cfg)
    if spec is None:
        return allowed
    out: list[Direction] = []
    for part in spec.split(","):
        part = part.strip()
        bits = part.split("->") if "->" in part else part.split(":")
        if len(bits) != 2 or not all(b.strip() for b in bits):
            raise ValueError(f"--directions entry {part!r} is not of the form A:B or A->B")
        d = (bits[0].strip(), bits[1].strip())
        if d not in allowed:
            raise ValueError(f"--directions entry {part!r} is not one of cfg.directions {[dname(x) for x in allowed]}")
        if d in out:
            raise ValueError(f"--directions lists {dname(d)} twice")
        out.append(d)
    return out


def grid_layers(cfg: Cfg) -> list[int]:
    """cfg.grid.layers as distinct increasing non-negative ints."""
    layers = [int(l) for l in cfg.grid.layers]
    assert layers and layers == sorted(set(layers)) and layers[0] >= 0, f"grid.layers must be increasing ints >= 0: {layers}"
    return layers


def apply_smoke(cfg: Cfg) -> None:
    """--smoke, in place: grid.layers = smoke.layers. If no smoke layer reaches grid.eligible_min, eligible_min is
    lowered to the largest smoke layer (logged and visible in the summary's config), so selection and verdict code run."""
    layers = [int(l) for l in cfg.smoke.layers]
    cfg.grid.layers = layers
    if max(layers) < int(cfg.grid.eligible_min):
        log(f"SMOKE: no smoke layer {layers} reaches grid.eligible_min {cfg.grid.eligible_min}; "
            f"lowered to {max(layers)} for this smoke run")
        cfg.grid.eligible_min = max(layers)


def control_seed(cfg: Cfg) -> int:
    """Seed of the shuffled and random maps and of Ctx.seed (random_states): cfg.fit.seed."""
    return int(cfg.fit.seed)


def fit_cache_dir(cfg: Cfg, smoke: bool = False) -> Path:
    """The fit cache of scripts/fit_map.py: <cache>/fit, or <cache>/smoke/fit for --smoke runs (so a smoke run never
    touches, or blocks, the real cache)."""
    return cfg.path("cache") / ("smoke" if smoke else "") / "fit"


def maps_dir(cfg: Cfg, smoke: bool = False) -> Path:
    """<results>/maps (or <results>/smoke/maps for --smoke runs): generic/ from scripts/fit_map.py (fitlog.jsonl,
    summary.json, A0_B0/L{i}_L{j}.pt) and shuffled/ from MapStore."""
    return cfg.path("results") / ("smoke" if smoke else "") / "maps"


# ----------------------------------------------------------------------------- data


@dataclass
class Data:
    """One split of the made-up facts as used by a run: items (file order), pools, and provenance info."""

    items: list[dict]
    pools: dict[str, list[str]]
    info: dict          # split, seed, file, sha256, paraphrase, n_split, n_items, smoke

    @property
    def ids(self) -> list[str]:
        return [it["id"] for it in self.items]


def partner_field_of(cfg: Cfg, key: str) -> str:
    """Item field naming the wrong-message partner for sender `key` (from its config.json model_type, no weights)."""
    mt = load_json(model_dir(cfg, key) / "config.json")["model_type"]
    assert mt in FAMILY, f"{key}: model_type {mt!r} has no made-up-facts partner field (known: {sorted(FAMILY)})"
    return WRONG_FIELD[FAMILY[mt]]


def close_under(subset: Sequence[dict], universe: Sequence[dict], field: str) -> list[dict]:
    """Items of `universe` reachable from `subset` by following item[field] (partner) links, in universe order."""
    by_id = {it["id"]: it for it in universe}
    assert len(by_id) == len(universe), "duplicate item ids"
    keep: set[str] = set()
    todo = [it["id"] for it in subset]
    while todo:
        iid = todo.pop()
        if iid in keep:
            continue
        assert iid in by_id, f"item {iid!r} (a {field} partner) is not in the split"
        keep.add(iid)
        todo.append(by_id[iid][field])
    return [it for it in universe if it["id"] in keep]


def spread(items: Sequence[dict], n: int, field: str | None = None) -> list[dict]:
    """n items taken round robin over relations (in order of first appearance), returned in file order.

    With `field`, each relation's items are taken smallest partner closure first and the result is closed under
    partners (so it can hold more than n items); link and wrong_message then find every partner.
    """
    assert 1 <= n, f"need n >= 1, got {n}"
    by_rel: dict[str, list[dict]] = {}
    for it in items:
        by_rel.setdefault(it["relation"], []).append(it)
    if field is not None:
        for rel, its in by_rel.items():
            size = {it["id"]: len(close_under([it], items, field)) for it in its}
            by_rel[rel] = sorted(its, key=lambda it: size[it["id"]])   # stable: file order within a size
    picks: list[dict] = []
    k = 0
    while len(picks) < min(n, len(items)):
        for its in by_rel.values():
            if k < len(its) and len(picks) < n:
                picks.append(its[k])
        k += 1
    if field is not None:
        return close_under(picks, items, field)
    ids = {it["id"] for it in picks}
    return [it for it in items if it["id"] in ids]


def items_cap(cfg: Cfg, split: str) -> int | None:
    """cfg.limits.<split>_items: the cap on made-up items of `split` for a shortened run (None: every item; no limits
    section: None)."""
    lim = cfg.get("limits") if isinstance(cfg, Mapping) else None
    v = None if not lim else lim.get(f"{split}_items")
    if v is None:
        return None
    assert int(v) >= 1, f"limits.{split}_items must be null or >= 1, got {v!r}"
    return int(v)


def cap_settings(cfg: Cfg) -> dict:
    """{"items_cap": {"val": n, "test": m}} if either split is capped, else {}: added to every settings.json, so a
    capped run never resumes into, or mixes with, rows of an uncapped run (or another cap), and an uncapped run's
    settings.json is unchanged."""
    caps = {sp: items_cap(cfg, sp) for sp in ("val", "test")}
    return {"items_cap": caps} if any(v is not None for v in caps.values()) else {}


def load_data(cfg: Cfg, split: str, *, seed: int | None = None, paraphrase: bool = False,
              smoke_n: int | None = None, partner_field: str | None = None) -> Data:
    """Items of `split` ("val" or "test") of made-up seed `seed` (default cfg.madeup.seed) and the pools.

    paraphrase: every item's query becomes its query_paraphrase. smoke_n: spread(items, smoke_n,
    partner_field). Otherwise, with a cap (items_cap: limits.val_items / limits.test_items), spread(items, cap,
    partner_field), which is closed under partners and can hold a few more items than the cap. info records the items
    file and its sha256 (and "cap" when capped).
    """
    s = int(cfg.madeup.seed if seed is None else seed)
    items = load_items(cfg, split, seed=s)
    pools = load_pools(cfg, seed=s)
    path = dataset_dir(cfg, s) / "items.jsonl"
    n_split = len(items)
    cap = None if smoke_n is not None else items_cap(cfg, split)
    if smoke_n is not None:
        items = spread(items, int(smoke_n), partner_field)
    elif cap is not None and cap < n_split:
        items = spread(items, cap, partner_field)
    if paraphrase:
        items = [{**it, "query": it["query_paraphrase"]} for it in items]
    info = {"split": split, "seed": s, "file": str(path), "sha256": file_sha256(path), "paraphrase": paraphrase,
            "n_split": n_split, "n_items": len(items), "smoke": smoke_n is not None}
    if cap is not None:
        info["cap"] = cap
    return Data(items=items, pools=pools, info=info)


# ----------------------------------------------------------------------------- maps


class FitCache:
    """The fit cache of scripts/fit_map.py in fit_cache_dir(cfg, smoke): {key}.npy float16
    [n_fit + n_holdout, n_layers, d] (rows [0, n_fit) are the fit positions) and positions.json (n_fit, n_holdout,
    layers, shape, cache_id)."""

    def __init__(self, cfg: Cfg, smoke: bool = False) -> None:
        self.dir = fit_cache_dir(cfg, smoke)
        pos_path = self.dir / "positions.json"
        if not pos_path.exists():
            raise FileNotFoundError(f"no complete fit cache in {self.dir} (positions.json missing); "
                                    f"run scripts/fit_map.py --stage cache{' --smoke' if smoke else ''}")
        pos = load_json(pos_path)
        self.cache_id: str = pos["cache_id"]
        self.n_fit, self.n_holdout = int(pos["n_fit"]), int(pos["n_holdout"])
        self.layers = [int(l) for l in pos["layers"]]
        assert self.layers == [int(l) for l in pos["settings"]["cache_layers"]], (
            f"{pos_path}: layers {self.layers} != settings.cache_layers {pos['settings']['cache_layers']}")
        self.shape = {k: tuple(v) for k, v in pos["shape"].items()}

    def fit_rows(self, key: str, layer: int) -> np.ndarray:
        """The fit rows of model `key` at `layer`: float16 [n_fit, d], read into memory."""
        assert layer in self.layers, f"layer {layer} is not cached (cache layers {self.layers})"
        assert key in self.shape, f"model {key!r} is not in the fit cache (has {sorted(self.shape)})"
        mm = np.load(self.dir / f"{key}.npy", mmap_mode="r")
        want = (self.n_fit + self.n_holdout, len(self.layers), self.shape[key][2])
        assert mm.dtype == np.float16 and mm.shape == want == self.shape[key], (
            f"{self.dir / f'{key}.npy'} is {mm.dtype} {mm.shape}, positions.json says float16 {self.shape[key]}")
        return np.ascontiguousarray(mm[:self.n_fit, self.layers.index(layer)])


def _expect(m: LinkMap, where: Path | str, **want: Any) -> None:
    """Assert m.meta[k] == v for every k, v in want."""
    bad = {k: (m.meta.get(k), v) for k, v in want.items() if m.meta.get(k) != v}
    assert not bad, f"{where}: map meta differs from what this run needs (field: (map, needed)): {bad}"


def _same_stats(m: LinkMap, ref: LinkMap, where: Path | str) -> None:
    """Assert m has ref's means and scale (they come from the same fit rows)."""
    ok = (math.isclose(m.s, ref.s, rel_tol=STATS_RTOL)
          and all(torch.allclose(a, b, rtol=STATS_RTOL, atol=STATS_RTOL * float(b.abs().max()))
                  for a, b in ((m.mu_A, ref.mu_A), (m.mu_B, ref.mu_B))))
    assert ok, (f"{where}: means or scale differ from the link map's (s {m.s} vs {ref.s}); the map and the link map "
                "were not fitted on the same cache rows")


class MapStore:
    """Link, shuffled and random maps for a direction of the fit pair at (la, lb) (see the module docstring).
    smoke: read the maps and the fit cache of a --smoke fit_maps run (maps_dir / fit_cache_dir)."""

    def __init__(self, cfg: Cfg, device: str | torch.device, smoke: bool = False) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.smoke = smoke
        self.pair = config_directions(cfg)[0]
        self.generic_dir = maps_dir(cfg, smoke) / "generic" / dslug(self.pair)
        self.shuffled_dir = maps_dir(cfg, smoke) / "shuffled"
        self.seed = control_seed(cfg)
        self._cache: FitCache | None = None

    def _orient(self, d: Direction, la: int, lb: int) -> tuple[bool, int, int]:
        """(forward?, layer on A0, layer on B0) of the fitted map serving direction d at (la, lb)."""
        assert d in (self.pair, self.pair[::-1]), f"direction {dname(d)} is not the fit pair {dname(self.pair)} or its reverse"
        return (True, la, lb) if d == self.pair else (False, lb, la)

    def generic_path(self, d: Direction, la: int, lb: int) -> Path:
        _, i, j = self._orient(d, la, lb)
        return self.generic_dir / f"L{i}_L{j}.pt"

    def link(self, d: Direction, la: int, lb: int) -> LinkMap:
        """The generic WikiText map for d at (la, lb): the fitted A0->B0 map, reversed for B0->A0 (float32, cpu)."""
        fwd, i, j = self._orient(d, la, lb)
        path = self.generic_dir / f"L{i}_L{j}.pt"
        if not path.exists():
            raise FileNotFoundError(f"generic map {path} is missing; run scripts/fit_map.py{' --smoke' if self.smoke else ''}"
                                    f" (--pairs {i}:{j} for a pair off the grid)")
        m = load_map(path)
        _expect(m, path, kind="procrustes", la=i, lb=j, sender=self.pair[0], receiver=self.pair[1])
        m = m if fwd else m.reverse()
        _expect(m, path, la=la, lb=lb, sender=d[0], receiver=d[1])
        return m

    def cache(self) -> FitCache:
        if self._cache is None:
            self._cache = FitCache(self.cfg, self.smoke)
        return self._cache

    def shuffled(self, d: Direction, la: int, lb: int, link: LinkMap) -> LinkMap:
        """fit_shuffled on the fit-cache rows of d at (la, lb), cached under <results>/maps/shuffled/. The file name holds
        the link map's cache id and the seed, so a map fitted on another cache is never picked up."""
        cid = link.meta.get("cache_id")
        assert isinstance(cid, str) and cid, f"link map {dname(d)} L{la}_L{lb} has no cache_id in its meta"
        path = self.shuffled_dir / dslug(d) / f"L{la}_L{lb}_seed{self.seed}_{cid[:16]}.pt"
        want = dict(kind="shuffled", la=la, lb=lb, sender=d[0], receiver=d[1], seed=self.seed, cache_id=cid)
        if path.exists():
            m = load_map(path)
        else:
            cache = self.cache()
            assert cache.cache_id == cid, (f"the fit cache in {cache.dir} (cache_id {cache.cache_id}) is not the one the "
                                           f"generic maps were fitted on ({cid}); refit the maps or restore the cache")
            log(f"shuffled map {dname(d)} L{la}_L{lb}: reading the fit cache rows ({cache.dir}) and fitting")
            m = fit_shuffled(cache.fit_rows(d[0], la), cache.fit_rows(d[1], lb), seed=self.seed, device=self.device)
            m.meta.update(la=la, lb=lb, sender=d[0], receiver=d[1], fit_source=link.meta.get("fit_source"), cache_id=cid)
            save_map(path, m)
            log(f"shuffled map {dname(d)} L{la}_L{lb}: fitted on {m.meta['n_fit']} mis-paired cache rows -> {path}")
        _expect(m, path, **want)
        _same_stats(m, link, path)
        return m

    def random(self, link: LinkMap) -> LinkMap:
        """Haar-random semi-orthogonal map with link's shape, means and scale (seed cfg.fit.seed)."""
        return random_map(link, self.seed)

    def controls(self, d: Direction, la: int, lb: int) -> dict[str, LinkMap]:
        """{"link", "shuffled", "random"} for d at (la, lb), as Ctx.maps."""
        link = self.link(d, la, lb)
        return {"link": link, "shuffled": self.shuffled(d, la, lb, link), "random": self.random(link)}


# ----------------------------------------------------------------------------- running


def states_to(st: States, device: torch.device) -> States:
    """The same States with every tensor on `device` (maps are then applied there)."""
    return States(st.key, st.layers, {k: v.to(device) for k, v in st.items()})


def index_rows(rows: Iterable[dict], where: str = "rows") -> dict[tuple, dict[str, dict]]:
    """{ROW_UNIT values: {item_id: row}}; raises on a duplicate (unit, item) row."""
    out: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        key = tuple(r[f] for f in ROW_UNIT)
        got = out.setdefault(key, {})
        assert r["item_id"] not in got, f"{where}: two rows for unit {key} and item {r['item_id']!r}"
        got[r["item_id"]] = r
    return out


def done_items(path: Path) -> dict[tuple, set[str]]:
    """{ROW_UNIT values: item ids with a row} for a raw jsonl."""
    return {k: set(v) for k, v in index_rows(read_jsonl(path), str(path)).items()}


def run_condition(lm: LM, cond: str, items: list[dict], ctx: Ctx, states: dict | None, path: Path, extra: dict,
                  done: set[str], batch_size: int, n_new: int) -> int:
    """Decode condition `cond` for every item whose id is not in `done` and append those rows to `path`.

    Batches are built over all `items` (so wrong-message partners are found and batch composition does not depend on
    what is done); a batch without a missing item is skipped. Returns the number of rows written.
    """
    todo = {it["id"] for it in items} - done
    if not todo:
        return 0
    rows: list[dict] = []
    for batch in build_batches(cond, items, ctx, batch_size, states):
        if todo.isdisjoint(m["item_id"] for m in batch.meta):
            continue
        rows += [r for r in run_rows(lm, [batch], n_new=n_new, extra=extra) if r["item_id"] in todo]
    assert sorted(r["item_id"] for r in rows) == sorted(todo), f"{cond}: decoded rows do not cover the missing items"
    write_jsonl(path, rows, append=True)
    return len(rows)


def check_settings(path: Path, settings: dict) -> None:
    """Refuse to add rows to an output directory whose settings.json records other settings; write it if absent."""
    settings = json.loads(json.dumps(settings))
    if path.exists():
        old = load_json(path)
        diff = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
        if diff:
            raise RuntimeError(f"{path.parent} holds rows made with other settings ("
                               + "; ".join(f"{k}: there {old.get(k)!r}, now {settings.get(k)!r}" for k in diff)
                               + "). Use --variant NAME (run_link.py), another paths.results, or delete that directory.")
    else:
        save_json(path, settings)


# ----------------------------------------------------------------------------- summaries


def json_safe(obj: Any) -> Any:
    """obj with nan/inf floats as None (undefined, e.g. a link score with text <= floor) and tuples as lists."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return json_safe(obj.item())
    if isinstance(obj, Mapping):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def unit_rows(index: Mapping[tuple, Mapping[str, dict]], unit: tuple, ids: Sequence[str]) -> list[dict] | None:
    """The rows of `unit` (ROW_UNIT values) for `ids`, in `ids` order, from index_rows; None if any id lacks a row."""
    got = index.get(unit, {})
    if any(i not in got for i in ids):
        return None
    return [got[i] for i in ids]


def _mean(rows: Sequence[dict], field: str) -> float:
    vals = [float(r[field]) for r in rows]
    return sum(vals) / len(vals)


def condition_summary(rows: Sequence[dict], cfg: Cfg) -> dict:
    """Metrics over the rows of one direction, pair and variant (each present condition covering the same items).

    acc and acc_ci (paired bootstrap, cfg.stats) per condition; margin (link minus the best control, re-selected inside
    every resample) with its interval and the best control at the point estimate; link score (floor = no_message,
    ceiling = text) and retention (vs self_link); restricted-choice accuracy per condition; the audit decomposition
    OPE / OME / CAG with intervals; how often link and wrong_message give the wrong message's answer; mean
    injected and native state norms per condition. A metric whose conditions are absent is None.
    """
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]
    assert conds, "no rows"
    assert all(r["condition"] in CONDITIONS for r in rows), "rows of an unknown condition"
    correct = aligned_correct(rows, conds)
    acc = {c: float(v.mean()) for c, v in correct.items()}
    st = cfg.stats
    boot = dict(n_boot=int(st.n_boot), level=float(st.level), seed=int(st.seed))
    by_cond = {c: [r for r in rows if r["condition"] == c] for c in conds}
    controls = [c for c in MARGIN_CONTROLS if c in acc]
    out: dict[str, Any] = {
        "n_items": len(next(iter(correct.values()))), "conditions": conds, "acc": acc,
        "acc_ci": {c: paired_bootstrap({c: correct[c]}, f"acc:{c}", **boot) for c in conds},
        "margin": paired_bootstrap(correct, "margin", **boot) if "link" in acc and controls else None,
        "best_control": max(controls, key=lambda c: acc[c]) if controls else None,
        "link_score": (link_score(acc["link"], acc["no_message"], acc["text"])
                       if {"link", "no_message", "text"} <= acc.keys() else None),
        "retention": (retention(acc["link"], acc["no_message"], acc["self_link"])
                      if {"link", "no_message", "self_link"} <= acc.keys() else None),
        "restricted_choice": restricted_choice_acc(rows),
        "audit": audit_decomposition(correct, **boot) if set(AUDIT_CONDITIONS) <= acc.keys() else None,
        "wrong_answer_rate": {c: _mean(by_cond[c], "correct_wrong") for c in ("link", "wrong_message") if c in by_cond},
        "inj_norm": {c: _mean(v, "inj_norm") for c, v in by_cond.items() if "inj_norm" in v[0]},
        "native_norm": {c: _mean(v, "native_norm") for c, v in by_cond.items() if "native_norm" in v[0]},
    }
    return out


def pair_counts(index: Mapping[tuple, Mapping[str, dict]], direction: str, condition: str, variant: str,
                ids: Sequence[str], pairs: Sequence[tuple[int, int]], field: str = "correct"
                ) -> dict[tuple[int, int], int] | None:
    """{(la, lb): number of items with row[field] true} over `ids` for every pair; None unless every pair covers every id."""
    out = {}
    for la, lb in pairs:
        got = unit_rows(index, (direction, la, lb, condition, variant), ids)
        if got is None:
            return None
        out[(la, lb)] = sum(bool(r[field]) for r in got)
    return out


def select_pair(counts: Mapping[tuple[int, int], int], eligible_min: int | None = None) -> tuple[int, int]:
    """The pair with the most correct items among pairs with both layers >= eligible_min (all pairs if None);
    ties go to the larger lb, then the larger la."""
    pool = [p for p in counts if eligible_min is None or min(p) >= eligible_min]
    if not pool:
        raise ValueError(f"no pair with both layers >= {eligible_min} among {sorted(counts)}")
    return max(pool, key=lambda p: (counts[p], p[1], p[0]))
