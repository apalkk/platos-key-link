"""The link between two models of one family (same tokenizer): the message as rotated states, against text and controls.

    python scripts/run_link.py --config configs/link.yaml --stage grid|test|summary [--set a.b=value ...]
                               [--device cuda:0] [--smoke] [--pair la,lb] [--variant NAME] [--directions A:B,...]

Needs the maps of scripts/fit_map.py. The ten conditions are those of keylink.conditions.

--stage grid   per direction, the link condition at every (la, lb) of the grid on the validation split. Sender states
               are collected once per direction at every grid layer and kept on the device, where the maps are
               applied; rows are appended per pair; resume per (direction, la, lb).
               Selection: among pairs with both layers >= grid.eligible_min, the most correct validation items;
               ties go to the larger lb, then the larger la. The unrestricted best pair is chosen the same way over
               all pairs.
--stage test   per direction, all ten conditions at the selected pair on the test split, and also at the unrestricted
               best pair if it has a layer below eligible_min and strictly more correct validation items than the
               selected pair (role "unrestricted": reported, never gated). Refuses to run unless the validation grid of
               every direction is complete, or --pair la,lb is given (then only that pair, for every direction).
--stage summary  rewrite summary.json from the raw rows (no model is loaded).
Every stage ends by rewriting summary.json from all raw rows of the run directory.

Maps (keylink.runner.MapStore): link = the generic map <results>/maps/generic/A0_B0/L{la}_L{lb}.pt, reversed for the
reverse direction; shuffled = fit_shuffled on the fit cache rows of the direction (cached in <results>/maps/shuffled);
random = random_map of the link map. Control seed cfg.fit.seed. With --smoke the maps and the fit cache are those of
scripts/fit_map.py --smoke: <results>/smoke/maps and <cache>/smoke/fit.

Summary per direction (test): accuracy per condition with intervals, margin = link - best control with its paired
bootstrap interval (the best control re-selected in every resample), link score, retention, restricted-choice
accuracy per condition, audit decomposition OPE / OME / CAG with intervals, the rate of the wrong message's
answer in wrong_message and in link, mean injected and native state norms per condition, the verdict
(metrics.link_verdict) and the sha256 of the items file. Only a selected pair with both layers >= eligible_min that
is the validation selection (selection "grid", or a --pair equal to it), with every row from one generic-map fit, is
gated; otherwise its verdict is None and "ungated" says why ("verdict_if_gated" is informational). Overall GO iff a
gated direction has margin >= gates.go_margin with lo > 0; else RESCUE if every direction has a verdict; else INCOMPLETE
(None if no direction has a verdict).

Outputs in <results>/link[/<variant>] (<results>/smoke/link[/<variant>] with --smoke): raw/grid_<A>_<B>.jsonl,
raw/test_<A>_<B>.jsonl, settings.json (a rerun with other settings is refused), maps.json (cache_id and n_fit of the
generic maps; the grid and test stages refuse to add rows after a refit), summary.json.
Raw rows: script, direction, sender, receiver, la, lb, condition, variant, split, item_id, filler, filler_id,
madeup_seed, paraphrase (false: the cloze query is used), maps_cache_id, maps_n_fit (test rows also role and selection),
plus the conditions meta and run_rows fields.

Options: --pair la,lb test at this pair instead of the grid selection; --variant NAME output subdirectory and row
variant (default "main"); --directions a subset of cfg.directions.
--smoke: smoke.n_items items (closed under wrong-message partners) and grid.layers = smoke.layers.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:      # the keylink package is in the repository root
    sys.path.insert(0, _ROOT)

from keylink.conditions import CONDITIONS, Ctx, collect_states
from keylink.config import Cfg, load_config
from keylink.hf import LM, load_lm
from keylink.io import load_json, log, provenance, read_jsonl, save_json
from keylink.maps import LinkMap
from keylink.metrics import link_verdict
from keylink.prompts import filler_id
from keylink.runner import (Data, Direction, MapStore, apply_smoke, cap_settings, check_settings, condition_summary,
                            config_directions, control_seed, dname, done_items, dslug, grid_layers, index_rows,
                            json_safe, load_data, pair_counts, parse_directions, partner_field_of, run_condition,
                            select_pair, states_to, unit_rows)

SCRIPT = "run_link"
OUT_DIR = "link"             # <results>/link
STAGES = ("grid", "test", "summary")
MAIN = "main"
ROLES = ("selected", "unrestricted")
GRID_COND = "link"
MAPS_FILE = "maps.json"      # cache_id and n_fit of the generic maps the run directory's rows were made with
Pair = tuple[int, int]


def parse_pair(text: str) -> Pair:
    """'la,lb' -> (la, lb)."""
    bits = text.split(",")
    if len(bits) != 2 or not all(b.strip().isdigit() for b in bits):
        raise argparse.ArgumentTypeError(f"--pair {text!r} is not of the form la,lb (non-negative integers)")
    return int(bits[0]), int(bits[1])


@dataclass
class Run:
    """Settings of one invocation, plus models and data loaded at most once."""

    cfg: Cfg
    smoke: bool
    device: str
    out: Path
    variant: str
    dirs: list[Direction]            # directions to run (--directions)
    all_dirs: list[Direction]        # cfg.directions, all summarised
    layers: list[int]
    pair: Pair | None
    _lms: dict[str, LM] = field(default_factory=dict)
    _data: dict[tuple[str, str], Data] = field(default_factory=dict)

    @property
    def pairs(self) -> list[Pair]:
        return [(la, lb) for la in self.layers for lb in self.layers]

    @property
    def eligible_min(self) -> int:
        return int(self.cfg.grid.eligible_min)

    def lm(self, key: str) -> LM:
        """Model `key`, loaded on first use (each model once per run)."""
        if key not in self._lms:
            t0 = time.time()
            lm = load_lm(key, self.cfg, self.device)
            log(f"loaded {key} ({self.cfg.models[key].id}): {lm.n_blocks} blocks, d_model {lm.d_model}, {lm.dtype}, "
                f"{time.time() - t0:.0f}s")
            self._lms[key] = lm
        return self._lms[key]

    def data(self, split: str, d: Direction) -> Data:
        """The items of `split` for direction d (smoke subsets are closed under d's sender partner field)."""
        fld = partner_field_of(self.cfg, d[0])
        if (split, fld) not in self._data:
            self._data[(split, fld)] = load_data(self.cfg, split,
                                                 smoke_n=int(self.cfg.smoke.n_items) if self.smoke else None,
                                                 partner_field=fld)
        return self._data[(split, fld)]

    def grid_path(self, d: Direction) -> Path:
        return self.out / "raw" / f"grid_{dslug(d)}.jsonl"

    def test_path(self, d: Direction) -> Path:
        return self.out / "raw" / f"test_{dslug(d)}.jsonl"

    def extra(self, d: Direction, la: int, lb: int, split: str, fid: int) -> dict:
        """Fields every raw row of d at (la, lb) carries besides the conditions meta."""
        return {"script": SCRIPT, "direction": dname(d), "sender": d[0], "receiver": d[1], "la": la, "lb": lb,
                "variant": self.variant, "split": split, "filler": str(self.cfg.filler), "filler_id": fid,
                "madeup_seed": self.data(split, d).info["seed"], "paraphrase": self.data(split, d).info["paraphrase"]}

    def free(self) -> None:
        self._lms.clear()
        gc.collect()
        if torch.device(self.device).type == "cuda":
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- grid


def grid_unit(run: Run, d: Direction, p: Pair) -> tuple:
    """ROW_UNIT of the grid rows of d at pair p."""
    return (dname(d), p[0], p[1], GRID_COND, run.variant)


def map_fields(m: LinkMap) -> dict:
    """Row fields naming the generic-map fit a row was made with (fit_map.py records cache_id and n_fit)."""
    return {"maps_cache_id": m.meta.get("cache_id"), "maps_n_fit": m.meta.get("n_fit")}


def check_maps(run: Run, d: Direction, la: int, lb: int) -> dict:
    """map_fields of the generic map serving d at (la, lb), read before any model is loaded. Refuses (MAPS_FILE in the
    run directory, as check_settings) if the run directory already holds rows made with maps of another fit, so a refit
    never resumes into, or mixes with, rows of the old maps."""
    ident = map_fields(MapStore(run.cfg, "cpu", smoke=run.smoke).link(d, la, lb))
    try:
        check_settings(run.out / MAPS_FILE, ident)
    except RuntimeError as e:
        raise RuntimeError(f"run_link: the generic maps were refitted since the rows in {run.out} were made: {e}") from None
    return ident


def same_maps(m: LinkMap, ident: dict, d: Direction, la: int, lb: int) -> None:
    """Refuse a map of another fit than ident (a maps directory holding maps of two fits)."""
    if map_fields(m) != ident:
        raise RuntimeError(f"run_link: the generic map of {dname(d)} at L{la}->L{lb} is from another fit "
                           f"({map_fields(m)}) than the run's other maps ({ident}); refit all maps (scripts/fit_map.py)")


def stage_grid(run: Run) -> None:
    """The link condition at every grid pair on validation, per direction (see the module docstring)."""
    cfg = run.cfg
    bs, n_new, seed = int(cfg.decode.batch_size), int(cfg.decode.n_new), control_seed(cfg)
    for d in run.dirs:
        data, path = run.data("val", d), run.grid_path(d)
        done, want = done_items(path), set(data.ids)
        todo = [p for p in run.pairs if not want <= done.get(grid_unit(run, d, p), set())]
        log(f"grid {dname(d)}: {len(run.pairs) - len(todo)} of {len(run.pairs)} pairs done, {len(todo)} to run, "
            f"{len(data.items)} items")
        if not todo:
            continue
        ident = check_maps(run, d, *todo[0])            # before any model is loaded
        sender, receiver = run.lm(d[0]), run.lm(d[1])
        t0 = time.time()
        S = states_to(collect_states(sender, data.items, run.layers, bs), receiver.device)
        log(f"grid {dname(d)}: {sender.key} states at layers {run.layers} for {len(S)} items in {time.time() - t0:.0f}s")
        store = MapStore(cfg, receiver.device, smoke=run.smoke)
        fid = filler_id(receiver.tok, receiver.prefix_id, str(cfg.filler))
        t0 = time.time()
        for k, (la, lb) in enumerate(todo, 1):
            link = store.link(d, la, lb)
            same_maps(link, ident, d, la, lb)
            ctx = Ctx(sender=sender, receiver=receiver, la=la, lb=lb, maps={"link": link}, filler=fid,
                      seed=seed, pools=data.pools)
            n = run_condition(receiver, GRID_COND, data.items, ctx, {"sender": S}, path,
                              run.extra(d, la, lb, "val", fid) | ident, done.get(grid_unit(run, d, (la, lb)), set()),
                              bs, n_new)
            el = time.time() - t0
            log(f"grid {dname(d)} [{k}/{len(todo)}] L{la}->L{lb}: {n} new rows; {el:.0f}s elapsed, "
                f"~{el / k * (len(todo) - k):.0f}s left")
        del S


def grid_selection(run: Run, d: Direction) -> dict | None:
    """Counts, selected and unrestricted best pair from the raw grid rows of d; None if the grid is incomplete."""
    data = run.data("val", d)
    index = index_rows(read_jsonl(run.grid_path(d)), str(run.grid_path(d)))
    counts = pair_counts(index, dname(d), GRID_COND, run.variant, data.ids, run.pairs)
    if counts is None:
        return None
    sel, unr = select_pair(counts, run.eligible_min), select_pair(counts)
    beats = min(unr) < run.eligible_min and counts[unr] > counts[sel]
    return {"index": index, "counts": counts, "n_items": len(data.ids), "selected": sel, "unrestricted": unr,
            "unrestricted_beats_selected": beats}


# ----------------------------------------------------------------------------- test


def test_plan(run: Run, d: Direction) -> list[tuple[str, int, int, str]]:
    """[(role, la, lb, selection)] for d: the --pair, or the grid selection (plus the unrestricted pair if it beats it)."""
    if run.pair is not None:
        return [("selected", run.pair[0], run.pair[1], "--pair")]
    g = grid_selection(run, d)
    if g is None:
        raise SystemExit(f"run_link --stage test: the validation grid of {dname(d)} in {run.grid_path(d)} is incomplete, so "
                         "there is no selected pair. Run --stage grid first, or pass --pair la,lb.")
    plan = [("selected", *g["selected"], "grid")]
    if g["unrestricted_beats_selected"]:
        plan.append(("unrestricted", *g["unrestricted"], "grid"))
    return plan


def check_test_rows(run: Run, d: Direction, plan: list[tuple[str, int, int, str]]) -> None:
    """Refuse to mix: existing test rows of a role must be at the pair (and selection) the plan gives that role, and a
    planned pair must not hold rows of another role (resume would count them for this role)."""
    have = {(r["role"], r["la"], r["lb"], r["selection"]) for r in read_jsonl(run.test_path(d))}
    planned = {role: (la, lb, sel) for role, la, lb, sel in plan}
    for role, la, lb, sel in have:
        clash = [(r, p) for r, p in planned.items() if (r == role and p != (la, lb, sel)) or (r != role and p[:2] == (la, lb))]
        if clash:
            raise SystemExit(f"{run.test_path(d)} has {role} rows at L{la}->L{lb} ({sel}); this run plans {clash}. "
                             "Use --variant NAME to keep the runs apart.")


def stage_test(run: Run) -> None:
    """All ten conditions at the planned pairs on the test split, per direction (see the module docstring)."""
    cfg = run.cfg
    bs, n_new, seed = int(cfg.decode.batch_size), int(cfg.decode.n_new), control_seed(cfg)
    plans = {d: test_plan(run, d) for d in run.dirs}       # refuses before any model is loaded
    for d in run.dirs:
        check_test_rows(run, d, plans[d])
    for d in run.dirs:
        data, path = run.data("test", d), run.test_path(d)
        done, want = done_items(path), set(data.ids)
        todo = [(role, la, lb, sel, c) for role, la, lb, sel in plans[d] for c in CONDITIONS
                if not want <= done.get((dname(d), la, lb, c, run.variant), set())]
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
        store = MapStore(cfg, receiver.device, smoke=run.smoke)
        fid = filler_id(receiver.tok, receiver.prefix_id, str(cfg.filler))
        ctxs: dict[Pair, Ctx] = {}
        for k, (role, la, lb, sel, cond) in enumerate(todo, 1):
            if (la, lb) not in ctxs:
                maps = store.controls(d, la, lb)
                same_maps(maps["link"], ident, d, la, lb)
                ctxs[(la, lb)] = Ctx(sender=sender, receiver=receiver, la=la, lb=lb, maps=maps,
                                     filler=fid, seed=seed, pools=data.pools)
            t1 = time.time()
            extra = run.extra(d, la, lb, "test", fid) | {"role": role, "selection": sel} | ident
            n = run_condition(receiver, cond, data.items, ctxs[(la, lb)], states, path, extra,
                              done.get((dname(d), la, lb, cond, run.variant), set()), bs, n_new)
            log(f"test {dname(d)} [{k}/{len(todo)}] {role} L{la}->L{lb} {cond}: {n} new rows, {time.time() - t1:.1f}s")
        del states


# ----------------------------------------------------------------------------- summary


def _matrix(run: Run, index: dict, d: Direction, ids: list[str], fld: str) -> list[list[float | None]]:
    """[i][j] = mean of fld at (layers[i], layers[j]) over ids; None where the pair is incomplete."""
    out = []
    for la in run.layers:
        row = []
        for lb in run.layers:
            rows = unit_rows(index, (dname(d), la, lb, GRID_COND, run.variant), ids)
            row.append(None if rows is None else sum(bool(r[fld]) for r in rows) / len(rows))
        out.append(row)
    return out


def _fits(rows) -> list[dict]:
    """The distinct generic-map fits ({"cache_id", "n_fit"}) that made the rows (None: rows written before rows named
    their maps)."""
    got = {(r.get("maps_cache_id"), r.get("maps_n_fit")) for r in rows}
    return [{"cache_id": c, "n_fit": n} for c, n in sorted(got, key=str)]


def grid_summary(run: Run, d: Direction) -> dict:
    """Validation heatmaps, selected and unrestricted best pair for d."""
    data = run.data("val", d)
    g = grid_selection(run, d)
    index = g["index"] if g else index_rows(read_jsonl(run.grid_path(d)), str(run.grid_path(d)))
    out = {"items": data.info, "layers": run.layers, "eligible_min": run.eligible_min, "complete": g is not None,
           "index": "acc[i][j]: link accuracy from sender layer layers[i] to receiver layer layers[j]",
           "acc": _matrix(run, index, d, data.ids, "correct"), "pool_acc": _matrix(run, index, d, data.ids, "pool_correct"),
           "maps_fits": _fits(r for k, v in index.items() if k[0] == dname(d) and k[4] == run.variant for r in v.values()),
           "selected": None, "unrestricted": None, "unrestricted_beats_selected": None}
    if g is not None:
        n = g["n_items"]
        for role in ROLES:
            la, lb = g[role]
            out[role] = {"la": la, "lb": lb, "n_correct": g["counts"][(la, lb)], "acc": g["counts"][(la, lb)] / n}
        out["unrestricted_beats_selected"] = g["unrestricted_beats_selected"]
        out["note"] = ("the unrestricted best pair has a layer below eligible_min and beats the eligible pair; it is "
                       "tested too (role unrestricted) but never gated" if g["unrestricted_beats_selected"] else None)
    return out


def validation_selection(run: Run, d: Direction, grid: dict) -> Pair | None:
    """The validation-selected pair of d: from this run's complete grid, else (a --variant run without a grid of its
    own, e.g. a --pair run) from the main run's summary.json; None if neither has one."""
    if grid["complete"] and grid["selected"] is not None:
        return grid["selected"]["la"], grid["selected"]["lb"]
    main_summary = run.out.parent / "summary.json"
    if run.variant != MAIN and main_summary.exists():
        g = (load_json(main_summary).get("grid") or {}).get(dname(d)) or {}
        if g.get("complete") and g.get("selected"):
            return g["selected"]["la"], g["selected"]["lb"]
    return None


def test_summary(run: Run, d: Direction, grid: dict) -> dict:
    """Per role: the pair, completeness, condition_summary and (selected only) the verdict.

    The selected pair is gated only if both layers are >= eligible_min, it is the validation selection (selection
    "grid", or a --pair equal to the complete grid's selection) and every grid and test row of d was made with one
    generic-map fit; otherwise its verdict is None, "ungated" gives the reasons and "verdict_if_gated" what the margin
    alone would give (a GO needs an eligible pair selected on validation)."""
    data, path = run.data("test", d), run.test_path(d)
    rows = [r for r in read_jsonl(path) if r["variant"] == run.variant]
    index = index_rows(rows, str(path))
    out: dict = {"items": data.info, "maps_fits": _fits(rows)}
    fits = {(f["cache_id"], f["n_fit"]) for f in out["maps_fits"] + grid["maps_fits"]}
    for role in ROLES:
        found = sorted({(r["la"], r["lb"], r["selection"]) for r in rows if r["role"] == role})
        assert len(found) <= 1, f"{path}: {role} rows at several pairs {found}; keep runs apart with --variant"
        if not found:
            out[role] = None
            continue
        la, lb, sel = found[0]
        if sel == "grid" and grid["complete"]:
            g = grid[role]
            assert (la, lb) == (g["la"], g["lb"]), (
                f"{path}: {role} rows at L{la}->L{lb} but the grid gives L{g['la']}->L{g['lb']}")
        got = {c: unit_rows(index, (dname(d), la, lb, c, run.variant), data.ids) for c in CONDITIONS}
        missing = [c for c, v in got.items() if v is None]
        vsel = validation_selection(run, d, grid)
        from_val = sel == "grid" or (vsel is not None and (la, lb) == vsel)
        entry = {"la": la, "lb": lb, "selection": sel, "complete": not missing, "missing": missing,
                 "val_acc": None, "summary": None, "verdict": None,
                 "eligible": min(la, lb) >= run.eligible_min, "from_validation": from_val}
        if grid["complete"] and la in run.layers and lb in run.layers:
            entry["val_acc"] = grid["acc"][run.layers.index(la)][run.layers.index(lb)]
        if not missing:
            s = condition_summary([r for v in got.values() for r in v], run.cfg)
            entry["summary"] = s
            if role == "selected":
                verdict = link_verdict(s["margin"]["point"], s["margin"]["lo"], run.cfg)
                ungated = ([f"pair L{la}->L{lb} has a layer below eligible_min {run.eligible_min}"]
                           * (not entry["eligible"])
                           + ["the pair is not the validation selection (--pair)"] * (not from_val)
                           + [f"the rows come from {len(fits)} generic-map fits {sorted(fits, key=str)}"] * (len(fits) > 1))
                if ungated:
                    entry["ungated"], entry["verdict_if_gated"] = ungated, verdict
                else:
                    entry["verdict"] = verdict
        out[role] = entry
    return out


def write_summary(run: Run, stage: str) -> dict:
    """summary.json for every configured direction, from the raw rows of the current items."""
    grid, test = {}, {}
    for d in run.all_dirs:
        grid[dname(d)] = grid_summary(run, d)
        test[dname(d)] = test_summary(run, d, grid[dname(d)])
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
    summary = {
        "script": SCRIPT, "variant": run.variant, "smoke": run.smoke,
        "paraphrase": run.data("val", run.all_dirs[0]).info["paraphrase"],
        "madeup_seed": int(run.cfg.madeup.seed), "pair_arg": run.pair,
        "thresholds": {"go_margin": float(g.go_margin)},
        "verdict": {"overall": overall, "by_direction": verdicts, "undecided": undecided,
                    "rule": f"GO iff a direction's selected pair (both layers >= eligible_min, selected on validation) "
                            f"has margin >= {float(g.go_margin)} with lo > 0; RESCUE iff every direction has a "
                            "verdict and none is GO; INCOMPLETE while a direction has none (test missing, incomplete or "
                            "ungated); None if no direction has one"},
        "grid": grid, "test": test,
        "provenance": provenance(run.cfg, stage=stage, smoke=run.smoke),
    }
    save_json(run.out / "summary.json", json_safe(summary))
    for dn in grid:
        sel = test[dn]["selected"]
        margin = None if sel is None or sel["summary"] is None else sel["summary"]["margin"]
        log(f"summary {dn}: grid complete {grid[dn]['complete']}, selected {grid[dn]['selected']}, unrestricted "
            f"{grid[dn]['unrestricted']}; test {None if sel is None else (sel['la'], sel['lb'], sel['complete'])}, "
            f"margin {margin}, verdict {verdicts.get(dn)}")
        if sel is not None and sel.get("ungated"):
            log(f"WARNING: summary {dn}: the test at L{sel['la']}->L{sel['lb']} ({sel['selection']}) is NOT gated: "
                f"{'; '.join(sel['ungated'])} (verdict if gated: {sel['verdict_if_gated']})")
    log(f"summary: overall verdict {summary['verdict']['overall']} -> {run.out / 'summary.json'}")
    return summary


# ----------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/link.yaml")
    p.add_argument("--set", action="append", default=[], metavar="A.B=VALUE", help="config override")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smoke", action="store_true", help="smoke.n_items items and smoke.layers")
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--pair", type=parse_pair, help="la,lb: test at this pair instead of the grid selection")
    p.add_argument("--variant", help="output subdirectory and row variant (default: main, no subdirectory)")
    p.add_argument("--directions", help="subset of cfg.directions, e.g. q15:q7 (or 'q15->q7', quoted)")
    args = p.parse_args(argv)
    if args.pair is not None and args.stage != "test":
        p.error("--pair applies to --stage test only")
    if args.variant is not None and (not args.variant or "/" in args.variant or args.variant in (MAIN, ".", "..")):
        p.error(f"--variant must be a plain directory name other than {MAIN!r}, got {args.variant!r}")
    return args


def make_run(args: argparse.Namespace) -> Run:
    cfg = load_config(args.config, args.set)
    if args.smoke:
        apply_smoke(cfg)
    base = cfg.path("results") / ("smoke" if args.smoke else "") / OUT_DIR
    return Run(cfg=cfg, smoke=args.smoke, device=args.device, out=base / args.variant if args.variant else base,
               variant=args.variant or MAIN, dirs=parse_directions(args.directions, cfg),
               all_dirs=config_directions(cfg), layers=grid_layers(cfg), pair=args.pair)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    run = make_run(args)
    d0 = run.dirs[0]
    keys = list(dict.fromkeys(k for d in run.all_dirs for k in d))
    check_settings(run.out / "settings.json", {
        "models": {k: str(run.cfg.models[k].id) for k in keys}, "dtype": str(run.cfg.dtype),
        "filler": str(run.cfg.filler), "madeup_seed": run.data("val", d0).info["seed"],
        "items_sha256": run.data("val", d0).info["sha256"], "paraphrase": run.data("val", d0).info["paraphrase"],
        "n_new": int(run.cfg.decode.n_new), "control_seed": control_seed(run.cfg), "smoke": run.smoke,
        "variant": run.variant} | cap_settings(run.cfg))
    log(f"run_link: stage {args.stage}, directions {[dname(d) for d in run.dirs]}, layers {run.layers}, eligible_min "
        f"{run.eligible_min}, variant {run.variant}, out {run.out}" + (", SMOKE" if run.smoke else ""))
    if args.stage == "grid":
        stage_grid(run)
    elif args.stage == "test":
        stage_test(run)
    run.free()
    write_summary(run, args.stage)
    log(f"run_link: done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
