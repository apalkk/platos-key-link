"""Scoring, link score, retention, margin, restricted choice, paired bootstrap, audit decomposition and
the verdict rule. Accuracies and margins are fractions in [0, 1].

Threshold comparisons allow ``_EPS`` of float error, so that e.g. 0.60 - 0.45 counts as a 0.15 margin.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

_EPS = 1e-9
_RESAMPLE_CHUNK = 1000  # resamples per bincount/matmul block (bounds memory at ~12 MB per block)

MARGIN_CONTROLS = ["no_message", "empty_slots", "mean_only", "wrong_message", "shuffled_rotation",
                   "random_rotation", "random_states"]
AUDIT_CONDITIONS = ["link", "no_message", "wrong_message"]


# ----------------------------------------------------------------------------- scoring


def is_correct(gen_text: str, answer: str) -> bool:
    """Correct iff ``gen_text.lstrip().lower().startswith(answer.lower())``.

    The answer must be non-empty with no surrounding whitespace (else the rule is meaningless).
    """
    if not isinstance(gen_text, str) or not isinstance(answer, str):
        raise TypeError(f"is_correct takes strings, got {type(gen_text).__name__}, {type(answer).__name__}")
    if not answer or answer != answer.strip():
        raise ValueError(f"answer must be non-empty with no surrounding whitespace, got {answer!r}")
    return gen_text.lstrip().lower().startswith(answer.lower())


def _check_acc(name: str, v: float) -> float:
    v = float(v)
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be an accuracy in [0, 1], got {v}")
    return v


def link_score(link: float, floor: float, text: float) -> float:
    """``(link - floor) / (text - floor)``; nan if ``text <= floor``."""
    link, floor, text = (_check_acc(n, v) for n, v in (("link", link), ("floor", floor), ("text", text)))
    return (link - floor) / (text - floor) if text > floor else math.nan


def retention(link: float, floor: float, self_link: float) -> float:
    """Floor-corrected retention ``(link - floor) / (self_link - floor)``; nan if ``self_link <= floor``."""
    link, floor, self_link = (_check_acc(n, v) for n, v in
                              (("link", link), ("floor", floor), ("self_link", self_link)))
    return (link - floor) / (self_link - floor) if self_link > floor else math.nan


# ----------------------------------------------------------------------------- bootstrap


def _as_matrix(correct: Mapping[str, Any]) -> tuple[list[str], np.ndarray]:
    """Stack per-item scores into ``X[n_items, n_conditions]`` float64 after checking alignment."""
    if not correct:
        raise ValueError("no conditions given")
    names = list(correct)
    cols = [np.asarray(correct[c], dtype=np.float64) for c in names]
    for c, x in zip(names, cols):
        if x.ndim != 1:
            raise ValueError(f"condition {c!r}: expected a 1-D per-item array, got shape {x.shape}")
        if not np.all((x >= 0.0) & (x <= 1.0)):
            raise ValueError(f"condition {c!r}: per-item scores must lie in [0, 1] (and not be nan)")
    lengths = {c: len(x) for c, x in zip(names, cols)}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"conditions are not aligned: lengths {lengths}")
    if cols[0].size == 0:
        raise ValueError("no items")
    return names, np.stack(cols, axis=1)


def _resample_acc(X: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Per-resample accuracy ``[n_boot, n_conditions]`` from ``X[n, n_conditions]``.

    One index matrix ``[n_boot, n]`` is drawn (the same items for every condition); each block of
    resamples is turned into item counts with one bincount and multiplied into X.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    n = X.shape[0]
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    out = np.empty((n_boot, X.shape[1]))
    for s in range(0, n_boot, _RESAMPLE_CHUNK):
        block = idx[s:s + _RESAMPLE_CHUNK]
        m = block.shape[0]
        counts = np.bincount((block + (np.arange(m) * n)[:, None]).ravel(), minlength=m * n).reshape(m, n)
        out[s:s + m] = counts @ X
    return out / n


def _named_stat(name: str, names: list[str]) -> Callable[[np.ndarray], np.ndarray]:
    """Vectorised statistic over accuracy arrays ``A[..., n_conditions]``.

    "margin" (link minus the best present MARGIN_CONTROLS), "diff:a:b" (acc a - acc b), "acc:a".
    """
    col = {c: i for i, c in enumerate(names)}

    def need(c: str) -> int:
        if c not in col:
            raise KeyError(f"statistic {name!r} needs condition {c!r}; have {names}")
        return col[c]

    parts = name.split(":")
    if parts == ["margin"]:
        il = need("link")
        ic = [col[c] for c in MARGIN_CONTROLS if c in col]
        if not ic:
            raise ValueError(f"statistic 'margin' needs at least one of {MARGIN_CONTROLS}; have {names}")
        return lambda A: A[..., il] - A[..., ic].max(axis=-1)
    if len(parts) == 3 and parts[0] == "diff":
        ia, ib = need(parts[1]), need(parts[2])
        return lambda A: A[..., ia] - A[..., ib]
    if len(parts) == 2 and parts[0] == "acc":
        ia = need(parts[1])
        return lambda A: A[..., ia]
    raise ValueError(f"unknown statistic {name!r}; use 'margin', 'diff:a:b' or 'acc:a'")


def _interval(point: float, boot: np.ndarray, level: float, n_boot: int, n: int) -> dict:
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0, 1), got {level}")
    alpha = 1.0 - level
    lo, hi = np.quantile(boot, [alpha / 2, 1.0 - alpha / 2])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_boot": n_boot, "level": level, "n_items": n}


def paired_bootstrap(correct: Mapping[str, Any], stat: Callable[[dict[str, float]], float] | str,
                     n_boot: int = 10_000, level: float = 0.975, seed: int = 0) -> dict:
    """Paired percentile bootstrap over items.

    ``correct``: condition -> per-item scores ``[n]`` in [0, 1] (normally 0/1), all in the same item
    order. Every resample draws one set of item indices shared by all conditions. ``stat`` is a
    callable on ``{condition: accuracy}`` or a name ("margin", "diff:a:b", "acc:a", vectorised).
    Returns ``{"point", "lo", "hi", "n_boot", "level", "n_items"}``; [lo, hi] is the two-sided
    percentile interval with coverage ``level``.
    """
    names, X = _as_matrix(correct)
    n = X.shape[0]
    full = X.sum(axis=0) / n
    boot_acc = _resample_acc(X, n_boot, seed)
    if isinstance(stat, str):
        f = _named_stat(stat, names)
        point, boot = float(f(full)), f(boot_acc)
    else:
        point = float(stat(dict(zip(names, full.tolist()))))
        boot = np.array([stat(dict(zip(names, row))) for row in boot_acc.tolist()], dtype=np.float64)
    return _interval(point, boot, level, n_boot, n)


def mcnemar_exact(a: Any, b: Any) -> float:
    """Two-sided exact McNemar p-value for paired 0/1 arrays ``a[n]``, ``b[n]`` (binomial test on the
    discordant pairs); 1.0 when there are none."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"mcnemar_exact needs equal-length 1-D arrays, got {a.shape}, {b.shape}")
    for x in (a, b):
        if not np.all((x == 0) | (x == 1)):
            raise ValueError("mcnemar_exact needs 0/1 arrays")
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    m = n10 + n01
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(min(n10, n01) + 1))
    return min(1.0, 2 * tail / 2 ** m)


def audit_decomposition(correct: Mapping[str, Any], n_boot: int = 10_000, level: float = 0.975, seed: int = 0,
                        equiv_margin: float | None = None) -> dict:
    """Audit decomposition with paired bootstrap intervals from one shared set of resamples:
    ``OPE = link - no_message``, ``OME = wrong_message - no_message``, ``CAG = link - wrong_message``
    (so OPE = OME + CAG in every resample).

    ``correct`` holds 0/1 arrays ``[n]`` for at least the three AUDIT_CONDITIONS (others are ignored;
    the resample indices depend only on n, n_boot and seed, as in ``paired_bootstrap``). Each component
    is ``{"point", "lo", "hi", ..., "p_exact"}`` (exact McNemar); with ``equiv_margin`` m it also has
    ``"equivalent"``: the interval lies inside (-m, m).
    """
    missing = [c for c in AUDIT_CONDITIONS if c not in correct]
    if missing:
        raise KeyError(f"audit_decomposition needs {AUDIT_CONDITIONS}; missing {missing}")
    names, X = _as_matrix({c: correct[c] for c in AUDIT_CONDITIONS})
    if not np.all((X == 0) | (X == 1)):
        raise ValueError("audit_decomposition needs 0/1 per-item arrays")
    n = X.shape[0]
    full = X.sum(axis=0) / n
    boot = _resample_acc(X, n_boot, seed)
    pairs = {"OPE": ("link", "no_message"), "OME": ("wrong_message", "no_message"), "CAG": ("link", "wrong_message")}
    out: dict[str, dict] = {}
    for comp, (a, b) in pairs.items():
        ia, ib = names.index(a), names.index(b)
        res = _interval(full[ia] - full[ib], boot[:, ia] - boot[:, ib], level, n_boot, n)
        res["p_exact"] = mcnemar_exact(X[:, ia], X[:, ib])
        if equiv_margin is not None:
            res["equivalent"] = bool(-equiv_margin < res["lo"] and res["hi"] < equiv_margin)
        out[comp] = res
    assert abs(out["OPE"]["point"] - out["OME"]["point"] - out["CAG"]["point"]) < 1e-12, "OPE != OME + CAG"
    return out


# ----------------------------------------------------------------------------- aggregation over raw rows


def _score(row: dict, field: str) -> float:
    if field not in row:
        raise KeyError(f"row for item {row.get('item_id')!r} lacks field {field!r}")
    v = row[field]
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if not isinstance(v, (int, float, np.integer, np.floating)) or not (0 <= v <= 1):
        raise ValueError(f"field {field!r} must be a bool or a score in [0, 1], got {v!r}")
    return float(v)


def _key(row: dict, key_fields: str | Sequence[str]) -> Any:
    fields = [key_fields] if isinstance(key_fields, str) else list(key_fields)
    missing = [f for f in fields if f not in row]
    if missing:
        raise KeyError(f"row for item {row.get('item_id')!r} lacks key fields {missing}")
    vals = tuple(tuple(row[f]) if isinstance(row[f], list) else row[f] for f in fields)
    return vals[0] if isinstance(key_fields, str) else vals


def acc_by(rows: Sequence[dict], key_fields: str | Sequence[str], field: str = "correct") -> dict:
    """Mean of ``row[field]`` per group. A single field name gives scalar keys; a sequence of names
    gives tuple keys (list values become tuples). Groups appear in first-seen order."""
    sums: dict[Any, list[float]] = {}
    for r in rows:
        sums.setdefault(_key(r, key_fields), []).append(_score(r, field))
    return {k: sum(v) / len(v) for k, v in sums.items()}


def _item_order(ids: set) -> list:
    return sorted(ids, key=lambda x: (type(x).__name__, x))


def aligned_correct(rows: Sequence[dict], conditions: Sequence[str], field: str = "correct") -> dict[str, np.ndarray]:
    """Per-condition float64 0/1 arrays ``[n_items]`` aligned by ``item_id`` (sorted item order).

    Rows of other conditions are ignored. Raises if a condition has no rows, an item appears twice in
    a condition, or the conditions do not cover the same item set.
    """
    by_cond: dict[str, dict] = {c: {} for c in conditions}
    for r in rows:
        c = r.get("condition")
        if c not in by_cond:
            continue
        iid = r["item_id"]
        if iid in by_cond[c]:
            raise ValueError(f"condition {c!r}: item {iid!r} appears more than once")
        by_cond[c][iid] = _score(r, field)
    ref = conditions[0]
    for c in conditions:
        if not by_cond[c]:
            raise ValueError(f"condition {c!r} has no rows")
        if set(by_cond[c]) != set(by_cond[ref]):
            only_c = set(by_cond[c]) - set(by_cond[ref])
            only_ref = set(by_cond[ref]) - set(by_cond[c])
            raise ValueError(f"conditions {ref!r} and {c!r} cover different items: "
                             f"{len(only_c)} only in {c!r} (e.g. {sorted(map(str, only_c))[:3]}), "
                             f"{len(only_ref)} only in {ref!r} (e.g. {sorted(map(str, only_ref))[:3]})")
    order = _item_order(set(by_cond[ref]))
    return {c: np.array([by_cond[c][i] for i in order], dtype=np.float64) for c in conditions}


def restricted_choice_acc(rows: Sequence[dict]) -> dict[str, dict]:
    """Restricted-choice accuracy per condition: ``{condition: {"acc", "chance", "n"}}``.

    ``acc`` is the mean of ``pool_correct`` (the answer's first token ranks first among its pool's
    first tokens); ``chance`` is the mean of 1 / pool size (``len(pool_logits)``).
    """
    seen: set = set()
    acc: dict[str, list[float]] = {}
    chance: dict[str, list[float]] = {}
    for r in rows:
        for f in ("condition", "item_id", "pool_correct", "pool_logits"):
            if f not in r:
                raise KeyError(f"restricted_choice_acc: row for item {r.get('item_id')!r} lacks {f!r}")
        k = (r["condition"], r["item_id"])
        if k in seen:
            raise ValueError(f"restricted_choice_acc: (condition, item) {k!r} appears more than once")
        seen.add(k)
        if len(r["pool_logits"]) < 2:
            raise ValueError(f"item {r['item_id']!r}: pool has fewer than 2 answers")
        acc.setdefault(r["condition"], []).append(_score(r, "pool_correct"))
        chance.setdefault(r["condition"], []).append(1.0 / len(r["pool_logits"]))
    return {c: {"acc": sum(v) / len(v), "chance": sum(chance[c]) / len(v), "n": len(v)} for c, v in acc.items()}


# ----------------------------------------------------------------------------- verdict


def link_verdict(margin: float, lo: float, cfg: Any) -> str:
    """The verdict on a link's margin over the best control: "GO" iff ``margin >= gates.go_margin`` and
    ``lo > 0`` (lo: the low end of the margin's interval), otherwise "RESCUE" (not a GO)."""
    if not (math.isfinite(margin) and math.isfinite(lo)):
        raise ValueError(f"link_verdict needs finite margin and lo, got {margin}, {lo}")
    if margin >= cfg.gates.go_margin - _EPS and lo > _EPS:
        return "GO"
    return "RESCUE"
