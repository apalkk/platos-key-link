"""Closed-form maps between two models' hidden states: the Plato's Key rotation and scale, and its two controls.

A LinkMap sends a sender state z_A [d_A] to receiver space: z_B_hat = mu_B + s * R (z_A - mu_A), with R [d_B, d_A].
Fit inputs ZA [N, d_A] and ZB [N, d_B] hold paired states: row j of both is the same token position in the two models.
Fits run in float64 on `device` (default: cuda if available, else cpu) and stream the inputs in row chunks, so the inputs
may be CPU or GPU tensors or numpy arrays (float16/32/64, including np.memmap views) and nothing N x N is ever built.
Fitted maps hold float32 CPU tensors.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Union

import numpy as np
import torch
from torch import Tensor

Array = Union[Tensor, np.ndarray]
Device = Union[str, torch.device, None]

ROTATION_KINDS = ("procrustes", "shuffled", "random")
KINDS = ROTATION_KINDS
_FIT_FIELDS = ("la", "lb", "sender", "receiver", "n_fit", "fit_source")
_SAVED_KEYS = {"R", "s", "mu_A", "mu_B", "meta"}
# float64 elements per row chunk, summed over both inputs (2**25 = 256 MB); tests shrink it to force chunking.
_CHUNK_ELEMS = 2**25


@dataclass(eq=False)
class LinkMap:
    """z_B_hat = mu_B + s * R (z_A - mu_A).

    R [d_B, d_A], mu_A [d_A], mu_B [d_B]: float32 tensors on one device (CPU for fitted maps). s: python float > 0.
    meta keys: kind (one of KINDS), la, lb, sender, receiver, n_fit, fit_source, seed, diagnostics. The fit functions set
    kind, n_fit, seed and diagnostics and leave la, lb, sender, receiver and fit_source as None for the caller to fill.
    Maps made by reverse() carry reversed=True.
    """

    R: Tensor
    s: float
    mu_A: Tensor
    mu_B: Tensor
    meta: dict

    def __post_init__(self) -> None:
        if self.R.ndim != 2:
            raise ValueError(f"R must be 2-D [d_B, d_A], got shape {tuple(self.R.shape)}")
        d_B, d_A = self.R.shape
        if tuple(self.mu_A.shape) != (d_A,) or tuple(self.mu_B.shape) != (d_B,):
            raise ValueError(
                f"mu_A {tuple(self.mu_A.shape)} and mu_B {tuple(self.mu_B.shape)} must be ({d_A},) and ({d_B},) for R {tuple(self.R.shape)}"
            )
        for name, t in (("R", self.R), ("mu_A", self.mu_A), ("mu_B", self.mu_B)):
            if t.dtype != torch.float32:
                raise TypeError(f"LinkMap.{name} must be float32, got {t.dtype}")
            if t.device != self.R.device:
                raise ValueError(f"LinkMap.{name} is on {t.device} but R is on {self.R.device}")
        self.s = float(self.s)
        if not (math.isfinite(self.s) and self.s > 0):
            raise ValueError(f"LinkMap.s must be finite and > 0, got {self.s}")
        if self.meta.get("kind") not in KINDS:
            raise ValueError(f"meta['kind'] must be one of {KINDS}, got {self.meta.get('kind')!r}")

    @property
    def d_A(self) -> int:
        return int(self.R.shape[1])

    @property
    def d_B(self) -> int:
        return int(self.R.shape[0])

    def apply(self, zA: Tensor) -> Tensor:
        """zA [..., d_A] (any dtype, any device) -> mu_B + s (zA - mu_A) R^T [..., d_B], float32 on zA's device."""
        if not isinstance(zA, Tensor):
            raise TypeError(f"LinkMap.apply expects a torch.Tensor, got {type(zA).__name__}")
        if zA.ndim == 0 or zA.shape[-1] != self.d_A:
            raise ValueError(f"LinkMap.apply expects [..., {self.d_A}], got shape {tuple(zA.shape)}")
        dev = zA.device
        R, mu_A, mu_B = self.R.to(dev), self.mu_A.to(dev), self.mu_B.to(dev)
        return mu_B + self.s * ((zA.to(torch.float32) - mu_A) @ R.T)

    def reverse(self) -> LinkMap:
        """The B->A map from the same fit: R^T [d_A, d_B], 1/s, means swapped; la/lb and sender/receiver swapped.

        Exact for Procrustes: the SVD of M^T gives R^T, and ||ZcA||/||ZcB|| = 1/s. Rotation kinds only.
        meta["diagnostics"] is set to None because it describes the forward fit; use eval_map for the reverse direction.
        """
        kind = self.meta["kind"]
        if kind not in ROTATION_KINDS:
            raise ValueError(f"reverse() is defined only for rotation kinds {ROTATION_KINDS}, not {kind!r}")
        meta = dict(self.meta)
        meta.update(
            la=self.meta.get("lb"),
            lb=self.meta.get("la"),
            sender=self.meta.get("receiver"),
            receiver=self.meta.get("sender"),
            reversed=not self.meta.get("reversed", False),
            diagnostics=None,
        )
        return LinkMap(R=self.R.T.contiguous(), s=1.0 / self.s, mu_A=self.mu_B.clone(), mu_B=self.mu_A.clone(), meta=meta)


@dataclass
class _Stats:
    """Float64 fit statistics on the fit device. Zc = Z - mu; `pair` (if any) re-pairs ZB row j with ZA row pair[j]."""

    n: int
    mu_A: Tensor  # [d_A]
    mu_B: Tensor  # [d_B]
    M: Tensor  # [d_B, d_A] = ZcB^T ZcA[pair]
    sq_A: float  # ||ZcA||_F^2 (unpaired; a permutation does not change it)
    sq_B: float  # ||ZcB||_F^2


def _device(device: Device) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _shape(Z: Array, name: str) -> tuple[int, int]:
    """(N, d) of a 2-D floating tensor or numpy array; raises otherwise."""
    if isinstance(Z, Tensor):
        floating = Z.is_floating_point()
    elif isinstance(Z, np.ndarray):
        floating = bool(np.issubdtype(Z.dtype, np.floating))
    else:
        raise TypeError(f"{name} must be a torch.Tensor or numpy array, got {type(Z).__name__}")
    if Z.ndim != 2:
        raise ValueError(f"{name} must be 2-D [N, d], got shape {tuple(Z.shape)}")
    if not floating:
        raise TypeError(f"{name} must be floating point, got {Z.dtype}")
    return int(Z.shape[0]), int(Z.shape[1])


def _pair_shapes(ZA: Array, ZB: Array) -> tuple[int, int, int]:
    """(N, d_A, d_B) for paired inputs ZA [N, d_A], ZB [N, d_B]; raises unless both have the same N >= 2."""
    (n, d_A), (n_B, d_B) = _shape(ZA, "ZA"), _shape(ZB, "ZB")
    if n != n_B:
        raise ValueError(f"ZA and ZB must have the same number of rows (paired positions): {n} != {n_B}")
    if n < 2:
        raise ValueError(f"need at least 2 paired rows, got {n}")
    return n, d_A, d_B


def _chunks(n: int, width: int) -> Iterator[slice]:
    """Row slices covering 0..n-1, each with at most _CHUNK_ELEMS // width rows (at least one)."""
    step = max(1, _CHUNK_ELEMS // width)
    for start in range(0, n, step):
        yield slice(start, min(start + step, n))


def _rows(Z: Array, idx: slice | Tensor, device: torch.device, dtype: torch.dtype = torch.float64) -> Tensor:
    """Rows idx (a slice, or a 1-D LongTensor of row ids) of Z [N, d] as a [n, d] tensor of `dtype` on `device`.

    The rows move in their stored dtype and are cast on `device`, so a float16 cache crosses to the GPU as float16.
    """
    if isinstance(Z, Tensor):
        part = Z[idx.to(Z.device) if isinstance(idx, Tensor) else idx]
    else:
        part = torch.from_numpy(np.array(Z[idx.numpy() if isinstance(idx, Tensor) else idx]))
    return part.to(device=device).to(dtype=dtype)


def _fit_stats(ZA: Array, ZB: Array, device: torch.device, pair: Tensor | None = None) -> _Stats:
    """Means (pass 1), then M = ZcB^T ZcA[pair] and the centred squared norms (pass 2), in float64."""
    n, d_A, d_B = _pair_shapes(ZA, ZB)
    f64 = dict(dtype=torch.float64, device=device)
    sum_A, sum_B = torch.zeros(d_A, **f64), torch.zeros(d_B, **f64)
    for sl in _chunks(n, d_A + d_B):
        sum_A += _rows(ZA, sl, device).sum(0)
        sum_B += _rows(ZB, sl, device).sum(0)
    mu_A, mu_B = sum_A / n, sum_B / n
    M = torch.zeros(d_B, d_A, **f64)
    sq_A, sq_B = torch.zeros((), **f64), torch.zeros((), **f64)
    for sl in _chunks(n, d_A + d_B):
        a = _rows(ZA, sl, device) - mu_A
        b = _rows(ZB, sl, device) - mu_B
        sq_A += a.square().sum()
        sq_B += b.square().sum()
        if pair is not None:
            a = _rows(ZA, pair[sl], device) - mu_A
        M += b.T @ a
    if not (torch.isfinite(M).all() and torch.isfinite(sq_A) and torch.isfinite(sq_B)):
        raise ValueError("non-finite values in ZA or ZB (float16 overflow in a cache?)")
    if sq_A.item() == 0.0 or sq_B.item() == 0.0:
        raise ValueError(f"ZA or ZB has zero spread around its mean (||ZcA||^2 = {sq_A.item()}, ||ZcB||^2 = {sq_B.item()})")
    return _Stats(n=n, mu_A=mu_A, mu_B=mu_B, M=M, sq_A=sq_A.item(), sq_B=sq_B.item())


def _rel_residual(
    ZA: Array, ZB: Array, st: _Stats, s: float, R: Tensor, device: torch.device, pair: Tensor | None = None
) -> float:
    """||ZcB - s ZcA[pair] R^T||_F / ||ZcB||_F over the fit rows (one more chunked pass); R [d_B, d_A] float64."""
    d_B, d_A = R.shape
    num = torch.zeros((), dtype=torch.float64, device=device)
    for sl in _chunks(st.n, d_A + d_B):
        a = _rows(ZA, pair[sl] if pair is not None else sl, device) - st.mu_A
        b = _rows(ZB, sl, device) - st.mu_B
        num += torch.addmm(b, a, R.T, alpha=-s).square_().sum()  # b - s a R^T
    return math.sqrt(num.item() / st.sq_B)


def _diagnostics(st: _Stats, S: Tensor, rel_residual: float) -> dict:
    """Fit diagnostics from the singular values S of M: n, rel_residual, alignment = sum(S) / (||ZcA|| ||ZcB||), rank of M."""
    tol = S.max() * max(st.M.shape) * torch.finfo(torch.float64).eps
    return {
        "n": st.n,
        "rel_residual": rel_residual,
        "alignment": S.sum().item() / math.sqrt(st.sq_A * st.sq_B),
        "rank": int((S > tol).sum().item()),
    }


def _meta(kind: str, **fields) -> dict:
    """The meta dict with every standard key present; `fields` override the None defaults."""
    meta = {k: None for k in ("kind", "seed", "diagnostics") + _FIT_FIELDS}
    meta.update(kind=kind, **fields)
    return meta


def _cpu32(t: Tensor) -> Tensor:
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous()


def _fit_rotation(ZA: Array, ZB: Array, device: Device, kind: str, seed: int | None, pair: Tensor | None) -> LinkMap:
    """Procrustes on the (re-)paired rows: R = U Vh from the thin SVD of M; s = ||ZcB||_F / ||ZcA||_F."""
    dev = _device(device)
    st = _fit_stats(ZA, ZB, dev, pair=pair)
    U, S, Vh = torch.linalg.svd(st.M, full_matrices=False)
    R = U @ Vh
    s = math.sqrt(st.sq_B / st.sq_A)
    diag = _diagnostics(st, S, _rel_residual(ZA, ZB, st, s, R, dev, pair))
    k = min(R.shape)
    if diag["rank"] < k:
        warnings.warn(
            f"{kind} fit: M = ZcB^T ZcA has rank {diag['rank']} < min(d_A, d_B) = {k} (N = {st.n}); "
            "R is not unique on the null space of M",
            stacklevel=3,
        )
    return LinkMap(
        R=_cpu32(R), s=s, mu_A=_cpu32(st.mu_A), mu_B=_cpu32(st.mu_B), meta=_meta(kind, n_fit=st.n, seed=seed, diagnostics=diag)
    )


def _derangement(n: int, seed: int) -> Tensor:
    """LongTensor [n] with idx[j] != j for every j: one seeded random n-cycle. Row j of ZB is paired with row idx[j] of ZA."""
    if n < 2:
        raise ValueError(f"a derangement needs n >= 2, got {n}")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    idx = torch.empty(n, dtype=torch.long)
    idx[order] = order.roll(-1)
    return idx


def fit_procrustes(ZA: Array, ZB: Array, device: Device = None) -> LinkMap:
    """Plato's Key map from paired rows ZA [N, d_A], ZB [N, d_B], in float64 on `device`.

    mu = column means; Zc = centred; M = ZcB^T ZcA [d_B, d_A]; U, S, Vh = svd(M, full_matrices=False); R = U Vh
    (orthonormal columns if d_B >= d_A, else orthonormal rows); s = ||ZcB||_F / ||ZcA||_F.
    meta["diagnostics"]: n, rel_residual = ||ZcB - s ZcA R^T||_F / ||ZcB||_F, alignment = sum(S) / (||ZcA||_F ||ZcB||_F)
    and rank (numerical rank of M; a warning is raised if it is below min(d_A, d_B)).
    """
    return _fit_rotation(ZA, ZB, device, "procrustes", None, None)


def fit_shuffled(ZA: Array, ZB: Array, seed: int, device: Device = None) -> LinkMap:
    """Procrustes control fit on mis-paired rows: ZB row j is paired with ZA row idx[j], idx a seeded derangement.

    mu_A, mu_B and s are those of the unshuffled data, computed by the same code as fit_procrustes (bit-identical).
    meta["diagnostics"] describes the fit on the deranged pairing; use eval_map for the true pairing.
    """
    n, _, _ = _pair_shapes(ZA, ZB)
    return _fit_rotation(ZA, ZB, device, "shuffled", seed, _derangement(n, seed))


def random_map(like: LinkMap, seed: int) -> LinkMap:
    """Haar-random semi-orthogonal R with like.R's shape [d_B, d_A]; like's means, scale, layers and models.

    G ~ N(0, 1) [max(d), min(d)]; G = Q T (reduced QR); Q <- Q diag(sign(diag(T))) makes Q Haar. Both run in float64 on
    the CPU, so a seed gives the same R on every host. R = Q (orthonormal columns) if d_B >= d_A, else Q^T (orthonormal
    rows). The map lives on like's device.
    """
    kind = like.meta["kind"]
    if kind not in ROTATION_KINDS:
        raise ValueError(f"random_map needs a rotation-kind `like` (its s is a rotation scale), got {kind!r}")
    d_B, d_A = like.R.shape
    G = torch.randn(max(d_B, d_A), min(d_B, d_A), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    Q, T = torch.linalg.qr(G, mode="reduced")
    Q = Q * torch.sign(torch.diagonal(T))
    R = Q if d_B >= d_A else Q.T
    meta = _meta("random", seed=seed, **{k: like.meta.get(k) for k in _FIT_FIELDS})
    dev = like.R.device
    return LinkMap(
        R=R.to(device=dev, dtype=torch.float32).contiguous(), s=like.s, mu_A=like.mu_A.clone(), mu_B=like.mu_B.clone(), meta=meta
    )


def _row_cos(x: Tensor, y: Tensor) -> Tensor:
    """Row-wise cosine of x, y [n, d] -> [n]; raises on a zero row."""
    nx, ny = x.norm(dim=1), y.norm(dim=1)
    if bool((nx == 0).any() or (ny == 0).any()):
        raise ValueError("cosine undefined: a zero vector among the evaluated rows")
    return (x * y).sum(1) / (nx * ny)


def eval_map(m: LinkMap, ZA: Array, ZB: Array, device: Device = None) -> dict:
    """Quality of m on paired (held-out) rows ZA [N, d_A], ZB [N, d_B], with P = m.apply(ZA) in float32 as injected.

    rel_residual = ||ZB - P||_F / ||ZB - mu_B||_F; norm_ratio = ||P - mu_B||_F / ||ZB - mu_B||_F;
    mean_cosine = mean over rows of cos(p - mu_B, zB - mu_B); mean_cosine_uncentred = mean of cos(p, zB); n = N.
    mu_B is the map's (fit) mean. Metrics accumulate in float64 on `device`, in row chunks.
    """
    n, d_A, d_B = _pair_shapes(ZA, ZB)
    if (d_B, d_A) != tuple(m.R.shape):
        raise ValueError(f"ZA [N, {d_A}] and ZB [N, {d_B}] do not match the map's R {tuple(m.R.shape)}")
    dev = _device(device)
    mu_B = m.mu_B.to(device=dev, dtype=torch.float64)
    acc = torch.zeros(5, dtype=torch.float64, device=dev)  # res^2, ZcB^2, Pc^2, sum cos centred, sum cos uncentred
    for sl in _chunks(n, d_A + d_B):
        p = m.apply(_rows(ZA, sl, dev, torch.float32)).double()
        b = _rows(ZB, sl, dev)
        pc, bc = p - mu_B, b - mu_B
        acc += torch.stack(
            [(b - p).square().sum(), bc.square().sum(), pc.square().sum(), _row_cos(pc, bc).sum(), _row_cos(p, b).sum()]
        )
    res2, den2, pred2, cos_c, cos_u = acc.tolist()
    return {
        "n": n,
        "rel_residual": math.sqrt(res2 / den2),
        "norm_ratio": math.sqrt(pred2 / den2),
        "mean_cosine": cos_c / n,
        "mean_cosine_uncentred": cos_u / n,
    }


def _check_plain(obj: object, where: str) -> None:
    """Raise unless obj is built only from None, bool, int, float, str, list, tuple and str-keyed dict (exact types)."""
    if obj is None or type(obj) in (bool, int, float, str):
        return
    if type(obj) in (list, tuple):
        for i, v in enumerate(obj):
            _check_plain(v, f"{where}[{i}]")
        return
    if type(obj) is dict:
        for k, v in obj.items():
            if type(k) is not str:
                raise TypeError(f"{where}: dict key {k!r} is not a str")
            _check_plain(v, f"{where}[{k!r}]")
        return
    raise TypeError(f"{where} has type {type(obj).__name__}; meta must hold plain python values only")


def save_map(path: str | os.PathLike, m: LinkMap) -> None:
    """Write {"R", "s", "mu_A", "mu_B", "meta"} (CPU tensors, python values; loads with weights_only=True), atomically."""
    _check_plain(m.meta, "meta")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # pid-unique temporary name (as io.save_json): two processes fitting the same map each write their own file;
    # os.replace is atomic
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    payload = {"R": m.R.detach().cpu(), "s": m.s, "mu_A": m.mu_A.detach().cpu(), "mu_B": m.mu_B.detach().cpu(), "meta": m.meta}
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_map(path: str | os.PathLike, device: Device = "cpu") -> LinkMap:
    """Read a map written by save_map (weights_only=True) with its tensors on `device`."""
    d = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(d, dict) or set(d) != _SAVED_KEYS:
        raise ValueError(f"{path} is not a saved LinkMap (expected keys {sorted(_SAVED_KEYS)})")
    return LinkMap(R=d["R"], s=d["s"], mu_A=d["mu_A"], mu_B=d["mu_B"], meta=d["meta"])
