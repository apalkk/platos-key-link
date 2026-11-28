"""Config loading: YAML -> nested ``Cfg`` with "a.b=value" overrides and resolved paths.

A relative ``paths.root`` is resolved against the directory of the config file. Relative entries of
``cfg.paths`` and every ``cfg.models[key].path`` are resolved against ``cfg.paths.root`` (after overrides
are applied). Other relative paths in the config (for example ``madeup.dir`` or ``fit.raw``) stay as
written; resolve them with ``cfg.path("root") / value``.

A model entry is ``{id, revision?, path?}``: ``id`` is the Hugging Face model id. Without ``path`` the
model is read from the Hugging Face Hub cache (downloaded on first use, at ``revision`` if given); see
``model_dir``.
"""
from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

_API_NAMES = frozenset({"path", "to_dict", "origin"})
_MODEL_KEYS = frozenset({"id", "revision", "path"})
HUB_FILES = ("*.json", "*.txt", "*.model")   # config and tokenizer files of a Hub snapshot
HUB_WEIGHTS = ("*.safetensors",)


class Cfg(Mapping):
    """Nested config with attribute access (``cfg.grid.layers``) and item access (``cfg["grid"]``).

    Data keys take precedence over methods, so ``cfg.models.q15.path`` is the model directory string
    while ``cfg.path("results")`` (root config, which has no ``path`` key) is the method.
    """

    def __init__(self, data: Mapping[str, Any], origin: dict | None = None) -> None:
        object.__setattr__(self, "_data", {})
        object.__setattr__(self, "_origin", origin)
        for k, v in data.items():
            self[k] = v

    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("_"):
            data = object.__getattribute__(self, "_data")
            if name in data:
                return data[name]
            try:
                return object.__getattribute__(self, name)
            except AttributeError:
                raise AttributeError(f"config has no key {name!r} (keys: {sorted(data)})") from None
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            raise AttributeError(f"cannot set private attribute {name!r} on Cfg")
        self[name] = value

    def __getitem__(self, key: str) -> Any:
        data = self._data
        if key not in data:
            raise KeyError(f"config has no key {key!r} (keys: {sorted(data)})")
        return data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if not isinstance(key, str):
            raise TypeError(f"config keys must be strings, got {key!r}")
        self._data[key] = Cfg(value) if isinstance(value, Mapping) and not isinstance(value, Cfg) else value

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Cfg({self.to_dict()!r})"

    def __getstate__(self) -> dict:
        return {"_data": dict(self._data), "_origin": self._origin}  # own dict, so copy.copy does not alias

    def __setstate__(self, state: dict) -> None:
        object.__setattr__(self, "_data", state["_data"])
        object.__setattr__(self, "_origin", state["_origin"])

    def to_dict(self) -> dict:
        """Deep plain-dict copy (nested Cfg -> dict, lists copied)."""
        return {k: _plain(v) for k, v in self._data.items()}

    def path(self, name: str) -> Path:
        """``cfg.paths[name]`` as a Path (absolute after ``load_config``)."""
        return Path(self["paths"][name])

    @property
    def origin(self) -> dict | None:
        """``{"path", "overrides"}`` for a config made by ``load_config``; None for nested sections."""
        return copy.deepcopy(self._origin)


def _plain(v: Any) -> Any:
    if isinstance(v, Cfg):
        return v.to_dict()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return copy.deepcopy(v)


def _apply_override(raw: dict, override: str) -> None:
    """Apply one "a.b.c=value" override in place; the key path must already exist."""
    if "=" not in override:
        raise ValueError(f"override {override!r} is not of the form a.b=value")
    key, text = override.split("=", 1)
    parts = key.strip().split(".")
    if not all(parts):
        raise ValueError(f"override {override!r} has an empty key component")
    node = raw
    for i, part in enumerate(parts):
        here = ".".join(parts[: i + 1])
        if not isinstance(node, dict):
            raise KeyError(f"override {override!r}: {'.'.join(parts[:i])!r} is not a mapping")
        if part not in node:
            raise KeyError(f"override {override!r}: unknown config key {here!r} (known under it: {sorted(node)})")
        if i < len(parts) - 1:
            node = node[part]
    value = yaml.safe_load(text)
    if isinstance(node[parts[-1]], dict) and not isinstance(value, dict):
        raise TypeError(f"override {override!r}: {key!r} is a mapping; set one of its keys instead")
    node[parts[-1]] = value


def _resolve(root: Path, p: str) -> str:
    q = Path(p)
    return str(q if q.is_absolute() else root / q)


def _validate(raw: dict, source: str) -> None:
    for k in ("paths", "models", "directions"):
        if k not in raw:
            raise KeyError(f"{source}: missing top-level key {k!r}")
    if "root" not in raw["paths"]:
        raise KeyError(f"{source}: missing paths.root")
    for key, m in raw["models"].items():
        if not isinstance(m, dict) or "id" not in m or not set(m) <= _MODEL_KEYS:
            raise ValueError(f"{source}: models.{key} must have the key id and optionally revision and path, "
                             f"got {m!r}")
    for d in raw["directions"]:
        if len(d) != 2 or any(k not in raw["models"] for k in d):
            raise ValueError(f"{source}: direction {d!r} must be [sender, receiver] model keys")
    clash = _API_NAMES & set(raw)
    if clash:
        raise ValueError(f"{source}: top-level keys {sorted(clash)} shadow Cfg methods")


def load_config(path: str = "configs/link.yaml", overrides: Sequence[str] = ()) -> Cfg:
    """Load a YAML config, apply "a.b=value" overrides (YAML-parsed), resolve paths against paths.root.

    A relative ``path`` argument is taken relative to the current directory, a relative paths.root
    relative to the config file's directory. An override for an unknown key raises KeyError.
    """
    if isinstance(overrides, str):
        raise TypeError("overrides must be a sequence of 'a.b=value' strings, not one string")
    src = Path(path).resolve()
    with open(src) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{src}: top level must be a mapping")
    for ov in overrides:
        _apply_override(raw, ov)
    _validate(raw, str(src))
    root = Path(raw["paths"]["root"])
    root = root if root.is_absolute() else (src.parent / root).resolve()
    raw["paths"] = {k: (str(root) if k == "root" else _resolve(root, v)) for k, v in raw["paths"].items()}
    for m in raw["models"].values():
        m.setdefault("revision", None)
        m["path"] = None if m.get("path") is None else _resolve(root, m["path"])
    return Cfg(raw, origin={"path": str(src), "overrides": list(overrides)})


def model_dir(cfg: Cfg, key: str, weights: bool = False) -> Path:
    """Local directory of model `key`: ``models.<key>.path`` if set, else the Hugging Face Hub snapshot of
    ``models.<key>.id`` at ``models.<key>.revision``, downloaded on first use (config and tokenizer files only, plus
    the safetensors weights if `weights`)."""
    m = cfg.models[key]
    if m.path is not None:
        return Path(m.path)
    from huggingface_hub import snapshot_download  # deferred: only needed for Hub models

    patterns = list(HUB_FILES + (HUB_WEIGHTS if weights else ()))
    return Path(snapshot_download(repo_id=str(m.id), revision=m.revision, allow_patterns=patterns))


def snapshot(cfg: Cfg) -> dict:
    """Plain-dict copy of the full config, for provenance."""
    return cfg.to_dict()
