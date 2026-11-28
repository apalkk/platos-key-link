"""JSON / JSONL helpers, provenance and timestamped logging."""
from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from keylink.config import Cfg, snapshot

_PKG_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PKG_DIR.parent


def log(msg: str) -> None:
    """Print ``[YYYY-mm-dd HH:MM:SS] msg`` to stdout and flush."""
    print(f"[{_dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _json_default(obj: Any) -> Any:
    """Encode numpy / torch scalars and arrays (anything with ``tolist``) and paths."""
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serialisable: {obj!r}")


def _dumps(obj: Any, **kw: Any) -> str:
    return json.dumps(obj, default=_json_default, **kw)


def _repair_tail(path: Path) -> None:
    """Make the file end in a newline before appending: a last line that parses gets its newline,
    a truncated one (interrupted write) is cut."""
    size = path.stat().st_size
    if size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        data = f.read()
        cut = data.rfind(b"\n") + 1  # 0 if the only line is partial
        try:
            json.loads(data[cut:])
        except json.JSONDecodeError:
            f.truncate(cut)
            log(f"write_jsonl: dropped a truncated last line ({size - cut} bytes) from {path}")
        else:
            f.seek(0, os.SEEK_END)
            f.write(b"\n")


def write_jsonl(path: str | Path, rows: Iterable[dict], append: bool = False) -> None:
    """Write one JSON object per line, flushing after each row; creates parent dirs.

    With ``append=True`` a truncated last line left by a crash is removed first.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if append and path.exists():
        _repair_tail(path)
    with open(path, "a" if append else "w") as f:
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError(f"write_jsonl: rows must be dicts, got {type(row).__name__}")
            f.write(_dumps(row) + "\n")
            f.flush()


def read_jsonl(path: str | Path) -> list[dict]:
    """All rows of a JSONL file; [] if it is missing. A truncated last line (no newline) is skipped;
    any other unparseable line raises."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.split("\n")
    rows: list[dict] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            if i == len(lines) - 1:  # last line with no trailing newline: interrupted write
                log(f"read_jsonl: skipping truncated last line {i + 1} of {path}")
                continue
            raise ValueError(f"{path}: line {i + 1} is not valid JSON: {e}") from e
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {i + 1} is not a JSON object")
        rows.append(row)
    return rows


def save_json(path: str | Path, obj: Any) -> None:
    """Write JSON (indent 2) atomically via a temp file; creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(_dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def load_json(path: str | Path) -> Any:
    """Read a JSON file (raises if missing)."""
    with open(path) as f:
        return json.load(f)


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _code_hashes() -> dict[str, str]:
    """sha1 of every keylink/**/*.py, keyed by path relative to the project root."""
    files = sorted(p for p in _PKG_DIR.rglob("*.py") if "__pycache__" not in p.parts)
    return {str(p.relative_to(_PROJECT_ROOT)): _sha1(p) for p in files}


def _calling_script() -> dict | None:
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if main_file is None:  # interactive or `python -c`
        return None
    p = Path(main_file).resolve()
    return {"path": str(p), "sha1": _sha1(p)}


def provenance(cfg: Cfg, **extra: Any) -> dict:
    """Config snapshot, code and script sha1s, host, time, library versions and devices; ``extra``
    is merged in at the top level (a clash with a standard field raises)."""
    import torch  # deferred: keeps config/metrics imports light

    conf = snapshot(cfg)
    origin = cfg.origin or {}
    code = _code_hashes()
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    out = {
        "time": _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": gpus,
        "argv": list(sys.argv),
        "script": _calling_script(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": importlib.metadata.version("transformers"),
        "numpy": importlib.metadata.version("numpy"),
        "code_sha1": code,
        "code_sha1_all": hashlib.sha1(_dumps(code, sort_keys=True).encode()).hexdigest(),
        "config_path": origin.get("path"),
        "overrides": origin.get("overrides"),
        "config_sha1": hashlib.sha1(_dumps(conf, sort_keys=True).encode()).hexdigest(),
        "config": conf,
    }
    clash = set(extra) & set(out)
    if clash:
        raise KeyError(f"provenance: extra fields {sorted(clash)} clash with standard fields")
    out.update(extra)
    return out
