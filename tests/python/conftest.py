"""Hermetic pytest fixtures for KernelGuard Python suites (Seams S6 & S7).

Zero top-level `torch` or `triton` imports so pure-CPU tests remain runnable
without a GPU or ML runtime loaded.
"""

from __future__ import annotations

import linecache
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional

import pytest


def _set_loaded_triton_cache_dir(path_str: Optional[str]) -> None:
    """Update `triton.knobs.cache.dir` if and only if `triton` is already imported."""
    triton_mod = sys.modules.get("triton")
    if triton_mod is None:
        return
    knobs = getattr(triton_mod, "knobs", None)
    cache_knobs = getattr(knobs, "cache", None) if knobs is not None else None
    if cache_knobs is None:
        return
    if path_str is None:
        reset_fn = getattr(cache_knobs, "reset", None)
        if callable(reset_fn):
            reset_fn()
        else:
            cache_knobs.dir = os.path.expanduser("~/.triton/cache")
    else:
        cache_knobs.dir = path_str


@pytest.fixture(autouse=True)
def isolated_triton_cache(tmp_path: Path) -> Iterator[Path]:
    """Isolate `TRITON_CACHE_DIR` (and `triton.knobs.cache.dir` if loaded) to `tmp_path`.

    Always restores both the environment variable and Triton's in-process knob
    on teardown so no test leaks a temporary cache path across the suite.
    """
    old_env = os.environ.get("TRITON_CACHE_DIR")
    triton_mod_before = sys.modules.get("triton")
    had_knob_before = False
    old_knob_dir: Optional[str] = None
    if triton_mod_before is not None:
        knobs = getattr(triton_mod_before, "knobs", None)
        cache_knobs = getattr(knobs, "cache", None) if knobs is not None else None
        if cache_knobs is not None and hasattr(cache_knobs, "dir"):
            had_knob_before = True
            old_knob_dir = cache_knobs.dir

    cache_dir = tmp_path / "triton_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache_dir)
    _set_loaded_triton_cache_dir(str(cache_dir))

    try:
        yield cache_dir
    finally:
        if old_env is None:
            os.environ.pop("TRITON_CACHE_DIR", None)
        else:
            os.environ["TRITON_CACHE_DIR"] = old_env

        if had_knob_before:
            _set_loaded_triton_cache_dir(old_knob_dir)
        else:
            _set_loaded_triton_cache_dir(old_env)


@pytest.fixture
def set_triton_cache_dir() -> Callable[[Path], Path]:
    """Switch the active isolated Triton cache dir within a single test (auto-restored by `isolated_triton_cache`)."""

    def _switch(target: Path) -> Path:
        target.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(target)
        _set_loaded_triton_cache_dir(str(target))
        return target

    return _switch


@pytest.fixture
def exec_file_backed(tmp_path: Path) -> Iterator[Callable[[str, Dict[str, Any], str], Path]]:
    """Execute dynamic Python source backed by a file inside `tmp_path` with automatic `linecache` cleanup."""
    created: List[Path] = []
    counter = [0]

    def _exec(src_code: str, ns: Dict[str, Any], filename: str = "kg_mod.py") -> Path:
        idx = counter[0]
        counter[0] += 1
        stem, dot, ext = filename.partition(".")
        unique_name = f"{stem}_{idx}{dot}{ext}" if dot else f"{filename}_{idx}.py"
        path = tmp_path / unique_name
        path.write_text(src_code, encoding="utf-8")
        path_str = str(path)
        ns["__file__"] = path_str
        linecache.checkcache(path_str)
        exec(compile(src_code, path_str, "exec"), ns)
        created.append(path)
        return path

    try:
        yield _exec
    finally:
        for path in created:
            linecache.cache.pop(str(path), None)
