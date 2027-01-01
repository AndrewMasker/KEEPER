"""Resumable dataset downloader CLI and generic HTTP Range file download helper.

Generic utilities (``download_file``, ``fmt_bytes_pair``) use only the Python
standard library with HTTP ``Range`` resume (``.part`` -> atomic rename) so
interrupted downloads or external-SSD disconnects never leave corrupt files.

Dataset-specific download logic lives inside each dataset plugin under
``keeper/data/sources/<dataset>/download.py`` (exposing ``run_cli(argv)``) and
is dispatched by ``--dataset <name>`` (default ``libero``)::

    # Preview LIBERO sizes without downloading:
    uv run python -m keeper.download --suites all --dry-run

    # Download 2 tasks of libero_spatial as a fast smoke test:
    uv run python -m keeper.download --suites libero_spatial --max-tasks 2 --out /mnt/ssd/libero

    # Explicit dataset selector (same as above):
    uv run python -m keeper.download --dataset libero --suites target --out /mnt/ssd/libero
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import importlib
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

CHUNK_BYTES = 1024 * 1024                                         # 1 MiB streaming buffer


def _request(url: str, *, extra_headers: dict[str, str] | None = None) -> Request:
    """Build a urllib ``Request`` attaching ``HF_TOKEN`` if present in the environment."""
    headers = {"User-Agent": "keeper-downloader/0.1"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        headers.update(extra_headers)
    return Request(url, headers=headers)


def fmt_bytes_pair(written: int, total: int) -> str:
    """Format ``(written, total)`` bytes cleanly as MB for large files or B for tiny test files."""
    if max(written, total) >= 1_000_000:
        return f"{written / 1e6:.1f}/{total / 1e6:.1f} MB" if total > 0 else f"{written / 1e6:.1f} MB"
    return f"{written}/{total} B" if total > 0 else f"{written} B"


def _remaining_file_bytes(dest: Path, expected_size: int) -> tuple[int, int]:
    """Return ``(existing_part_bytes, remaining_bytes)`` for ``dest`` before starting a download."""
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        return 0, 0
    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and existing > expected_size:
        existing = 0                                              # stale oversized .part will be restarted
    return existing, max(expected_size - existing, 0)


def download_file(
    url: str,
    dest: Path,
    *,
    expected_size: int = 0,
    timeout: float = 60.0,
    on_progress: Callable[[int, int], None] | None = None,
) -> str:
    """Download ``url`` into ``dest`` with HTTP Range resume and atomic rename.

    Returns ``"skipped"`` if ``dest`` already exists with ``expected_size``
    bytes, or ``"downloaded"`` after writing and atomically renaming ``.part``.
    When ``on_progress`` is supplied, calls ``on_progress(written_bytes, total_bytes)``
    at transfer start and after every streamed chunk.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        return "skipped"

    part = dest.with_name(dest.name + ".part")                    # never expose a half-written file
    existing = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and existing > expected_size:            # stale oversized .part -> restart cleanly
        part.unlink()
        existing = 0

    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    try:
        resp = urlopen(_request(url, extra_headers=headers), timeout=timeout)
    except HTTPError as e:
        if e.code == 416 and existing > 0 and expected_size > 0 and existing == expected_size:
            part.replace(dest)                                    # .part was already complete
            if on_progress is not None:
                on_progress(existing, expected_size)
            return "downloaded"
        raise

    with resp:
        status = getattr(resp, "status", 200)
        # Only append if the server honored the Range request with 206 Partial Content.
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        written = existing if mode == "ab" else 0
        total = expected_size
        if total <= 0:
            cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
            if cl and cl.isdigit():
                total = int(cl) + (existing if mode == "ab" else 0)
        if on_progress is not None:
            on_progress(written, total)                           # show initial status before first chunk arrives
        with open(part, mode) as out:
            while True:
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if on_progress is not None:
                    on_progress(written, total)

    if expected_size > 0 and written != expected_size:
        raise RuntimeError(f"incomplete download for {dest.name}: got {written:,} bytes, expected {expected_size:,}")
    part.replace(dest)                                            # atomic commit on local disk or external SSD
    return "downloaded"


def _load_downloader(dataset: str) -> Callable[[Sequence[str] | None], None]:
    """Import ``keeper.data.sources.<dataset>.download`` and return its ``run_cli`` handler."""
    if not dataset.isidentifier():
        raise KeyError(f"{dataset!r} is not a valid dataset name (letters, digits and _ only)")
    module_name = f"keeper.data.sources.{dataset}.download"
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name not in (module_name, f"keeper.data.sources.{dataset}", "keeper.data.sources"):
            raise
        raise KeyError(f"no downloader module {module_name} for dataset {dataset!r}") from None
    if not hasattr(mod, "run_cli"):
        raise KeyError(f"{module_name} has no run_cli()")
    return mod.run_cli


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.download`` (dispatches by ``--dataset``)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--dataset", default="libero", help="Dataset source plugin to download (default: libero).")
    known, rest = pre.parse_known_args(argv)
    run_cli = _load_downloader(known.dataset)
    run_cli(rest)


if __name__ == "__main__":  # run as `uv run python -m keeper.download --suites libero_spatial`
    main()
