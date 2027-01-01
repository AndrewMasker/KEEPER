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
    headers = {"User-Agent": "keeper-downloader/0.1"}              # identify this client to HTTP servers
    token = os.environ.get("HF_TOKEN")                             # optional HuggingFace auth token for gated repos or higher rate limits
    if token:                                                      # attach Bearer auth only when HF_TOKEN is set
        headers["Authorization"] = f"Bearer {token}"               # standard HTTP Bearer authentication header
    if extra_headers:                                              # merge caller-supplied headers (e.g. Range for resume)
        headers.update(extra_headers)                              # caller headers override defaults if keys collide
    return Request(url, headers=headers)                           # urllib Request ready for urlopen()


def fmt_bytes_pair(written: int, total: int) -> str:
    """Format ``(written, total)`` bytes cleanly as MB for large files or B for tiny test files."""
    if max(written, total) >= 1_000_000:                           # switch to decimal MB once either count reaches 1 MB
        return f"{written / 1e6:.1f}/{total / 1e6:.1f} MB" if total > 0 else f"{written / 1e6:.1f} MB"  # omit denominator if total unknown
    return f"{written}/{total} B" if total > 0 else f"{written} B"  # exact byte counts for small files and unit tests


def _remaining_file_bytes(dest: Path, expected_size: int) -> tuple[int, int]:
    """Return ``(existing_part_bytes, remaining_bytes)`` for ``dest`` before starting a download."""
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):  # final file already complete on disk
        return 0, 0                                                # (0 resumed bytes, 0 bytes left to fetch)
    part = dest.with_name(dest.name + ".part")                     # sibling staging path written during streaming
    existing = part.stat().st_size if part.is_file() else 0        # bytes already saved by an earlier interrupted attempt
    if expected_size > 0 and existing > expected_size:             # oversized .part cannot be a valid prefix of the remote file
        existing = 0                                               # stale oversized .part will be restarted from byte 0
    return existing, max(expected_size - existing, 0)              # clamp remaining bytes at 0 when expected_size is unknown (0)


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
    # Ensure the destination directory exists and skip files that are already complete.
    dest.parent.mkdir(parents=True, exist_ok=True)                 # create nested suite directories on first download
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):  # exact size match (or size unverified)
        return "skipped"                                           # already complete on disk; no network request needed

    # Inspect any leftover .part staging file to determine the HTTP Range resume offset.
    part = dest.with_name(dest.name + ".part")                     # stage in sibling .part so crashes never expose half-written files
    existing = part.stat().st_size if part.is_file() else 0        # byte offset already downloaded on disk
    if expected_size > 0 and existing > expected_size:             # stale oversized .part -> discard and restart cleanly
        part.unlink()                                              # remove corrupt/stale partial file before rewriting
        existing = 0                                               # reset resume offset to byte 0

    # Open the HTTP stream, requesting only the remaining tail when resuming a partial file.
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}  # RFC 7233 byte-range header to resume from `existing`
    try:
        resp = urlopen(_request(url, extra_headers=headers), timeout=timeout)  # open streaming HTTP connection with auth + Range
    except HTTPError as e:                                         # handle 416 when .part already contains the entire file
        if e.code == 416 and existing > 0 and expected_size > 0 and existing == expected_size:  # Range starts at EOF
            part.replace(dest)                                     # .part was already complete; promote atomically
            if on_progress is not None:                            # notify caller so progress bar reaches 100%
                on_progress(existing, expected_size)               # report full byte count
            return "downloaded"                                    # treat promoted .part as a completed download
        raise                                                      # propagate all other HTTP failures (403, 404, 5xx, etc.)

    # Stream response chunks to .part, appending only when the server honors Range with HTTP 206.
    with resp:                                                     # ensure the HTTP socket is always closed on exit
        status = getattr(resp, "status", 200)                      # HTTP status code (206 = partial resume, 200 = full body)
        # Only append if the server honored the Range request with 206 Partial Content.
        mode = "ab" if (existing > 0 and status == 206) else "wb"  # fall back to overwriting from byte 0 if server sent 200
        written = existing if mode == "ab" else 0                  # total bytes on disk (resumed prefix + newly streamed bytes)
        total = expected_size                                      # target full file size in bytes (0 if unknown)
        if total <= 0:                                             # infer total file size from HTTP headers when caller passed 0
            cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None  # remaining payload length from server
            if cl and cl.isdigit():                                # parse numeric Content-Length safely
                total = int(cl) + (existing if mode == "ab" else 0)  # on 206, Content-Length is only the tail, so add resumed prefix
        if on_progress is not None:                                # emit an initial update before blocking on the first read
            on_progress(written, total)                            # show initial status before first chunk arrives
        with open(part, mode) as out:                              # write chunks into .part in append or truncate binary mode
            while True:                                            # stream until server closes body at EOF
                chunk = resp.read(CHUNK_BYTES)                     # read up to 1 MiB from the network stream
                if not chunk:                                      # empty bytes signals clean end of stream
                    break                                          # finish streaming loop
                out.write(chunk)                                   # flush chunk into staging .part file
                written += len(chunk)                              # advance cumulative byte counter
                if on_progress is not None:                        # report incremental download progress
                    on_progress(written, total)                    # notify progress callback with updated byte count

    # Verify byte count before atomically promoting .part to the final destination path.
    if expected_size > 0 and written != expected_size:             # catch premature disconnects or remote size mismatches
        raise RuntimeError(f"incomplete download for {dest.name}: got {written:,} bytes, expected {expected_size:,}")
    part.replace(dest)                                             # atomic same-filesystem rename on local disk or external SSD
    return "downloaded"                                            # report completed download


def _load_downloader(dataset: str) -> Callable[[Sequence[str] | None], None]:
    """Import ``keeper.data.sources.<dataset>.download`` and return its ``run_cli`` handler."""
    # Dynamically import the dataset plugin's downloader module and validate its CLI hook.
    if not dataset.isidentifier():                                 # reject dotted names or path traversal before importing
        raise KeyError(f"{dataset!r} is not a valid dataset name (letters, digits and _ only)")
    module_name = f"keeper.data.sources.{dataset}.download"        # plugin convention: each downloadable source owns download.py
    try:
        mod = importlib.import_module(module_name)                 # lazy import so unused dataset plugins stay unloaded
    except ModuleNotFoundError as e:                               # separate missing plugin from missing dependency inside it
        if e.name not in (module_name, f"keeper.data.sources.{dataset}", "keeper.data.sources"):  # inner import failed
            raise                                                  # preserve original traceback for broken plugin dependencies
        raise KeyError(f"no downloader module {module_name} for dataset {dataset!r}") from None  # plugin module does not exist
    if not hasattr(mod, "run_cli"):                                # enforce the dataset downloader plugin contract
        raise KeyError(f"{module_name} has no run_cli()")
    return mod.run_cli                                             # callable accepting the remaining CLI arguments


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.download`` (dispatches by ``--dataset``)."""
    # Parse only --dataset here and forward all remaining flags to the selected plugin's CLI.
    pre = argparse.ArgumentParser(add_help=False)                  # disable top-level --help so plugin flags appear in --help
    pre.add_argument("--dataset", default="libero", help="Dataset source plugin to download (default: libero).")  # plugin selector
    known, rest = pre.parse_known_args(argv)                       # peel off --dataset and keep all plugin-specific flags intact
    run_cli = _load_downloader(known.dataset)                      # load keeper.data.sources.<dataset>.download.run_cli
    run_cli(rest)                                                  # delegate full CLI parsing and download execution to plugin


if __name__ == "__main__":  # run as `uv run python -m keeper.download --suites libero_spatial`
    main()
