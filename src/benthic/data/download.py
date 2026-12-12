"""Sequential manifest downloader with exact Content-Length, SHA256, and zip-slip guards.

Implements docs/specs/01-data.md §3.1.
"""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from benthic.common import load_config

USER_AGENT: str = "benthic-ipp/0.1 (research)"
CHUNK_BYTES: int = 1_048_576  # 1 MiB
REQUEST_TIMEOUT_SEC: int = 120

FetchFn = Callable[[str, Path, str], None]


@dataclass(frozen=True)
class DownloadRecord:
    """Metadata recorded for each manifest file after download/skip verification."""

    block: str
    layer: str
    filename: str
    path: Path
    extract_dir: Path | None
    size_bytes: int
    sha256: str
    status: str  # "downloaded" or "skipped"


def compute_sha256(path: Path) -> str:
    """Compute hex SHA256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def urllib_fetch(url: str, dest_path: Path, user_agent: str = USER_AGENT) -> None:
    """Stream ``url`` to ``dest_path`` using urllib with the research User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
        with dest_path.open("wb") as out_fh:
            while chunk := resp.read(CHUNK_BYTES):
                out_fh.write(chunk)


def _validate_zip_member_path(member_name: str, dest_dir_resolved: Path) -> None:
    """Reject zip entries with path traversal ('..'), absolute paths, or drive letters."""
    if not member_name or member_name.startswith(("/", "\\")):
        raise ValueError(f"Unsafe zip path (absolute): {member_name!r}")

    win_path = PureWindowsPath(member_name)
    posix_path = PurePosixPath(member_name.replace("\\", "/"))
    if win_path.drive or win_path.is_absolute() or posix_path.is_absolute():
        raise ValueError(f"Unsafe zip path (absolute/drive): {member_name!r}")

    parts = [p for p in member_name.replace("\\", "/").split("/") if p]
    if any(part == ".." for part in parts):
        raise ValueError(f"Unsafe zip path (parent traversal): {member_name!r}")

    target = (dest_dir_resolved / Path(*parts)).resolve()
    if not target.is_relative_to(dest_dir_resolved):
        raise ValueError(f"Unsafe zip path (escapes target dir): {member_name!r}")


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract a zip archive after validating all member paths up front."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        # Validate every entry BEFORE writing any file to disk.
        for info in infos:
            _validate_zip_member_path(info.filename, dest_resolved)

        for info in infos:
            parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
            if not parts:
                continue
            target = dest_resolved.joinpath(*parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_fh, target.open("wb") as dst_fh:
                    while chunk := src_fh.read(CHUNK_BYTES):
                        dst_fh.write(chunk)

    return dest_dir


def _write_sha256sums(block_dir: Path, records: list[DownloadRecord]) -> Path:
    """Write ``<sha256>  <filename>`` entries to ``<block_dir>/SHA256SUMS``."""
    sums_path = block_dir / "SHA256SUMS"
    lines = [f"{rec.sha256}  {rec.filename}\n" for rec in records]
    sums_path.write_text("".join(lines), encoding="utf-8")
    return sums_path


def download_manifest(
    manifest_path: str | Path,
    raw_dir: str | Path = Path("data/raw"),
    block_filter: str | None = None,
    fetch: FetchFn | None = None,
) -> list[DownloadRecord]:
    """Sequentially download, verify, hash, and extract files listed in ``manifest_path``.

    Implements docs/specs/01-data.md §3.1:
      - Sequential download only (no parallel requests).
      - Atomic ``.part`` download + exact ``content_length_bytes`` check.
      - Existing file with exact size is skipped (not re-downloaded).
      - Writes ``SHA256SUMS`` per block.
      - Extracts ``.zip`` files safely into ``data/raw/<block>/<layer>/<zip_stem>/``.
    """
    manifest = load_config(manifest_path)
    blocks = manifest.get("blocks", [])
    if block_filter is not None:
        blocks = [b for b in blocks if b["name"] == block_filter]
        if not blocks:
            raise ValueError(f"Block {block_filter!r} not found in {manifest_path}.")

    fetcher: FetchFn = urllib_fetch if fetch is None else fetch
    raw_root = Path(raw_dir)
    all_records: list[DownloadRecord] = []

    for block in blocks:
        block_name: str = block["name"]
        block_dir = raw_root / block_name
        block_dir.mkdir(parents=True, exist_ok=True)
        block_records: list[DownloadRecord] = []

        for entry in block["files"]:
            url: str = entry["url"]
            filename: str = entry["filename"]
            layer: str = entry["layer"]
            expected_bytes: int | None = entry.get("content_length_bytes")
            dest_path = block_dir / filename
            part_path = block_dir / f"{filename}.part"

            if (
                dest_path.is_file()
                and expected_bytes is not None
                and dest_path.stat().st_size == int(expected_bytes)
            ):
                status = "skipped"
                actual_bytes = dest_path.stat().st_size
            else:
                if part_path.exists():
                    part_path.unlink()
                try:
                    fetcher(url, part_path, USER_AGENT)
                except Exception:
                    part_path.unlink(missing_ok=True)
                    raise

                actual_bytes = part_path.stat().st_size
                if expected_bytes is not None and actual_bytes != int(expected_bytes):
                    part_path.unlink(missing_ok=True)
                    dest_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"Size mismatch for {filename}: expected {expected_bytes} B, "
                        f"got {actual_bytes} B."
                    )
                part_path.replace(dest_path)
                status = "downloaded"

            sha256_hex = compute_sha256(dest_path)
            extract_dir: Path | None = None
            if dest_path.suffix.lower() == ".zip":
                extract_dir = block_dir / layer / dest_path.stem
                already_extracted = extract_dir.is_dir() and any(extract_dir.iterdir())
                if status == "downloaded" or not already_extracted:
                    safe_extract_zip(dest_path, extract_dir)

            rec = DownloadRecord(
                block=block_name,
                layer=layer,
                filename=filename,
                path=dest_path,
                extract_dir=extract_dir,
                size_bytes=actual_bytes,
                sha256=sha256_hex,
                status=status,
            )
            block_records.append(rec)
            all_records.append(rec)

        _write_sha256sums(block_dir, block_records)

    return all_records
