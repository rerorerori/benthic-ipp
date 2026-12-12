"""Offline unit tests for manifest downloading and safe zip extraction (T1.6)."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest
import yaml

from benthic.data.download import (
    USER_AGENT,
    download_manifest,
    safe_extract_zip,
)


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, payload in entries.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def test_t1_6_download_size_mismatch_deletes_and_raises(tmp_path: Path) -> None:
    """T1.6a: Content-Length mismatch deletes partial file and raises ValueError."""
    payload = b"short payload"
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "blocks": [
                    {
                        "name": "blk",
                        "files": [
                            {
                                "url": "https://example.invalid/bad.zip",
                                "filename": "bad.zip",
                                "layer": "bathy",
                                "content_length_bytes": len(payload) + 100,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    seen_ua: list[str] = []

    def fake_fetch(url: str, dest: Path, user_agent: str) -> None:
        seen_ua.append(user_agent)
        dest.write_bytes(payload)

    raw_dir = tmp_path / "raw"
    with pytest.raises(ValueError, match="Size mismatch"):
        download_manifest(manifest_path, raw_dir=raw_dir, fetch=fake_fetch)

    assert seen_ua == [USER_AGENT]
    assert not (raw_dir / "blk" / "bad.zip").exists()
    assert not (raw_dir / "blk" / "bad.zip.part").exists()


def test_t1_6_download_skips_existing_valid_and_writes_sha256(tmp_path: Path) -> None:
    """T1.6b: Valid download writes SHA256SUMS, extracts zip, and skips second run."""
    zip_bytes = _make_zip_bytes({"inner/test.txt": b"hello seafloor"})
    expected_sha = hashlib.sha256(zip_bytes).hexdigest()

    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "blocks": [
                    {
                        "name": "blk",
                        "files": [
                            {
                                "url": "https://example.invalid/good.zip",
                                "filename": "good.zip",
                                "layer": "bathy",
                                "content_length_bytes": len(zip_bytes),
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    call_count = 0

    def fake_fetch(url: str, dest: Path, user_agent: str) -> None:
        nonlocal call_count
        call_count += 1
        dest.write_bytes(zip_bytes)

    raw_dir = tmp_path / "raw"
    first = download_manifest(manifest_path, raw_dir=raw_dir, fetch=fake_fetch)
    assert call_count == 1
    assert len(first) == 1
    assert first[0].status == "downloaded"
    assert first[0].sha256 == expected_sha
    assert (raw_dir / "blk" / "bathy" / "good" / "inner" / "test.txt").read_bytes() == (
        b"hello seafloor"
    )

    sha_file = raw_dir / "blk" / "SHA256SUMS"
    assert sha_file.is_file()
    assert f"{expected_sha}  good.zip" in sha_file.read_text(encoding="utf-8")

    # Second run must skip fetch because file exists with exact size.
    second = download_manifest(manifest_path, raw_dir=raw_dir, fetch=fake_fetch)
    assert call_count == 1
    assert second[0].status == "skipped"
    assert second[0].sha256 == expected_sha


@pytest.mark.parametrize(
    "bad_member",
    [
        "../escape.txt",
        "subdir/../../escape.txt",
        "/etc/passwd",
        "C:\\Windows\\evil.txt",
    ],
)
def test_t1_6_safe_extract_rejects_zip_traversal(
    tmp_path: Path,
    bad_member: str,
) -> None:
    """T1.6c: Zip entries containing '..' or absolute paths are rejected."""
    zip_path = tmp_path / "evil.zip"
    zip_path.write_bytes(
        _make_zip_bytes(
            {
                "ok.txt": b"safe",
                bad_member: b"malicious",
            }
        )
    )
    dest = tmp_path / "out"

    with pytest.raises(ValueError, match="Unsafe zip path"):
        safe_extract_zip(zip_path, dest)

    # Atomic check before extraction: nothing should have been extracted.
    assert not (dest / "ok.txt").exists()
