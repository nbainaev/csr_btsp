#!/usr/bin/env python3
"""Verify or unpack the five research archives. No simulation imports."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from zipfile import BadZipFile, ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
BLOCK = 1024 * 1024


def manifest(text):
    result = {}
    for line in text.splitlines():
        digest, name = line.split("  ", 1)
        if name in result or len(digest) != 64 or not name:
            raise ValueError(f"Bad checksum entry for {name!r}")
        result[name] = digest
    return result


def verify(file, expected):
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {file}. Check your copy before retrying.")


def unpack(file, root):
    with ZipFile(file) as archive:
        hashes = manifest(archive.read("SHA256SUMS").decode("utf-8"))
        names = archive.namelist()
        if len(set(names)) != len(names) or set(names) != set(hashes) | {"SHA256SUMS"}:
            raise ValueError(f"Unexpected member list in {file}")
        for info in archive.infolist():
            name = info.filename
            p = PurePosixPath(name)
            if (p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name
                    or stat.S_ISLNK(info.external_attr >> 16) or str(p) != name):
                raise ValueError(f"Unsafe archive path {name!r}")
            target = root / p
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, BLOCK)
            if name in hashes:
                verify(target, hashes[name])
    print(f"{file.name}: {len(hashes)} member hashes verified")


def main():
    hashes = manifest((DATA / "SHA256SUMS").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "extract"])
    parser.add_argument("archives", nargs="*", help="Study names, default all: " +
                        ", ".join(Path(n).stem for n in hashes))
    parser.add_argument("--directory", type=Path, default=DATA, help="Local ZIP folder")
    parser.add_argument("--output", type=Path, help="Fresh extraction directory")
    args = parser.parse_args()
    names = {name.removesuffix(".zip") + ".zip" for name in args.archives} or set(hashes)
    if names - hashes.keys():
        parser.error("Unknown archive: " + ", ".join(sorted(names - hashes.keys())))
    if args.output and args.action != "extract":
        parser.error("--output is for extract only")
    output = args.output or args.directory / "records"
    if args.action == "extract" and (output.exists() or output.is_symlink()):
        parser.error(f"{output} already exists. Choose a new --output folder.")
    try:
        for name, digest in hashes.items():
            if name not in names:
                continue
            if Path(name).name != name or not name.endswith(".zip"):
                raise ValueError("Invalid archive name")
            file = args.directory / name
            verify(file, digest)
            print(f"{file.name}: SHA-256 verified")
        if args.action == "extract":
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp) / "records"
                for name in hashes:
                    if name in names:
                        folder = "study/checkpoints" if name == "checkpoints.zip" else Path(name).stem
                        unpack(args.directory / name, stage / folder)
                if output.exists() or output.is_symlink():
                    raise FileExistsError(output)
                stage.rename(output)
            print(f"Records are in {output}")
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Archive operation failed: {exc}\n")


if __name__ == "__main__":
    main()
