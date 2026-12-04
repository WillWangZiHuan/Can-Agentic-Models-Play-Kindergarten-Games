"""Pack, verify, and restore lossless run archives or individual Codex request traces."""

import argparse
import base64
import binascii
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import zlib


IMAGE_URL = re.compile(rb"data:image/[A-Za-z0-9.+-]+;base64,")
ARCHIVE_NAME = "payloads.sqlite3"
SCHEMA = """
CREATE TABLE payloads (
    name TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    content BLOB NOT NULL,
    image_refs TEXT NOT NULL
);
CREATE TABLE images (sha256 TEXT PRIMARY KEY, content BLOB NOT NULL);
PRAGMA user_version = 1;
"""


def separate_images(data, database, stored_images):
    text = bytearray()
    references = []
    previous_end = 0
    position = 0
    while match := IMAGE_URL.search(data, position):
        start = match.end()
        end = data.find(b'"', start)
        position = start
        if end == -1:
            break
        while end > start and data[end - 1] == ord("\\"):
            end -= 1
        if end - start < 128:
            continue
        encoded = memoryview(data)[start:end]
        digest = hashlib.sha256(encoded).hexdigest()
        if digest not in stored_images:
            try:
                decoded = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error):
                continue
            if base64.b64encode(decoded) != encoded:
                continue
            database.execute("INSERT INTO images VALUES (?, ?)", (digest, decoded))
            stored_images.add(digest)
        text.extend(memoryview(data)[previous_end:start])
        references.append((len(text), digest))
        previous_end = position = end
    text.extend(memoryview(data)[previous_end:])
    return zlib.compress(text, level=3), json.dumps(references, separators=(",", ":"))


def fingerprint(file):
    info = file.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file: {file}")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify_or_restore(archive, destination=None):
    image_cache = OrderedDict()
    cache_bytes = 0
    verified = {}
    with closing(sqlite3.connect(archive.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        if database.execute("PRAGMA user_version").fetchone() != (1,):
            raise ValueError(f"Unrecognized archive version: {archive}")
        for name, size, expected, compressed, refs in database.execute(
            "SELECT name, size, sha256, content, image_refs FROM payloads ORDER BY name"
        ):
            if Path(name).name != name or not name.endswith(".json"):
                raise ValueError(f"Invalid payload filename: {name}")
            text = memoryview(zlib.decompress(compressed))
            output = destination / name if destination else None
            digest = hashlib.sha256()
            written = 0

            def consume(part, stream):
                nonlocal written
                written += len(part)
                digest.update(part)
                if stream is not None:
                    stream.write(part)

            # Exclusive creation prevents a restore from overwriting existing data.
            stream = output.open("xb") if output else None
            try:
                offset = 0
                for boundary, image in json.loads(refs):
                    if not offset <= boundary <= len(text):
                        raise ValueError(f"Invalid image reference: {name}")
                    if image not in image_cache:
                        row = database.execute(
                            "SELECT content FROM images WHERE sha256 = ?", (image,)
                        ).fetchone()
                        if row is None:
                            raise ValueError(f"Missing image: {image}")
                        encoded = base64.b64encode(row[0])
                        if hashlib.sha256(encoded).hexdigest() != image:
                            raise ValueError(f"Corrupted image: {image}")
                        image_cache[image] = encoded
                        cache_bytes += len(encoded)
                        while cache_bytes > 128 * 1024**2 and len(image_cache) > 1:
                            _, discarded = image_cache.popitem(last=False)
                            cache_bytes -= len(discarded)
                    image_cache.move_to_end(image)
                    consume(text[offset:boundary], stream)
                    consume(image_cache[image], stream)
                    offset = boundary
                consume(text[offset:], stream)
                if written != size or digest.hexdigest() != expected:
                    raise ValueError(f"Payload verification failed: {archive}/{name}")
                verified[name] = (size, expected)
            except BaseException:
                if stream is not None:
                    stream.close()
                    output.unlink()
                raise
            finally:
                if stream is not None:
                    stream.close()
    return verified


def archive_folder(folder, remove_originals):
    files = sorted(folder.iterdir())
    if not files or any(file.suffix != ".json" for file in files):
        raise ValueError(f"Expected a payload directory containing only JSON files: {folder}")
    fingerprints = {file.name: fingerprint(file) for file in files}
    source_bytes = sum(info[2] for info in fingerprints.values())
    archive = folder.with_name(ARCHIVE_NAME)

    if archive.exists():
        verified = verify_or_restore(archive)
        for file in files:
            with file.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    digest.update(chunk)
            if verified.get(file.name) != (fingerprints[file.name][2], digest.hexdigest()):
                raise ValueError(f"On-disk file differs from its archive: {file}")
    else:
        fd, filename = tempfile.mkstemp(prefix=".payloads-", suffix=".sqlite3", dir=folder.parent)
        os.close(fd)
        temporary = Path(filename)
        try:
            expected = {}
            with closing(sqlite3.connect(temporary)) as database:
                database.executescript(SCHEMA)
                stored_images = set()
                for file in files:
                    data = file.read_bytes()
                    digest = hashlib.sha256(data).hexdigest()
                    content, references = separate_images(data, database, stored_images)
                    expected[file.name] = (len(data), digest)
                    database.execute(
                        "INSERT INTO payloads VALUES (?, ?, ?, ?, ?)",
                        (file.name, len(data), digest, content, references),
                    )
                    del data
                database.commit()
            if verify_or_restore(temporary) != expected:
                raise ValueError(f"Incomplete archive: {folder}")
            if temporary.stat().st_size >= source_bytes:
                return 0, source_bytes, source_bytes
            os.link(temporary, archive)
        finally:
            temporary.unlink()

    if remove_originals:
        if sorted(folder.iterdir()) != files or any(
            fingerprint(file) != fingerprints[file.name] for file in files
        ):
            raise RuntimeError(f"Payloads changed during archive creation: {folder}")
        for file in files:
            file.unlink()
        folder.rmdir()
    return len(files), source_bytes, archive.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("roots", nargs="+", type=Path)
    pack.add_argument("--jobs", type=int, default=1)
    pack.add_argument("--remove-originals", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("archive", type=Path)
    restore = commands.add_parser("restore")
    restore.add_argument("archive", type=Path)
    restore.add_argument("destination", type=Path)
    for action in ("pack-run", "verify-run", "restore-run"):
        command = commands.add_parser(action)
        command.add_argument("source", type=Path)
        if action != "verify-run":
            command.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command.endswith("-run"):
        if __package__:
            from . import lossless_run_archive as runs
        else:
            import lossless_run_archive as runs
        if args.command == "verify-run":
            count = runs.verify_run(args.source)
        elif args.command == "restore-run":
            count = runs.restore_run(args.source, args.destination)
        else:
            count = runs.pack_run(args.source, args.destination)
        print(f"{args.command}: {count} verified files")
        return
    if args.command == "pack":
        folders = set()
        for root in args.roots:
            if not root.is_dir():
                parser.error(f"Missing input directory: {root}")
            candidates = [root] if root.name == "payloads" else root.rglob("payloads")
            folders.update(
                path.resolve() for path in candidates
                if path.is_dir() and not path.is_symlink() and "native_trace" in path.parts
            )
        if not folders:
            parser.error("No native_trace payload directories matched")

        def process(folder):
            count, before, after = archive_folder(folder, args.remove_originals)
            print(f"{count:4} files {before / 1e9:7.3f} → {after / 1e9:7.3f} GB  {folder}", flush=True)
            return count, before, after

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(process, sorted(folders)))
        count, before, after = map(sum, zip(*results))
        print(f"Total: {count} verified files, {before / 1e9:.3f} → {after / 1e9:.3f} GB")
    else:
        destination = args.destination if args.command == "restore" else None
        if destination:
            destination.mkdir(parents=True, exist_ok=False)
        verified = verify_or_restore(args.archive, destination)
        print(f"Verified {len(verified)} payload files")


if __name__ == "__main__":
    main()
