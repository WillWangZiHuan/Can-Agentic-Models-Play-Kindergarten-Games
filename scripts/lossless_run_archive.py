"""Pack a sealed attempt into a self-contained directory and restore its original file bytes."""

import base64
import binascii
from contextlib import closing, contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import tempfile
import zlib


# Existing payload databases index the SHA-256 of the *encoded* image.
PNG = re.compile(rb"iVBORw0KGgo[A-Za-z0-9+/]*={0,2}")
FORMAT = "bench-run-lossless-v1"


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def inventory(root):
    files = {}
    dirs = []

    def fail(error):
        raise error

    for parent, children, names in os.walk(root, onerror=fail):
        for item in children + names:
            path = Path(parent) / item
            info = path.lstat()
            name = path.relative_to(root).as_posix()
            if stat.S_ISDIR(info.st_mode):
                dirs.append(name)
            elif stat.S_ISREG(info.st_mode):
                files[name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            else:
                raise ValueError(f"Expected a sealed directory containing regular files: {path}")
    dirs.sort()
    return dirs, files


def is_image_log(name):
    p = Path(name)
    return ((p.parts[:2] == ("policy", "visual") and p.suffix == ".json") or
            name == "policy/native_events.jsonl" or
            (p.parts[:2] == ("policy", "native_trace") and p.parent.name == "payloads" and p.suffix == ".json"))


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


@contextmanager
def image_sources(root, names):
    with ExitStack() as stack:
        sources = {}
        for name in names:
            p = Path(name)
            if p.parts[:2] == ("policy", "native_trace") and p.name == "payloads.sqlite3":
                db = stack.enter_context(readonly(root / name))
                for key, in db.execute("SELECT sha256 FROM images"):
                    sources[key] = db
        yield sources


@contextmanager
def staged_directory(source, destination):
    source = source.resolve(strict=True)
    destination = destination.absolute()
    if not source.is_dir() or destination.resolve().is_relative_to(source):
        raise ValueError("Destination must be outside the source directory")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bench-archive-", dir=destination.parent) as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        yield stage
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        stage.rename(destination)


def pack_log(path, name, archive, sources):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for seq, line in enumerate(stream):
            digest.update(line)
            parts = bytearray()
            refs = []
            end = 0
            for match in PNG.finditer(line):
                encoded = match[0]
                key = hashlib.sha256(encoded).hexdigest()
                if key not in sources:
                    try:
                        raw = base64.b64decode(encoded, validate=True)
                    except binascii.Error:
                        continue
                    if base64.b64encode(raw) != encoded:
                        continue
                    archive.execute("INSERT OR IGNORE INTO images VALUES (?, ?)", (key, raw))
                    sources[key] = archive
                parts.extend(line[end:match.start()])
                refs.append((len(parts), key))
                end = match.end()
            parts.extend(line[end:])
            archive.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                            (name, seq, zlib.compress(parts, 5), json.dumps(refs)))
    return digest.hexdigest()


def pack_run(source, destination):
    dirs, files = inventory(source)
    if not files:
        raise ValueError(f"No files to archive: {source}")
    with staged_directory(source, destination) as stage:
        raw = stage / "data"
        raw.mkdir()
        entries = {}
        with closing(sqlite3.connect(stage / "logs.sqlite3")) as db, image_sources(source, files) as sources:
            db.executescript("""
                CREATE TABLE images(sha256 TEXT PRIMARY KEY, content BLOB NOT NULL);
                CREATE TABLE chunks(name TEXT, seq INTEGER, content BLOB NOT NULL, refs TEXT NOT NULL,
                                    PRIMARY KEY(name, seq));
            """)
            for name, info in files.items():
                path = source / name
                if is_image_log(name):
                    digest = pack_log(path, name, db, sources)
                else:
                    out = raw / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, out)
                    digest = sha256(path)
                entries[name] = [info[2], digest]
            db.commit()
        manifest = dict(format=FORMAT, directories=dirs, files=entries, logs_sha256=sha256(stage / "logs.sqlite3"))
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        (stage / "manifest.sha256").write_text(sha256(stage / "manifest.json") + "\n")
        verify_run(stage)
        if inventory(source) != (dirs, files):
            raise RuntimeError(f"Source changed during packing: {source}")
    return len(entries)


def read_log(name, db, sources, output):
    digest = hashlib.sha256()
    size = 0

    def emit(data):
        nonlocal size
        digest.update(data)
        size += len(data)
        if output is not None:
            output.write(data)

    for seq, (stored_seq, compressed, refs) in enumerate(db.execute(
        "SELECT seq, content, refs FROM chunks WHERE name=? ORDER BY seq", (name,)
    )):
        if seq != stored_seq:
            raise ValueError(f"Missing log chunk: {name}")
        data = memoryview(zlib.decompress(compressed))
        start = 0
        for offset, key in json.loads(refs):
            if not start <= offset <= len(data):
                raise ValueError(f"Invalid image offset: {name}")
            emit(data[start:offset])
            row = sources.get(key, db).execute("SELECT content FROM images WHERE sha256=?", (key,)).fetchone()
            if row is None:
                raise ValueError(f"Missing image in {name}: {key}")
            emit(base64.b64encode(row[0]))
            start = offset
        emit(data[start:])
    return [size, digest.hexdigest()]


def verify_run(archive, output=None):
    # Read only regular files. Restore inside a newly created private staging directory.
    _, actual = inventory(archive)
    manifest_path = archive / "manifest.json"
    if sha256(manifest_path) != (archive / "manifest.sha256").read_text().strip():
        raise ValueError("Manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != FORMAT or sha256(archive / "logs.sqlite3") != manifest["logs_sha256"]:
        raise ValueError(f"Invalid archive or log database: {archive}")
    entries = manifest["files"]
    dirs = set(manifest["directories"])
    for name in [*dirs, *entries]:
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or not p.parts or p.as_posix() != name:
            raise ValueError(f"Unsafe manifest path: {name!r}")
        if p.parent != Path(".") and p.parent.as_posix() not in dirs:
            raise ValueError(f"Missing parent in manifest: {name}")
    if dirs.intersection(entries):
        raise ValueError("Conflicting directory and file names")
    raw_names = [name for name in entries if not is_image_log(name)]
    expected = {"manifest.json", "manifest.sha256", "logs.sqlite3", *("data/" + n for n in raw_names)}
    if expected != actual.keys():
        raise ValueError("Incomplete archive or unexpected files")
    raw = archive / "data"
    if output is not None:
        for name in sorted(dirs):
            (output / name).mkdir()
    with readonly(archive / "logs.sqlite3") as db, image_sources(raw, raw_names) as sources:
        for name, record in entries.items():
            target = output / name if output is not None else None
            if is_image_log(name):
                with ExitStack() as stack:
                    stream = stack.enter_context(target.open("xb")) if target else None
                    measured = read_log(name, db, sources, stream)
            else:
                path = raw / name
                if target:
                    shutil.copy2(path, target)
                    path = target
                measured = [path.stat().st_size, sha256(path)]
            if measured != record:
                raise ValueError(f"Size or SHA-256 mismatch: {name}")
    return len(entries)


def restore_run(archive, destination):
    with staged_directory(archive, destination) as stage:
        count = verify_run(archive, stage)
    return count
