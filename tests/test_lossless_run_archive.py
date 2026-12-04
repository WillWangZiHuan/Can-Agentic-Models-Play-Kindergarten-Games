import base64
import hashlib
import json
import sqlite3

import pytest

from scripts.archive_trace_payloads import archive_folder
from scripts.lossless_run_archive import pack_run, restore_run, verify_run


def test_archive_round_trip_existing_and_new_images(tmp_path):
    run, archive, restored = (tmp_path / n for n in ('run', 'archive', 'restored'))
    payloads = run / 'policy/native_trace/trace-1/payloads'
    payloads.mkdir(parents=True)
    def png(byte):
        return base64.b64encode(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + byte * 4000)
    known, new = png(b'x'), png(b'y')
    request = b'{"url":"data:image/png;base64,' + known + b'"}'
    for i in range(10):
        (payloads / f'{i}.json').write_bytes(request)
    archive_folder(payloads, True)
    visual = run / 'policy/visual/receipts'
    visual.mkdir(parents=True)
    (visual / '000.json').write_bytes(b'\n'.join((known, new, new)))
    (run / 'policy/native_events.jsonl').write_bytes(b'\x00@IMGSHA@\r\n' + new + b'!\xff')
    (run / 'native.tar.gz').write_bytes(b'opaque native bytes')
    (run / 'empty').mkdir()
    original = {p.relative_to(run): p.read_bytes() for p in run.rglob('*') if p.is_file()}
    assert pack_run(run, archive) == len(original)
    with sqlite3.connect(archive / 'logs.sqlite3') as db:
        assert db.execute('SELECT sha256 FROM images').fetchall() == [(hashlib.sha256(new).hexdigest(),)]
    assert restore_run(archive, restored) == len(original)
    assert (restored / 'empty').is_dir()
    assert all((restored / p).read_bytes() == data for p, data in original.items())
    with pytest.raises(FileExistsError):
        pack_run(run, archive)
    # Published archives must not rely on the source for referenced images.
    db_path = next((archive / 'data').rglob('payloads.sqlite3'))
    db_path.unlink()
    with pytest.raises(ValueError):
        restore_run(archive, tmp_path / 'broken')
    assert not (tmp_path / 'broken').exists()


def test_archive_rejects_changed_files_and_invalid_names(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'api.jsonl').write_bytes(b'')
    archive = tmp_path / 'archive'
    pack_run(run, archive)
    target = archive / 'data/api.jsonl'
    target.write_bytes(b'bad')
    with pytest.raises(ValueError, match='mismatch'):
        verify_run(archive)
    target.write_bytes(b'')
    manifest = archive / 'manifest.json'
    doc = json.loads(manifest.read_text())
    doc['directories'].append('../escape')
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='Manifest checksum'):
        verify_run(archive)
    (archive / 'manifest.sha256').write_text(hashlib.sha256(manifest.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='Unsafe'):
        restore_run(archive, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
