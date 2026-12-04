"""Download only the pinned dual-X5 scene assets and verify every byte."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import ssl
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry['size']:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == entry['sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify without downloading or changing files')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'configs/assets.json').read_text())
    failures = []
    if not args.check:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    for entry in manifest['files']:
        target = (ROOT/entry['path']).resolve()
        if not any(target.is_relative_to((ROOT/part).resolve()) for part in ('foundation/RoboDojo/Assets', 'configs/asset-notices')):
            raise ValueError('Asset destination is outside Assets: '+entry['path'])
        if matches(target, entry):
            continue
        if args.check:
            failures.append(entry['path'])
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print('Downloading '+entry['dataset_path'], flush=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                with urllib.request.urlopen(entry['url'], timeout=120, context=context) as response:
                    while chunk := response.read(1024*1024):
                        output.write(chunk)
            if not matches(temporary, entry):
                raise ValueError('Asset hash mismatch: '+entry['path'])
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if not args.check:
        runtime = ROOT/'foundation/RoboDojo'
        subprocess.run([sys.executable, 'utils/update_embodiment_config_path.py'], cwd=runtime, check=True)
    print(json.dumps({'checked': len(manifest['files']), 'passed': not failures,
                      'missing_or_changed': failures}, ensure_ascii=False))
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
