"""Compare generated public track files with the 0.4.3 release manifest."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track', nargs='?', type=Path,
                        default=ROOT/'content/tracks/wenyu_kart')
    parser.add_argument('--model-only', action='store_true',
                        help='verify the generated KN5 without companion files')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'PUBLIC_RELEASE.json').read_text(encoding='utf-8'))
    failed = 0
    checked = 0
    for name, expected in manifest['files'].items():
        relative = Path(name).relative_to('content/tracks/wenyu_kart')
        if args.model_only and relative.suffix.lower() != '.kn5':
            continue
        path = args.track/relative
        checked += 1
        if not path.is_file():
            print(f'MISSING {relative.as_posix()}')
            failed += 1
            continue
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        passed = path.stat().st_size == expected['bytes'] and actual == expected['sha256']
        print(f'{"PASS" if passed else "FAIL"} {relative.as_posix()} {actual}')
        failed += not passed
    print(f'{checked} files checked; {failed} mismatches')
    return int(bool(failed))

if __name__ == '__main__':
    raise SystemExit(main())
