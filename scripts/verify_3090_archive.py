"""Verify the byte count and SHA-256 of every archived RTX 3090 experiment file."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / 'results/2026-12-03-3090'
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8'))
    total = 0
    for item in manifest['files']:
        path = root / item['path']
        digest = hashlib.sha256()
        size = 0
        with path.open('rb') as stream:
            while block := stream.read(4 << 20):
                digest.update(block)
                size += len(block)
        if size != item['bytes'] or digest.hexdigest() != item['sha256']:
            raise ValueError(f'Archive integrity mismatch: {item["path"]}')
        total += size
    print(f'Verified {len(manifest["files"])} files, {total} bytes')


if __name__ == '__main__':
    main()
