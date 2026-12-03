"""Download or verify the exact public checkpoints recorded by the 3090 experiments."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


ARCHIVE = Path(__file__).resolve().parents[1] / 'results/2026-12-03-3090/runtime'
MODELS = {
    'qwen3-0.6b': ('Qwen3-0.6B', '3090-baseline/model/checkpoint-manifest.json'),
    'qwen3-4b-2507': ('Qwen3-4B-Instruct-2507', '3090-4b/checkpoint-manifest.json'),
    'gpt-neo-125m': ('gpt-neo-125m', '3090-window/model-manifest.json'),
}


def valid(path, expected_size, expected_sha):
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == expected_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--model', choices=tuple(MODELS), action='append', help='repeat to select models; default: all three')
    parser.add_argument('--verify-only', action='store_true', help='check existing files without network access')
    args = parser.parse_args()
    for key in args.model or MODELS:
        folder, manifest_path = MODELS[key]
        manifest = json.loads((ARCHIVE / manifest_path).read_text(encoding='utf-8'))
        model_id = manifest.get('model') or manifest['id']
        revision = manifest['revision']
        destination = args.destination / folder / revision
        for item in manifest['files']:
            relative = Path(item.get('path') or item['file'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Invalid model path: {relative}')
            path = destination / relative
            size = item.get('size', item.get('bytes'))
            sha = item.get('verified_sha256') or item['sha256']
            if valid(path, size, sha):
                continue
            if args.verify_only:
                raise ValueError(f'Missing or mismatched model file: {path}')
            path.parent.mkdir(parents=True, exist_ok=True)
            official = f'https://huggingface.co/{model_id}/resolve/{revision}/{quote(relative.as_posix())}'
            urls = list(dict.fromkeys(filter(None, (official, item.get('source'), item.get('transport')))))
            temp = path.with_name(path.name + '.partial')
            for url in urls:
                try:
                    print(f'Downloading {model_id}@{revision}: {relative}', flush=True)
                    with urlopen(url, timeout=120) as source, temp.open('wb') as output:
                        while block := source.read(4 << 20):
                            output.write(block)
                    if not valid(temp, size, sha):
                        raise ValueError('Downloaded bytes disagree with the archived model manifest')
                    temp.replace(path)
                    break
                except (OSError, ValueError) as error:
                    print(f'{url}: {error}', flush=True)
            else:
                raise RuntimeError(f'Could not download and verify {path}')
        print(f'Verified {model_id}@{revision}: {destination}', flush=True)


if __name__ == '__main__':
    main()
