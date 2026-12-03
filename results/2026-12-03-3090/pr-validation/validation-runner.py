from pathlib import Path
import hashlib
import json
import os
import subprocess
import tarfile

tarpath = Path('/tmp/cachehorizon-pr-candidate-20261203.tar')
expected_sha = 'dbf7c93e7aef33b953797a8bfe331b609c440c780daa119b3a8d844558295541'
with tarpath.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected_sha
candidate = Path('/tmp/cachehorizon-pr-candidate-20261203')
candidate.mkdir(exist_ok=False)
with tarfile.open(tarpath) as archive:
    archive.extractall(candidate, filter='data')
output = Path('/tmp/cachehorizon-pr-validation-20261203')
output.mkdir(exist_ok=False)
hf = '/opt/cachehorizon/envs/hf/bin/python'
vllm = '/opt/cachehorizon/envs/vllm/bin/python'
models = '/root/rivermind-data/CacheHorizon/models'
env = {**os.environ, 'PYTHONPATH': str(candidate / 'src'), 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '2', 'PYTHONDONTWRITEBYTECODE': '1'}
summary = {'candidate_tree': '2e2acfd90c471aa16fe0c93b140b1042e768124f', 'candidate_tar_sha256': expected_sha, 'checks': {}}


def run(name, command, *, cwd=candidate, command_env=env):
    print(f'Starting {name}', flush=True)
    with (output / f'{name}.log').open('w') as log:
        result = subprocess.run(command, cwd=cwd, env=command_env, stdout=log, stderr=subprocess.STDOUT)
    summary['checks'][name] = {'returncode': result.returncode, 'command': command}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if result.returncode:
        print((output / f'{name}.log').read_text()[-8000:], flush=True)
        raise SystemExit(f'{name} failed: {result.returncode}')
    print(f'Passed {name}', flush=True)


run('archive-integrity', [hf, 'scripts/verify_3090_archive.py'])
run('model-integrity', [hf, 'scripts/prepare_3090_models.py', '--destination', models, '--verify-only'])
run('hf-pip-check', [hf, '-m', 'pip', 'check'])
run('vllm-pip-check', [vllm, '-m', 'pip', 'check'])
run('build-wheel', [hf, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation', '--wheel-dir', str(output / 'wheels'), str(candidate)])
wheel, = (output / 'wheels').glob('proj21-*.whl')
installed = output / 'installed'
run('install-wheel', [hf, '-m', 'pip', 'install', '--no-deps', '--no-compile', '--target', str(installed), str(wheel)])
installed_env = {**env, 'PYTHONPATH': str(installed)}
run('installed-hf-imports', [hf, '-c', 'import proj21_core, proj21_storage.aio, proj21_hf.single_gather; from pathlib import Path; assert Path(proj21_hf.single_gather.__file__).is_relative_to(Path(' + repr(str(installed)) + '))'], cwd=output, command_env=installed_env)
run('installed-vllm-imports', [vllm, '-c', 'import proj21_vllm.ssd, proj21_vllm.policy; from pathlib import Path; assert Path(proj21_vllm.ssd.__file__).is_relative_to(Path(' + repr(str(installed)) + '))'], cwd=output, command_env=installed_env)
run('hf-cuda-suite', ['flock', '/tmp/cachehorizon-project-gpu.lock', hf, '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.', '-v'])
run('vllm-suite', ['flock', '/tmp/cachehorizon-project-gpu.lock', vllm, '-m', 'unittest', 'discover', '-s', 'tests/integration/vllm', '-t', '.', '-v'])
run('no-torch-fallback', [hf, '-S', '-m', 'unittest', 'tests.unit.test_cpu_pool.Backends.test_auto_falls_back_without_torch'])
checkpoint = f'{models}/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca'
rows = []
for name, method, extra in [('native', 'native', []), ('B3', 'B3', []), ('B3-single-gather', 'B3', ['--single-gather'])]:
    result_path = output / f'checkpoint-{name}.json'
    command = ['flock', '/tmp/cachehorizon-project-gpu.lock', hf, 'scripts/b3_bench.py', 'point', '--method', method, '--model', 'qwen3-0.6b', '--checkpoint', checkpoint, '--revision', 'c1899de289a04d12100db370d81485cdf75e47ca', '--prompt-file', 'results/2026-12-03-3090/runtime/3090-4b/prompt-source.txt', '--prompt', '512', '--new', '8', '--chunk', '128', '--block-tokens', '256', '--dtype', 'bfloat16', '--sdpa-backend', 'efficient', '--budget-gib', '10', '--output', str(result_path), *extra]
    run(f'checkpoint-{name}', command)
    row = json.loads(result_path.read_text())
    assert row['outcome'] == 'ok' and len(row['runs']) == 1, row.get('error')
    rows.append(row)
assert len({r['runs'][0]['tokens_sha256'] for r in rows}) == 1
summary['checkpoint_smoke'] = {'outcomes': [r['outcome'] for r in rows], 'matching_output_sha256': rows[0]['runs'][0]['tokens_sha256'], 'prompt_tokens': 512, 'generated_tokens': 8, 'methods': ['native', 'B3', 'B3-single-gather']}
summary['all_passed'] = True
(output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2), flush=True)
