"""Portable submission entry point; bootstrap uses only Python's standard library."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / '.venv'
PYTHON = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
MODEL = ROOT / 'docs/logging/importance_mpnet_finetuned_2026-12-02/model'

def supported_python(path):
    try:
        result = subprocess.run([str(path), '-c',
                                 'import json,sys; print(json.dumps(list(sys.version_info[:2])))'],
                                capture_output=True, text=True, timeout=10)
        version = tuple(json.loads(result.stdout))
        return result.returncode == 0 and (3, 11) <= version < (3, 14)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False

def find_python():
    candidates = [PYTHON]
    for version in ['3.12', '3.13', '3.11']:
        candidates.append(shutil.which('python' + version))
        if os.name != 'nt':
            candidates.extend([Path('/opt/homebrew/bin/python' + version),
                               Path('/usr/local/bin/python' + version),
                               Path('/Library/Frameworks/Python.framework/Versions') / version / 'bin' / ('python' + version)])
    for candidate in candidates:
        if candidate and supported_python(candidate):
            return str(candidate)
    return None

def local_env():
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env.pop('HF_HUB_CACHE', None)
    env.pop('TRANSFORMERS_CACHE', None)
    env['HF_HOME'] = str(ROOT / 'artifacts/model_cache/huggingface')
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    # Keep local model inference responsive on ordinary laptops.
    env.setdefault('OMP_NUM_THREADS', '4')
    env.setdefault('MKL_NUM_THREADS', '4')
    env.pop('TRIALIGN_IMPORTANCE_MODEL_PATH', None)
    env.pop('TRIALIGN_ENV_FILE', None)
    env.setdefault('OPENAI_MODEL', 'gpt-4o-mini')
    return env

def execute(args, *, isolated=True):
    return subprocess.call([str(PYTHON), *args], cwd=ROOT,
                           env=local_env() if isolated else os.environ.copy())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    setup = sub.add_parser('setup', help='Create .venv and install packages; internet required once.')
    setup.add_argument('--requirements', default='requirements.txt')
    setup.add_argument('--python', help='Explicit path to Python 3.11, 3.12 or 3.13.')
    serve = sub.add_parser('serve', help='Start the local dashboard with bundled importance weights.')
    serve.add_argument('--port', type=int, default=8766)
    rep = sub.add_parser('evaluate', help='Replay saved results or recompute predictions locally.')
    rep.add_argument('--mode', choices=['replay', 'inference'], default='replay')
    rep.add_argument('--split', choices=['test', 'validation'], default='test')
    rep.add_argument('--limit', type=int, help='Smoke-test first N rows; not a full evaluation.')
    sub.add_parser('verify', help='Verify inventory, data and model checksums.')
    sub.add_parser('test', help='Check all reported test metrics and saved score accounting offline.')
    args = parser.parse_args()
    if args.command == 'setup':
        if args.python or not (3, 11) <= sys.version_info[:2] < (3, 14):
            compatible = args.python or find_python()
            if not compatible or not supported_python(compatible):
                parser.error('Current interpreter is Python ' + sys.version.split()[0]
                             + '. No compatible Python was found. Install Python 3.12, then run '
                             + '`python3.12 submission.py setup`, or pass `setup --python /path/to/python3.12`.')
            print('Using compatible Python: ' + compatible, flush=True)
            return subprocess.call([compatible, str(Path(__file__).resolve()), 'setup',
                                    '--requirements', args.requirements], cwd=ROOT)
        requirements = (ROOT / args.requirements).resolve()
        if not requirements.is_relative_to(ROOT) or not requirements.is_file():
            parser.error('Requirements must be a supplied package-local file.')
        if PYTHON.exists() and not supported_python(PYTHON):
            parser.error('The existing .venv uses an unsupported interpreter. Rename that .venv '
                         'and rerun setup to create a compatible environment.')
        if not PYTHON.exists():
            print('Creating a new isolated virtual environment...', flush=True)
            venv.EnvBuilder(with_pip=True).create(ENV)
        rc = execute(['-m', 'pip', 'install', '-r', str(requirements)], isolated=False)
        if rc: return rc
        # Avoid installing unrelated optional packages or a second dependency set.
        rc = execute(['-m', 'pip', 'install', '--no-deps', '-e', '.'], isolated=False)
        if rc: return rc
        print('Setup complete. Next: python submission.py verify', flush=True)
        return 0
    if not PYTHON.exists():
        parser.error('Run python submission.py setup first; no pre-existing environment is needed.')
    if args.command == 'serve':
        # Initialize the example once, without shipping a second copy of its evidence.
        runs = ROOT / 'runs'
        if not runs.exists():
            runs.mkdir()
            shutil.copyfile(ROOT / 'examples/saved_comparison.json', runs / 'run_submission_example.json')
        print(f'Open http://127.0.0.1:{args.port}; stop with Ctrl+C in this terminal.', flush=True)
        command = ['scripts/trialign.py', 'serve', '--port', str(args.port),
                   '--importance-pilot', str(MODEL)]
    elif args.command == 'evaluate':
        command = ['reproduce_evaluation.py', '--mode', args.mode, '--split', args.split]
        if args.limit is not None: command += ['--limit', str(args.limit)]
    elif args.command == 'verify':
        command = ['verify_submission.py']
    else:
        command = ['reproduce_evaluation.py', '--mode', 'replay', '--split', 'test']
    try:
        return execute(command)
    except KeyboardInterrupt:
        return 130

if __name__ == '__main__':
    raise SystemExit(main())
