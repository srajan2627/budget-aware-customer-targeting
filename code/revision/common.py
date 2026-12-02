"""Shared reproducibility utilities, with no writes to historical outputs."""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/revision.json'
OUTPUT = ROOT / 'results/revision'
DATA = ROOT / 'datasets/revision'


def config():
    return json.loads(CONFIG.read_text())


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format='%.12g')


def derived_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'little')


def freeze():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frozen = OUTPUT / 'frozen_protocol.json'
    cfg = config()
    if frozen.exists() and json.loads(frozen.read_text()) != cfg:
        raise RuntimeError('Protocol changed: use a new results directory/version, not existing results.')
    save_json(frozen, cfg)
    return cfg


def manifest():
    import importlib.metadata as md
    versions = {name: md.version(name) for name in
                ['numpy', 'pandas', 'scipy', 'scikit-learn', 'econml', 'scikit-uplift', 'matplotlib']}
    paths = list((ROOT / 'code/revision').glob('*.py')) + [CONFIG]
    paths += [ROOT/'README_REVISION.md', ROOT/'requirements-revision.txt',
              ROOT/'tests/test_revision.py', ROOT/'notebooks/Final_Revision_Walkthrough.ipynb']
    paths += list((ROOT/'docs/research').glob('revision_*.md'))
    paths += [ROOT/'docs/research/feedback_response.md']
    paths = [p for p in paths if p.is_file()]
    paths += [p for p in OUTPUT.rglob('*') if p.is_file() and p.name != 'manifest.json']
    paths += [p for p in DATA.glob('*') if p.is_file() and not p.name.startswith('.')]
    save_json(OUTPUT / 'manifest.json', dict(
        baseline_commit=config()['baseline_commit'], python=platform.python_version(),
        versions=versions,
        files={str(p.relative_to(ROOT)): dict(sha256=sha256(p), bytes=p.stat().st_size)
               for p in sorted(paths)},
    ))
