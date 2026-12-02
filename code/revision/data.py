"""Independent source-row sampling; no outcome-dependent Criteo subsampling."""
import argparse
from pathlib import Path
import sys
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import ROOT, DATA, OUTPUT, config, freeze, save_json, sha256

sys.path.insert(0, str(ROOT / 'code/data'))
from load_hillstrom import load_hillstrom

CRITEO_URLS = [
    'https://go.criteo.net/criteo-research-uplift-v2.1.csv.gz',
    'https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz',
]
FEATURES = ['recency', 'history', 'mens', 'womens', 'newbie', 'zip_code', 'channel']


def load(dataset):
    if dataset == 'hillstrom':
        d = load_hillstrom(DATA / 'raw/hillstrom').copy()
        d['source_row'] = d.index
        d['action'] = d.treatment.map({'No E-Mail': 0, 'Mens E-Mail': 1, 'Womens E-Mail': 2})
        return d
    if dataset == 'criteo':
        path = DATA / 'criteo_sample.csv.gz'
        if not path.exists():
            raise FileNotFoundError('Run data.py --prepare-criteo first; no substitute data will be used.')
        return pd.read_csv(path).assign(action=lambda x: x.treatment.astype(int))
    raise ValueError(dataset)


def prepare_criteo():
    cfg = freeze()
    DATA.mkdir(parents=True, exist_ok=True)
    raw = DATA / 'raw/criteo-uplift-v2.1.csv.gz'
    raw.parent.mkdir(parents=True, exist_ok=True)
    used = None
    errors = []
    if not raw.exists():
        for url in CRITEO_URLS:
            try:
                with urllib.request.urlopen(url, timeout=60) as response, open(raw.with_suffix('.part'), 'wb') as target:
                    while block := response.read(1024 * 1024):
                        target.write(block)
                raw.with_suffix('.part').replace(raw)
                used = url
                break
            except Exception as exc:
                errors.append(f'{url}: {exc}')
        if not raw.exists():
            raise RuntimeError('Corrected publisher dataset unavailable. ' + '; '.join(errors))
    rng = np.random.default_rng(cfg['criteo_sample_seed'])
    rows = np.sort(rng.choice(cfg['criteo_expected_rows'], cfg['criteo_sample_size'], replace=False))
    parts, start = [], 0
    for chunk in pd.read_csv(raw, chunksize=250000):
        end = start + len(chunk)
        chosen = rows[(rows >= start) & (rows < end)]
        if len(chosen):
            part = chunk.iloc[chosen - start].copy()
            part['source_row'] = chosen
            parts.append(part)
        start = end
    if start != cfg['criteo_expected_rows']:
        raise ValueError(f'Expected corrected-release row count; received {start}.')
    frame = pd.concat(parts, ignore_index=True)
    assert len(frame) == cfg['criteo_sample_size']
    frame.to_csv(DATA / 'criteo_sample.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame({'source_row': rows}).to_csv(DATA / 'criteo_sample_rows.csv.gz', index=False,
                                            compression={'method': 'gzip', 'mtime': 0})
    save_json(DATA / 'criteo_source.json', dict(
        publisher='Criteo AI Lab', release='corrected v2.1', source_url=used,
        raw_sha256=sha256(raw), raw_rows=start, sampled_rows=len(frame),
        seed=cfg['criteo_sample_seed'], features=[c for c in frame if c.startswith('f')],
        excluded_post_treatment=['exposure', 'visit', 'conversion', 'treatment'],
        license='CC BY-NC-SA 4.0',
        caveat='Publisher privacy subsampling prevents recovering original campaign incrementality. Binary benchmark only.',
    ))
    print('Prepared corrected Criteo sample:', frame.shape, flush=True)


def split(frame, seed):
    # Treatment-only strata avoid fixing visit/purchase totals in evaluation.
    train, test = train_test_split(np.arange(len(frame)), test_size=config()['evaluation_fraction'],
                                  random_state=seed, stratify=frame.action)
    return np.sort(train), np.sort(test)


def capped_training(frame, indices, seed):
    cap = config()['training_cap']
    if len(indices) <= cap:
        return indices
    selected, _ = train_test_split(indices, train_size=cap, random_state=seed,
                                   stratify=frame.iloc[indices].action)
    return np.sort(selected)


def prepare_splits(dataset):
    frame = load(dataset)
    rows = []
    for seed in config()['split_seeds']:
        dev, ev = split(frame, seed)
        fit = capped_training(frame, dev, seed)
        roles = np.full(len(frame), 'development_unused', dtype=object)
        roles[fit], roles[ev] = 'training', 'evaluation'
        rows.append(pd.DataFrame({'source_row': frame.source_row, 'split_seed': seed, 'role': roles}))
    dest = OUTPUT / dataset
    dest.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(dest / 'split_assignments.csv.gz', index=False,
                          compression={'method': 'gzip', 'mtime': 0})
    summary = frame.groupby('action').agg(n=('visit', 'size'), visits=('visit', 'sum'),
                                          conversions=('conversion', 'sum')).reset_index()
    summary.to_csv(dest / 'data_summary.csv', index=False)
    print(dataset, summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare-criteo', action='store_true')
    p.add_argument('--dataset', choices=['hillstrom', 'criteo'], default='hillstrom')
    a = p.parse_args()
    freeze()
    if a.prepare_criteo:
        prepare_criteo()
    prepare_splits(a.dataset)
