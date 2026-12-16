"""Validate a submission without reading secrets or accessing external services."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): digest.update(chunk)
    return digest.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    manifest=json.loads((ROOT/'submission_manifest.json').read_text())
    failures=[]
    for item in manifest['files']:
        path=(ROOT/item['path']).resolve()
        if any(item['path'].startswith(prefix) for prefix in manifest.get('mutable_prefixes', [])): continue
        if not path.is_relative_to(ROOT) or not path.is_file(): failures.append(item['path']+': missing/invalid')
        elif sha(path)!=item['sha256'] and item['path'] not in manifest.get('mutable_files',[]): failures.append(item['path']+': checksum mismatch')
    cases=[json.loads(line) for line in (ROOT/'evaluation/importance_test.jsonl').read_text().splitlines()]
    assert len(cases)==405 and len({r['criterion_id'] for r in cases})==405
    assert len({r['trial_id'] for r in cases})==15
    print(f'Inventory: {len(manifest["files"])} files; checksum failures: {len(failures)}.')
    print('Evaluation: 405 scored test criteria / 15 trials; 46 separately enumerated missing targets.')
    approval=json.loads((ROOT/'configs/annotation_approval.json').read_text())
    assert {r['dataset'] for r in approval['files']}=={'pair_labels','importance_labels'}
    for record in approval['files']:
        path=(ROOT/record['path']).resolve()
        assert path.is_relative_to(ROOT) and record['approval_status']=='human_approved'
        if not path.is_file() or sha(path)!=record['sha256']:
            failures.append(record['path']+': human-approval checksum mismatch')
    print('Human approval: owner confirmation recorded for both exact workbook hashes; expert clinical validation is not claimed.')
    if failures:
        print('\n'.join(failures));return 1
    from trialign.data.importance_review import load_context
    context=load_context(ROOT)
    fit=json.loads((ROOT/'docs/logging/importance_ai_pilot_2026-12-02/fit.json').read_text())
    if context['provenance'] != fit['provenance']:
        print('Source/context/partition provenance differs from the fitting snapshot.');return 1
    from trialign.models.importance import read_importance_manifest
    read_importance_manifest(ROOT/'docs/logging/importance_mpnet_finetuned_2026-12-02/model')
    print('Frozen corpus, context, partitions and trained-model manifest verified. No API calls.')
    return 0

if __name__=='__main__': raise SystemExit(main())
