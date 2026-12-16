"""Build a portable submission from explicit sources, never the author's .env or venv."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def json_write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def copy_tree(source,target):
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store','.pytest_cache'),symlinks=False)

def inventory(stage):
    files=[]
    for path in sorted(stage.rglob('*')):
        rel=path.relative_to(stage)
        if not path.is_file() or rel.parts[0] in {'.venv','outputs','.pytest_cache','.ruff_cache'} or '__pycache__' in rel.parts or any(p.endswith('.egg-info') for p in rel.parts):continue
        if str(rel) in {'submission_manifest.json','.env'}:continue
        if path.is_symlink():raise ValueError('Package symlink: '+str(rel))
        files.append({'path':rel.as_posix(),'bytes':path.stat().st_size,'sha256':digest(path)})
    old=json.loads((stage/'submission_manifest.json').read_text()) if (stage/'submission_manifest.json').exists() else {}
    old.update(schema='trialign-submission-1',files=files,mutable_files=[],mutable_prefixes=['runs/'],credentials_included=False)
    json_write(stage/'submission_manifest.json',old)

def zip_stage(stage,output):
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for path in sorted(stage.rglob('*')):
            rel=path.relative_to(stage)
            if not path.is_file() or rel.parts[0] in {'.venv','outputs','.pytest_cache','.ruff_cache'} or '__pycache__' in rel.parts or any(p.endswith('.egg-info') for p in rel.parts):continue
            if path.name=='.env':continue
            z.write(path,Path('trialign_submission')/rel)
    print('Zip:',output,'bytes:',output.stat().st_size,flush=True)

def trim_submission(stage):
    """Keep rubric deliverables and their actual runtime/provenance dependencies."""
    remove = [
        'tests', 'submission_validation', 'PACKAGE_TEST_RESULTS.json', 'app', '.gitignore',
        'evaluation/manual_review.json', 'evaluation/test_deferred_cases.json',
        'examples/EXPECTED_RESULTS.json', 'examples/tools_only_result.json', 'runs',
        'docs/report/final_report.tex', 'docs/report/neurips_2025.sty', 'docs/report/figures',
        'docs/report/evidence_manifest.json', 'docs/report/results/software_tests.xml',
        'docs/report/results/importance_test_plan.json',
        'docs/logging/importance_ai_pilot_2026-12-02/validation_predictions.csv',
        'docs/logging/importance_mpnet_finetuned_2026-12-02/fit.json',
        'data/archive/extractions',
    ]
    for relative in remove:
        path = stage / relative
        if path.is_dir(): shutil.rmtree(path)
        elif path.exists(): path.unlink()
    for directory, keep in [
        ('scripts', {'trialign.py', 'fine_tune_importance_pilot.py'}),
        ('configs', {'default.yaml', 'evaluation_policy_v1.json', 'family_audit_decisions_v1.json',
                     'retrieval_relevance_v1.json', 'runtime_harness.json', 'importance_mpnet_finetune.yaml',
                     'annotation_approval.json'}),
        ('data/current/support/family_audit_v1', {'family_mapping.json', 'trial_inventory.json'}),
    ]:
        for path in (stage / directory).iterdir():
            if path.name not in keep:
                if path.is_dir(): shutil.rmtree(path)
                else: path.unlink()
    # These two historical manifests are hashed by the frozen partition loader.
    archive = stage / 'data/archive/pair_pilot_v1'
    for path in sorted(archive.rglob('*'), reverse=True):
        if path.is_file() and path.relative_to(archive).as_posix() not in {'manifest.json', 'release_v1/manifest.json'}:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()): path.rmdir()
    reviews = stage / 'data/current/reviews'
    reviews.mkdir(parents=True, exist_ok=True)
    for path in reviews.iterdir():
        if path.name != 'pair_relationship_review.xlsx':
            if path.is_dir(): shutil.rmtree(path)
            else: path.unlink()
    shutil.copy2(ROOT / 'data/current/reviews/pair_relationship_review.xlsx', reviews / 'pair_relationship_review.xlsx')
    shutil.copy2(ROOT / 'configs/annotation_approval.json', stage / 'configs/annotation_approval.json')
    # Preserve only the exact contract excerpt required by frozen provenance checks.
    technical = stage / 'docs/notes/trialign_technical.tex'
    text = technical.read_text()
    start = text.index(r'\section{Retrieval relevance contract 1.0}')
    end = text.index('\n\\section{', start + 1)
    technical.write_text('% Submission excerpt: frozen contract used by partition verification.\n'
                         + text[start:end] + '\n\\section{End of frozen contract}\n')
    support = ROOT / 'scripts/submission_support'
    for name in ['submission.py', 'verify_submission.py', 'reproduce_evaluation.py', 'README.md']:
        shutil.copy2(support / name, stage / name)
    shutil.copy2(support / 'requirements.txt', stage / 'requirements.txt')
    extra = stage / 'requirements-submission.txt'
    if extra.exists(): extra.unlink()
    tested = stage / 'requirements-tested.txt'
    if tested.exists():
        lines = [line for line in tested.read_text().splitlines()
                 if not line.lower().startswith(('pytest', 'iniconfig', 'pluggy'))]
        (stage / 'requirements-lock.txt').write_text('\n'.join(lines) + '\n')
        tested.unlink()
    data_manifest = stage / 'data_manifest.json'
    data = json.loads(data_manifest.read_text())
    data['importance_evaluation'].pop('human_review_form', None)
    data['importance_evaluation']['reference_status'] = 'Human-approved non-expert references; owner confirmation 2026-12-16 after original evaluation'
    data['pair_development']['human_approval_status'] = 'Human-approved; historical per-row proposal/review fields preserved'
    data.pop('assignment_requirement_gap', None)
    data['human_approval_record'] = 'configs/annotation_approval.json'
    data['human_approval_limitation'] = 'Owner confirmation is recorded; independent expert adjudication and blinded external evaluation are not claimed.'
    json_write(data_manifest, data)
    for name in ['importance_test.jsonl', 'importance_validation.jsonl', 'pair_development.jsonl']:
        path = stage / 'evaluation' / name
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.setdefault('historical_review_status', row['review_status'])
            row['review_status'] = 'human_approved_owner_confirmed'
            row['approval_record'] = 'configs/annotation_approval.json'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    for name in ['final_report.pdf', 'case_results.html']:
        shutil.copy2(ROOT / 'docs/report' / name, stage / 'docs/report' / name)
    for name in ['importance_case_results.json', 'importance_test.json', 'importance_validation.json', 'summary_metrics.json']:
        shutil.copy2(ROOT / 'docs/report/results' / name, stage / 'docs/report/results' / name)
    notices = stage / 'THIRD_PARTY_NOTICES.txt'
    notices.write_text('\n'.join(line for line in notices.read_text().splitlines()
                                if not line.startswith('NeurIPS 2025 style:')) + '\n')

def build(stage,archive,license_file):
    if stage.exists():raise ValueError('Use a new staging directory to avoid overwriting tests.')
    stage.mkdir(parents=True)
    for name in ['src','tests','configs','data']:
        copy_tree(ROOT/name,stage/name)
    (stage/'scripts').mkdir()
    for path in (ROOT/'scripts').glob('*.py'):
        if path.name!='build_submission.py':shutil.copy2(path,stage/'scripts'/path.name)
    copy_tree(ROOT/'app',stage/'app')
    for name in ['LICENSE','pyproject.toml','requirements.txt','.gitignore']:
        shutil.copy2(ROOT/name,stage/name)
    support=ROOT/'scripts/submission_support'
    for name in ['submission.py','reproduce_evaluation.py','verify_submission.py','README.md']:
        shutil.copy2(support/name,stage/name)
    shutil.copy2(support/'requirements.txt',stage/'requirements-submission.txt')
    (stage/'.env.example').write_text('OPENAI_API_KEY=\nOPENAI_MODEL=gpt-4o-mini\nTRIALIGN_CONFIG=configs/default.yaml\nTRIALIGN_IMPORTANCE_MODEL_PATH=docs/logging/importance_mpnet_finetuned_2026-12-02/model\n# Optional model overrides:\n# TRIALIGN_JUDGE_MODEL=\n# TRIALIGN_CRITIC_MODEL=\n')
    copy_tree(ROOT/'docs/report',stage/'docs/report')
    (stage/'docs/notes').mkdir(parents=True)
    shutil.copy2(ROOT/'docs/notes/trialign_technical.tex',stage/'docs/notes/trialign_technical.tex')
    old=archive/'docs/logging/importance_ai_pilot_2026-12-02'
    modern=archive/'docs/logging/importance_mpnet_finetuned_2026-12-02'
    for source,names in [(old,['fit.json','training_workbook_snapshot.xlsx','validation_predictions.csv','runtime_model']),
                         (modern,['fit.json','model'])]:
        dest=stage/'docs/logging'/source.name;dest.mkdir(parents=True)
        for name in names:
            p=source/name
            if p.is_dir():copy_tree(p,dest/name)
            else:shutil.copy2(p,dest/name)
    reviews=stage/'data/current/reviews'
    src_review=archive/'data/current/reviews/criterion_importance_review.xlsx'
    if src_review.exists():shutil.copy2(src_review,reviews/src_review.name)
    # Pin the general MPNet in the cache layout expected by unmodified runtime code.
    model_dir='models--sentence-transformers--all-mpnet-base-v2'
    revision='e8c3b32edf5434bc2275fc9bab85f82640a19130'
    source=archive/'artifacts/model_cache/huggingface/hub'/model_dir/'snapshots'/revision
    dest=stage/'artifacts/model_cache/huggingface/hub'/model_dir/'snapshots'/revision
    dest.parent.mkdir(parents=True);copy_tree(source,dest)
    notices=stage/'licenses';notices.mkdir()
    shutil.copy2(license_file,notices/'Apache-2.0.txt')
    (stage/'THIRD_PARTY_NOTICES.txt').write_text('Project code: MIT (LICENSE).\nMPNet: sentence-transformers/all-mpnet-base-v2, Apache-2.0; model card retained with snapshot.\nPinned revision: '+revision+'\nFine-tuned importance encoder derives from that base; original artifact provenance retained.\nApache-2.0 full text: licenses/Apache-2.0.txt.\nBioLORD and BioBERT weights are not redistributed here; archived outputs and source/model links are included. Review upstream terms before acquiring optional weights.\nNeurIPS 2025 style: original source attribution retained in docs/report/neurips_2025.sty.\nClinicalTrials.gov evidence: source URLs and registry snapshots retained in data/current/support.\n')
    # Generate portable labeled inputs using actual runtime context, not author-specific paths.
    sys.path.insert(0,str(ROOT/'src'))
    from trialign.data.importance_review import load_context
    context=load_context(ROOT);records={r.criterion_id:r for r in context['records']}
    refs=json.loads((ROOT/'docs/report/results/importance_case_results.json').read_text())['validation_and_test']
    evaluation=stage/'evaluation';evaluation.mkdir()
    for split in ['test','validation']:
        rows=[]
        for r in refs:
            if r['split']!=split:continue
            record=records[r['criterion_id']]
            rows.append({'criterion_id':r['criterion_id'],'trial_id':r['trial_id'],'split':split,'criterion':record.model_dump(mode='json'),'trial_title':context['titles'].get(r['trial_id'],r['trial_id']),'reference_answer':r['importance'],'reference_scale':'importance 0–1','review_status':'provisional_non_expert_reference_no_formal_human_approval','saved_predictions':r['predictions'],'supporting_evidence':{'quote':record.source,'parent_statement':record.parent_statement,'governing_context':getattr(record,'governing_context',None),'source_uri':record.source_uri,'source_version':record.source_version}})
        (evaluation/f'importance_{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))
        if split=='test':
            json_write(evaluation/'manual_review.json',{'status':'human_review_required','instructions':'Review source/context independently. Populate actual human identity, date, decision, evidence and reference. Changes define a separate reference version; they do not retroactively validate original reported metrics.','cases':[{'criterion_id':r['criterion_id'],'trial_id':r['trial_id'],'provisional_reference':r['reference_answer'],'human_decision':None,'human_reviewer':None,'human_review_date':None,'human_reference':None,'human_evidence':None,'human_rationale':None} for r in rows]})
    shutil.copy2(ROOT/'docs/report/results/test_deferred_cases.json',evaluation/'test_deferred_cases.json')
    from openpyxl import load_workbook
    wb=load_workbook(ROOT/'data/current/reviews/pair_relationship_review.xlsx',read_only=True,data_only=True)
    sheet=wb['Label pairs'];headers=list(sheet.iter_rows(min_row=5,max_row=5,values_only=True))[0]
    pairs=[]
    for row in sheet.iter_rows(min_row=6,values_only=True):
        obj=dict(zip(headers,row))
        if obj.get('Pair ID'):
            pairs.append({'pair_id':obj['Pair ID'],'split':obj['Partition'],'review_status':'human_review_pending','original_record':obj})
    wb.close()
    (evaluation/'pair_development.jsonl').write_text(''.join(json.dumps(r,default=str,ensure_ascii=False)+'\n' for r in pairs))
    demo_path=archive/'docs/logging/importance_mpnet_finetuned_2026-12-02/evaluation/normalized_weight_comparison.json'
    demo=json.loads(demo_path.read_text());demo['note']='Submission example — normalized comparison';demo['owner_pid']=None
    examples=stage/'examples';examples.mkdir();json_write(examples/'saved_comparison.json',demo)
    (stage/'runs').mkdir();json_write(stage/'runs/run_submission_example.json',demo)
    (examples/'demo_criteria.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for side in ['a','b'] for r in demo['criteria_'+side]))
    json_write(examples/'EXPECTED_RESULTS.json',{'saved_score':11.201628586893484,'candidate_pairs':12,'unmatched_records':179,'test_trial_macro_mae_points':{'Constant':11.09348186827889,'TF-IDF + ridge':10.229913318470703,'Frozen MPNet + ridge':10.775931299882345,'Fine-tuned MPNet':9.57220012472331},'fresh_tools_only':'Contextual cases remain unresolved; do not expect saved LLM evidence without an API provider.'})
    json_write(stage/'data_manifest.json',{'schema':'trialign-submission-data-1','corpus':{'path':'data/current/corpus/trial100_v1.parquet','sha256':digest(stage/'data/current/corpus/trial100_v1.parquet'),'criteria':3537,'trials':100,'review_authority':'Frozen manifest records project-owner manual extraction validation','sources':'data/current/support/family_audit_v1/trial_inventory.json','registry_url_template':'https://clinicaltrials.gov/api/v2/studies/{nct_id}'},'partitions':{'path':'data/current/support/partitions_v1/partitions.json','train_trials':68,'validation_trials':15,'test_trials':15,'quarantine_trials':2},'importance_evaluation':{'test_cases':405,'validation_cases':347,'missing_test_targets':46,'reference_status':'AI-proposed non-expertly reviewed values; no formal human approvals in fitting snapshot','human_review_form':'evaluation/manual_review.json','source_snapshot':'docs/logging/importance_ai_pilot_2026-12-02/training_workbook_snapshot.xlsx'},'pair_development':{'cases':len(pairs),'partition_counts':dict(Counter(p['split'] for p in pairs)),'human_approval_status':'pending; Codex-generated review fields retained'},'assignment_requirement_gap':'An independently manually reviewed evaluation set has not been evidenced in the supplied artifacts. Do not mark this requirement complete until actual human review is provided.'})
    inventory(stage)
    print('Staged self-contained package:',stage,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--archive',type=Path,default=ROOT.parent/'trialign-archive-2026-12-08')
    p.add_argument('--apache-license',type=Path)
    p.add_argument('--zip-only',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'trialign_submission.zip')
    args=p.parse_args()
    if not args.zip_only:
        if not args.apache_license or not args.apache_license.is_file():p.error('Provide the full upstream Apache-2.0 license text.')
        build(args.stage,args.archive,args.apache_license)
    trim_submission(args.stage)
    inventory(args.stage)
    zip_stage(args.stage,args.output)

if __name__=='__main__':main()
