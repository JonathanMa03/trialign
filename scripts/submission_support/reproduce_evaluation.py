"""Replay saved results or regenerate local model predictions; never fit on test labels."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(ROOT/'artifacts/model_cache/huggingface')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
sys.path.insert(0,str(ROOT/'src'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['replay','inference'],default='replay')
    parser.add_argument('--split',choices=['test','validation'],default='test')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.limit is not None and args.limit<1:parser.error('--limit must be positive')
    import numpy as np
    from scipy.stats import spearmanr
    from trialign.runtime.scoring import trial_score
    rows=[json.loads(line) for line in (ROOT/f'evaluation/importance_{args.split}.jsonl').read_text().splitlines()]
    if args.limit: rows=rows[:args.limit]
    models=['Constant','TF-IDF + ridge','Frozen MPNet + ridge','Fine-tuned MPNet']
    expected={m:[r['saved_predictions'][m] for r in rows] for m in models}
    values={m:list(v) for m,v in expected.items()}
    timing={};started=time.monotonic()
    if args.mode=='inference':
        import torch
        torch.set_num_threads(4)
        from trialign.data.importance_review import load_context
        from trialign.models.pilot_importance import PilotImportancePredictor,FineTunedImportancePredictor
        from trialign.schemas import CriterionRecord
        context=load_context(ROOT)
        old=PilotImportancePredictor(ROOT/'docs/logging/importance_ai_pilot_2026-12-02/runtime_model',ROOT)
        new=FineTunedImportancePredictor(ROOT/'docs/logging/importance_mpnet_finetuned_2026-12-02/model')
        for model in models[1:]:
            start=time.monotonic();predictions={}
            for number,tid in enumerate(sorted({r['trial_id'] for r in rows}),1):
                subset=[r for r in rows if r['trial_id']==tid]
                batch=[CriterionRecord.model_validate(r['criterion']) for r in subset]
                print(f'{model}: trial {number}, {tid}, {len(batch)} criteria',flush=True)
                predictor=new if model=='Fine-tuned MPNet' else old
                output=predictor.predict(batch,context['titles'][tid],model='tfidf' if model.startswith('TF-IDF') else 'mpnet')
                predictions.update({k:v['importance'] for k,v in output['weights'].items()})
            values[model]=[predictions[r['criterion_id']] for r in rows]
            timing[model]=time.monotonic()-start
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['trial_id']].append(i)
    tids=sorted(groups);y=np.array([r['reference_answer'] for r in rows]);pertrial={};metrics={}
    for model in models:
        pred=np.array(values[model]);assert np.isfinite(pred).all()
        err=abs(pred-y);trial_errors=[];ranks=[]
        for tid in tids:
            idx=groups[tid];trial_errors.append(float(err[idx].mean()))
            if np.ptp(pred[idx]) and np.ptp(y[idx]):ranks.append(float(spearmanr(pred[idx],y[idx]).statistic))
        pertrial[model]=np.array(trial_errors)
        metrics[model]={'macro_trial_mae':float(np.mean(trial_errors)),'pooled_mae':float(err.mean()),'pooled_rmse':float(np.sqrt(np.mean((pred-y)**2))),'macro_within_trial_spearman':float(np.mean(ranks)) if ranks else None,'within_0.1':float(np.mean(err<=.1)),'max_prediction_difference_from_saved':float(np.max(abs(pred-np.array(expected[model]))))}
        print(f'{model}: trial MAE {100*metrics[model]["macro_trial_mae"]:.2f}; pooled MAE {100*metrics[model]["pooled_mae"]:.2f}; within-10 {100*metrics[model]["within_0.1"]:.1f}%',flush=True)
    draw=np.random.default_rng(20261202).integers(0,len(tids),(10000,len(tids)))
    comparisons={}
    for model in models[:-1]:
        delta=pertrial['Fine-tuned MPNet']-pertrial[model]
        comparisons[model]={'macro_trial_mae_difference':float(delta.mean()),'paired_cluster_bootstrap_95_interval':np.quantile(delta[draw].mean(1),[.025,.975]).tolist()}
    report={'split':args.split,'mode':args.mode,'partial':bool(args.limit),'rows':len(rows),'trials':len(tids),'label_status':'Human-approved non-expert references; owner confirmation recorded 2026-12-16 after the original evaluation','approval_record':'configs/annotation_approval.json','metrics':metrics,'paired_comparisons':comparisons,'inference_seconds':timing,'elapsed_seconds':time.monotonic()-started}
    errors=[]
    saved=json.loads((ROOT/f'docs/report/results/importance_{"test" if args.split=="test" else "validation"}.json').read_text())
    if not args.limit:
        for model in models:
            for key in ['macro_trial_mae','within_0.1','macro_within_trial_spearman']:
                actual=metrics[model][key];target=saved['metrics'][model][key]
                if target is None:
                    if actual is not None:errors.append(model+': unexpected defined '+key)
                elif not np.isclose(actual,target,atol=1e-4,rtol=1e-4):errors.append(model+': '+key+' changed')
        if args.mode=='replay':
            for model in models[:-1]:
                if not np.allclose(comparisons[model]['paired_cluster_bootstrap_95_interval'],saved['paired_comparisons'][model]['paired_cluster_bootstrap_95_interval'],atol=1e-12):errors.append(model+': interval mismatch')
    if args.mode=='inference':
        for model in models:
            if metrics[model]['max_prediction_difference_from_saved']>1e-4:errors.append(model+': predictions differ by more than 1e-4; inspect dependency/hardware versions')
    demo=json.loads((ROOT/'examples/saved_comparison.json').read_text());score=trial_score(demo)
    report['demo_score']={k:score[k] for k in ['estimate','lower','upper']}
    for key in ['estimate','lower','upper']:
        if not np.isclose(score[key],demo['trial_score'][key]):errors.append('Demo '+key+' mismatch')
    report['verification_errors']=errors
    output=ROOT/'outputs';output.mkdir(exist_ok=True)
    (output/f'{args.split}_{args.mode}{"_smoke" if args.limit else ""}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Demo score recomputed:',round(score['estimate'],2),'(saved evidence; no new agent calls).')
    if errors:
        print('\n'.join(errors));return 1
    print('PASS: '+('partial smoke check' if args.limit else 'full reported evaluation')+' reproduced with no API calls.')
    return 0

if __name__=='__main__':raise SystemExit(main())
