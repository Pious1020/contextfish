"""Grouped relevance/teacher distillation; never a causal utility fit."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bench.teacher_lab.local_judge import parse_response
from bench.teacher_lab.student_features import FEATURES, VERSION, feature_matrix

VALIDATION_REPOS = ['sympy/sympy']
TEST_REPOS = ['sphinx-doc/sphinx', 'scikit-learn/scikit-learn']


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split(repo):
    return 'test' if repo in TEST_REPOS else 'validation' if repo in VALIDATION_REPOS else 'train'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def teacher_score(judgment, cost):
    return (.34*judgment['action_shift'] + .26*judgment['necessity'] + .28*judgment['expected_outcome_uplift']
            -.22*judgment['negative_transfer_risk'] -.08*min(1.,cost/1000+.2*judgment['negative_transfer_risk']))


def audit_and_prepare(inputs, repository_map, output):
    public = inputs/'results/public-rr-teachers-v2/comparison'
    judge = inputs/'results/gpu-teachers-1073926/public-judge'
    manifest = json.loads((judge/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Teacher campaign is not complete')
    repository_map = json.loads(repository_map.read_text())
    labels = {(r['query_id'],r['candidate_id']):r['relevance'] for r in read_rows(public/'relevance-labels.jsonl')}
    joins = {(r['checkpoint_id'],r['candidate_id']):r['prompt_sha256'] for r in read_rows(judge/'joins.jsonl')}
    responses = {}
    failures = Counter()
    for row in read_rows(judge/'judgments.jsonl'):
        if digest_text(row['prompt']) != row['prompt_sha256']:
            raise ValueError('Prompt hash mismatch')
        if row['prompt_sha256'] in responses:
            raise ValueError('Duplicate teacher prompt record')
        if row['status'] != 'ok':
            failures['teacher_parse_failed'] += 1
            continue
        parsed = parse_response(row['response'])
        if parsed != row['judgment']:
            raise ValueError('Stored judgment differs from parsed raw response')
        responses[row['prompt_sha256']] = row
    x,y,soft,groups,cases = [],[],[],[0],[]
    field_values = {key:[] for key in ('action_shift','necessity','expected_outcome_uplift','negative_transfer_risk','confidence')}
    for case in read_rows(public/'candidates.jsonl'):
        checkpoint = case['checkpoint']
        mapping = repository_map['matches'][checkpoint['id']]
        usable = []
        seen = set()
        for candidate in sorted(case['candidates'],key=lambda c:digest_text(c['body']+'\n'+c['path'])):
            key = joins[checkpoint['id'],candidate['id']]
            response = responses.get(key)
            if response is None:
                failures['exposure_without_valid_teacher'] += 1
                continue
            if candidate['source_sha256'] != digest_text(candidate['body']):
                raise ValueError('Candidate content hash mismatch')
            body = candidate['body']
            clipped = body if len(body)<=6000 else body[:3000]+'\n...[truncated]...\n'+body[-3000:]
            # Verify the same source/issue actually supplied to the teacher.
            if clipped not in response['prompt'] or checkpoint['task'] not in response['prompt']:
                raise ValueError('Teacher/input source mismatch')
            if (candidate['source_sha256'],candidate['path']) in seen:
                failures['duplicate_source_in_query'] += 1
                continue
            seen.add((candidate['source_sha256'],candidate['path']))
            label = labels[checkpoint['task_id'],candidate['id']]
            if label not in (0,1):
                raise ValueError('Unobserved public relevance label')
            usable.append(candidate)
            y.append(label)
            soft.append(teacher_score(response['judgment'],candidate['tokens']))
            for key in field_values:
                field_values[key].append(response['judgment'][key])
        if not usable:
            failures['query_without_valid_teacher'] += 1
            continue
        x.extend(feature_matrix(checkpoint['task'],checkpoint['query'],usable))
        groups.append(len(x))
        cases.append({'id':checkpoint['id'],'instance_id':mapping['instance_id'],'repo':mapping['repo'],
                      'partition':split(mapping['repo']),'candidate_ids':[c['id'] for c in usable],
                      'tokens':[c['tokens'] for c in usable],'candidates':usable,
                      'task':checkpoint['task'],'query':checkpoint['query']})
    arrays={'x':np.asarray(x,dtype=np.float64),'y':np.asarray(y,dtype=np.uint8),
            'teacher':np.asarray(soft,dtype=np.float64),'groups':np.asarray(groups,dtype=np.int64)}
    for name,value in arrays.items():
        np.save(output/(name+'.npy'),value)
    (output/'cases.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
    counts=Counter(c['partition'] for c in cases)
    rows=Counter()
    for c,a,b in zip(cases,groups,groups[1:]):rows[c['partition']] += b-a
    summary={'feature_version':VERSION,'features':FEATURES,'queries':len(cases),'candidate_rows':len(x),
             'split_queries':dict(counts),'split_candidates':dict(rows),
             'split_repos':{p:sorted({c['repo'] for c in cases if c['partition']==p}) for p in counts},
             'exclusions':dict(failures),'teacher_fields':{k:{'mean':float(np.mean(v)),'std':float(np.std(v)),
                    'zero_fraction':float(np.mean(np.asarray(v)==0))} for k,v in field_values.items()},
             'teacher_manifest':manifest,'source_files':{str(p.relative_to(inputs)):digest(p) for p in
                 [public/'candidates.jsonl',public/'relevance-labels.jsonl',judge/'judgments.jsonl',judge/'joins.jsonl']},
             'future_inputs':'No qrels, teacher responses, IDs, candidate positions, grades or future agent state are input features.'}
    (output/'data-audit.json').write_text(json.dumps(summary,indent=2))
    return arrays,cases,summary


def digest_text(text):
    return sha256(text.encode()).hexdigest()


def query_metrics(scores, labels, teacher, token_lengths):
    order=np.argsort(-np.asarray(scores),kind='stable')
    positives=int(sum(labels))
    rank=next((i+1 for i,j in enumerate(order) if labels[j]),None)
    dcg=sum(float(labels[j])/math.log2(i+2) for i,j in enumerate(order[:5]))
    ideal=sum(1/math.log2(i+2) for i in range(min(5,positives)))
    # Token/framing proxy only. Actual runtime admission retokenizes rendering.
    remaining=1450;selected=[]
    for j in order:
        if token_lengths[j]<=remaining:
            selected.append(j);remaining-=token_lengths[j]
        if len(selected)==2:break
    teacher_top=int(np.argmax(teacher))
    return {'top1':float(bool(labels[order[0]])), 'mrr':1/rank if rank else 0.,
            'ndcg5':dcg/ideal if ideal else 0., 'positive_candidates':positives,
            'teacher_top1_agreement':float(order[0]==teacher_top),
            'teacher_regret':float(max(teacher)-teacher[order[0]]),
            'budget_positive_recall_proxy':sum(int(labels[j]) for j in selected)/max(1,positives)}


def evaluate(scores, data, cases, partition):
    rows=[]
    for c,a,b in zip(cases,data['groups'],data['groups'][1:]):
        if c['partition']==partition:
            rows.append({'id':c['id'],'repo':c['repo'], **query_metrics(scores[a:b],data['y'][a:b],data['teacher'][a:b],c['tokens'])})
    keys=['top1','mrr','ndcg5','teacher_top1_agreement','teacher_regret','budget_positive_recall_proxy']
    return {'queries':len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in keys},
            'queries_without_positive':sum(r['positive_candidates']==0 for r in rows),'per_query':rows}


CONFIGS=([{'name':'ridge-teacher-'+str(alpha),'kind':'ridge','target':'teacher','alpha':alpha} for alpha in (1.,10.,100.)]
         +[{'name':'logistic-relevance-'+str(c),'kind':'logistic','target':'y','C':c} for c in (.01,.1,1.,10.)]
         +[{'name':f'gbdt-{target}-{reg}','kind':'gbdt','target':target,'regularization':reg}
           for target in ('teacher','y') for reg in (1.,10.)])


def fit_one(args):
    root,config=args
    started=time.monotonic()
    data={k:np.load(root/(k+'.npy')) for k in ('x','y','teacher','groups')}
    cases=read_rows(root/'cases.jsonl')
    train=np.concatenate([np.arange(a,b) for c,a,b in zip(cases,data['groups'],data['groups'][1:]) if c['partition']=='train'])
    # One query, one total training weight. A large candidate pool cannot dominate.
    weights=np.concatenate([np.repeat(1/(b-a),b-a) for c,a,b in zip(cases,data['groups'],data['groups'][1:]) if c['partition']=='train'])
    weights/=weights.mean()
    if config['kind']=='ridge':
        model=make_pipeline(StandardScaler(),Ridge(alpha=config['alpha']))
        model.fit(data['x'][train],data[config['target']][train],ridge__sample_weight=weights)
    elif config['kind']=='logistic':
        model=make_pipeline(StandardScaler(),LogisticRegression(C=config['C'],max_iter=1000,random_state=17))
        model.fit(data['x'][train],data['y'][train],logisticregression__sample_weight=weights)
    else:
        model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=7,max_depth=3,
            l2_regularization=config['regularization'],learning_rate=.05,early_stopping=False,random_state=17)
        model.fit(data['x'][train],data[config['target']][train],sample_weight=weights)
    scores=model.predict_proba(data['x'])[:,1] if config['kind']=='logistic' else model.predict(data['x'])
    joblib.dump({'schema':'contextfish.source-student.v1','feature_version':VERSION,'features':FEATURES,
                 'config':config,'model':model,'target_meaning':'retrieval relevance or teacher preference; not causal insertion utility'},
                root/'models'/(config['name']+'.joblib'))
    np.save(root/'models'/(config['name']+'.scores.npy'),scores)
    result={'config':config,'validation':evaluate(scores,data,cases,'validation'),'fit_seconds':time.monotonic()-started}
    (root/'models'/(config['name']+'.json')).write_text(json.dumps(result,indent=2))
    return result


def paired_interval(left,right,key):
    a={r['id']:r[key] for r in left['per_query']};b={r['id']:r[key] for r in right['per_query']}
    if a.keys()!=b.keys():raise ValueError('Unpaired test population')
    values=np.array([a[k]-b[k] for k in sorted(a)])
    rng=np.random.default_rng(1701)
    samples=np.array([np.mean(rng.choice(values,len(values),replace=True)) for _ in range(2000)])
    return {'difference':float(values.mean()),'ci95_query_bootstrap':[float(v) for v in np.quantile(samples,[.025,.975])],
            'scope':'conditional on these held-out repositories; not repository-population inference'}


def train(inputs,repository_map,output,workers=8):
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    # Freeze target, split and candidate settings before any model is fit/tested.
    protocol={'validation_repositories':VALIDATION_REPOS,'test_repositories':TEST_REPOS,
              'selection':'highest validation query-macro nDCG@5; ties prespecified CONFIGS order',
              'configs':CONFIGS,'primary_test_metric':'query-macro nDCG@5','secondary':['MRR','top1','budgeted positive recall proxy'],
              'seed':17,'baseline':'BM25F fixed: body + 2*path + 2*header; also body-only BM25 and direct teacher',
              'limitations':['Teacher may have trained on this benchmark','No causal context-insertion training',
                             'No learned snippet interactions: joint outcome labels are absent',
                             'Single validation repository and two test repositories limit transfer claims']}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    data,cases,audit=audit_and_prepare(inputs,repository_map,output)
    (output/'models').mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(fit_one,(output,config)) for config in CONFIGS]
        results=[]
        for future in as_completed(futures):
            result=future.result();results.append(result)
            print(json.dumps({'model':result['config']['name'],'validation_ndcg5':result['validation']['ndcg5'],'seconds':result['fit_seconds']}),flush=True)
    order={c['name']:i for i,c in enumerate(CONFIGS)}
    winner=max(results,key=lambda r:(r['validation']['ndcg5'],-order[r['config']['name']]))
    winner_name=winner['config']['name']
    scores={'bm25':data['x'][:,0], 'bm25f':data['x'][:,0]+2*data['x'][:,1]+2*data['x'][:,2],
            'direct_teacher':data['teacher'],'student':np.load(output/'models'/(winner_name+'.scores.npy'))}
    reports={name:evaluate(values,data,cases,'test') for name,values in scores.items()}
    comparisons={name:paired_interval(reports['student'],reports[name],'ndcg5') for name in ('bm25','bm25f','direct_teacher')}
    artifact=output/'models'/(winner_name+'.joblib')
    fitted=joblib.load(artifact)
    # Verify saved model produces identical predictions before handing it off.
    actual=fitted['model'].predict_proba(data['x'])[:,1] if fitted['config']['kind']=='logistic' else fitted['model'].predict(data['x'])
    if not np.allclose(actual,scores['student'],atol=1e-12):raise ValueError('Model serialization mismatch')
    timings=[]
    for _ in range(100):
        tick=time.perf_counter()
        if fitted['config']['kind']=='logistic':fitted['model'].predict_proba(data['x'][:15])
        else:fitted['model'].predict(data['x'][:15])
        timings.append(time.perf_counter()-tick)
    summary={'status':'complete','winner_by_validation':winner_name,'artifact':str(artifact),'artifact_sha256':digest(artifact),
             'data_audit':audit,'validation_models':[{k:v for k,v in r.items() if k!='validation'}|
                {'validation':{k:v for k,v in r['validation'].items() if k!='per_query'}} for r in sorted(results,key=lambda r:order[r['config']['name']])],
             'test':{n:{k:v for k,v in r.items() if k!='per_query'} for n,r in reports.items()},
             'paired_ndcg5':comparisons,'warm_predict_15_candidates_median_ms':1000*float(np.median(timings)),
             'wall_seconds':time.monotonic()-started,'child_cpu_seconds':resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
             'workers':workers,'slurm_job_id':os.getenv('SLURM_JOB_ID'),'deployment':'research-only; agent efficiency unestablished',
             'next_gate':'Real-agent mechanism trial; do not enable as default based on ranking metrics.'}
    (output/'test-per-query.json').write_text(json.dumps(reports,indent=2))
    (output/'training.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('data_audit','validation_models')}),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--repository-map',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    train(args.inputs,args.repository_map,args.output,args.workers)
