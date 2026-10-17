"""Evaluate a frozen trusted artifact. Never refit or select a model on test data."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

import numpy as np

from bench.teacher_lab.student_selector import StudentSelector
from bench.teacher_lab.student_features import feature_matrix
from bench.teacher_lab.train_student import evaluate, paired_interval, read_rows


def benchmark(fit, artifact, digest, output):
    selector=StudentSelector(artifact,digest)
    output.mkdir(parents=True,exist_ok=False)
    protocol={'model_sha256':digest,'model_config':selector.bundle['config'],
              'partition':'previously frozen repository-held-out test; no retraining',
              'baselines':['body-only BM25','body + 2*path + 2*header BM25F'],
              'metrics':['top1','MRR','nDCG@5','budget-positive-recall proxy'],
              'limits':['Constructed relevance pools, not end-to-end coding trials.',
                        'Timing excludes repository retrieval/parsing and hosted model calls.',
                        'Previously reported test set; this is reproduction, not new independent evidence.']}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    data={k:np.load(fit/(k+'.npy')) for k in ('x','y','teacher','groups')}
    cases=read_rows(fit/'cases.jsonl')
    scores={name:np.zeros(len(data['y'])) for name in ('student','bm25','bm25f')}
    timings=[]; feature_times=[]; rows=[]
    for case,a,b in zip(cases,data['groups'],data['groups'][1:]):
        if case['partition']!='test':continue
        tick=time.perf_counter()
        x=np.asarray(feature_matrix(case['task'],case['query'],case['candidates']))
        feature_times.append(1000*(time.perf_counter()-tick))
        if not np.allclose(x,data['x'][a:b],atol=1e-12,rtol=1e-12):
            raise ValueError('Frozen feature reproduction failed')
        tick=time.perf_counter()
        model=selector.bundle['model']
        prediction=model.predict_proba(x)[:,1] if selector.bundle['config']['kind']=='logistic' else model.predict(x)
        timings.append(1000*(time.perf_counter()-tick))
        scores['student'][a:b]=prediction
        scores['bm25'][a:b]=x[:,0];scores['bm25f'][a:b]=x[:,0]+2*x[:,1]+2*x[:,2]
        ranked=np.argsort(-prediction,kind='stable')
        rows.append({'query_id':case['id'],'repository':case['repo'],
                     'ranking':[{'path':case['candidates'][i]['path'],'score':float(prediction[i]),
                                 'relevance_label_for_evaluation_only':int(data['y'][a+i])} for i in ranked]})
    reports={name:evaluate(values,data,cases,'test') for name,values in scores.items()}
    result={'protocol':protocol,'results':{name:{k:v for k,v in r.items() if k!='per_query'} for name,r in reports.items()},
            'paired_ndcg5':{name:paired_interval(reports['student'],reports[name],'ndcg5') for name in ('bm25','bm25f')},
            'feature_generation_per_query_median_ms':statistics.median(feature_times),
            'model_prediction_per_query_median_ms':statistics.median(timings),
            'source_hashes':{p.name:sha256(p.read_bytes()).hexdigest() for p in [fit/'cases.jsonl',fit/'data-audit.json']}}
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'per-query.json').write_text(json.dumps(reports,indent=2)+'\n')
    (output/'rankings.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fit',type=Path,required=True)
    parser.add_argument('--artifact',type=Path,required=True)
    parser.add_argument('--artifact-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();benchmark(args.fit,args.artifact,args.artifact_sha256,args.output)
