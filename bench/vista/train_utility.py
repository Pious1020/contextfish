"""Low-capacity randomized-treatment evaluator, never a behavioral rank label.

Fits causal linear projections of success and remaining resource outcomes onto
known-propensity centered bundle features. Generalization and policy value
remain experimental; training loss is not an estimate of deployment savings.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utility_actions import FEATURES

HEADS = ['success', 'remaining_calls', 'remaining_input', 'remaining_output']


def design(row):
    options = row['randomization']['action_space']
    probabilities = np.array([o['probability'] for o in options], dtype=float)
    if (probabilities <= 0).any() or not np.isclose(probabilities.sum(), 1):
        raise ValueError('Invalid assignment probabilities')
    features = np.array([[o['features'][k] for k in FEATURES] for o in options], dtype=float)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite checkpoint feature')
    matches = [i for i,o in enumerate(options) if o['action'] == row['randomization']['action']]
    if len(matches) != 1 or not np.isclose(probabilities[matches[0]],row['randomization']['probability']):
        raise ValueError('Chosen action/support mismatch')
    return features[matches[0]] - probabilities @ features


def ridge(x, y, alpha):
    # No intercept: E[phi(A)-E_assignment phi(A) | checkpoint]=0 exactly.
    # Conditional outcome means are nuisance, not treatment effects.
    return np.linalg.solve(x.T @ x + alpha*np.eye(x.shape[1]), x.T @ y)


def fit(rows, alpha=10.):
    models=sorted({r['model'] for r in rows})
    names=FEATURES + ['active@'+model for model in models]
    x=np.array([list(design(r)) + [float(r['model']==m)*design(r)[0] for m in models] for r in rows])
    y=np.array([[r['outcomes'][h] for h in HEADS] for r in rows],dtype=float)
    if not np.isfinite(y).all():
        raise ValueError('Unknown outcomes cannot be encoded as zero')
    # Cross-fit model-level nuisance means by issue. Excludes every replicate
    # of the current issue, across all agents, from its nuisance target.
    nuisance=np.empty_like(y)
    for index,row in enumerate(rows):
        eligible=[i for i,r in enumerate(rows) if r['task']!=row['task'] and r['model']==row['model']]
        if not eligible:
            eligible=[i for i,r in enumerate(rows) if r['task']!=row['task']]
        if not eligible:
            raise ValueError('At least two distinct tasks required')
        nuisance[index]=y[eligible].mean(axis=0)
    residual=y-nuisance
    scales=np.maximum(np.sqrt(np.mean(residual**2,axis=0)),1e-6)
    coefficients=ridge(x,residual/scales,alpha)*scales
    # Issue-held-out prediction diagnostics. These are factual prediction
    # errors, not identified per-row counterfactual-effect accuracy.
    errors=[]
    for task in sorted({r['task'] for r in rows}):
        test=np.array([r['task']==task for r in rows])
        train=~test
        # Fit nuisance afresh from the training fold; do not reuse nuisance
        # targets that included held-out outcomes in other rows.
        fold_mean=y[train].mean(axis=0)
        fold_residual=y[train]-fold_mean
        fold_scales=np.maximum(np.sqrt(np.mean(fold_residual**2,axis=0)),1e-6)
        weights=ridge(x[train],fold_residual/fold_scales,alpha)*fold_scales
        pred=fold_mean+x[test]@weights
        errors.extend((pred-y[test])**2)
    return {'schema':'contextfish.utility-evaluator.v1','feature_names':names,'heads':HEADS,
            'coefficients':coefficients.tolist(),'ridge_alpha':alpha,'models':models,
            'examples':len(rows),'distinct_tasks':len({r['task'] for r in rows}),
            'action_counts':dict(Counter(r['randomization']['action'] for r in rows)),
            'issue_held_out_factual_rmse':dict(zip(HEADS,np.sqrt(np.mean(errors,axis=0)).tolist())),
            'estimand':'Regularized causal linear projection under the logged checkpoint randomization and continuation policies.',
            'prediction':'For a proposed bundle vs empty, multiply its feature difference by these coefficients; success is a risk-difference projection, not a calibrated probability.',
            'deployment':'research-only; no correctness parity or cost advantage established; no automatic admission/deployment',
            'limits':['Linear effect misspecification','Limited randomized action support','Model-specific effects need adequate per-model data','Censored/incomplete outcomes require sensitivity analysis, not zero imputation']}


def main(paths, destination, min_rows=64, min_tasks=8):
    rows=[]
    exclusions=Counter()
    for path in paths:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row.get('status')!='complete':
                if 'randomization' in row and row['randomization'] is None:
                    exclusions['incomplete_before_assignment']+=1
                else:
                    exclusions[row.get('status','unknown')]+=1
            elif not (row.get('randomization') or {}).get('eligible'):
                exclusions['no_eligible_bundle']+=1
            else:
                design(row)
                rows.append(row)
    counts=Counter(r['model'] for r in rows)
    actions=Counter(r['randomization']['action'] for r in rows)
    incomplete=sum(n for k,n in exclusions.items() if k not in ('no_eligible_bundle','incomplete_before_assignment'))
    completeness_ok=incomplete/max(1,len(rows)+incomplete)<=.05
    enough=(completeness_ok and len(rows)>=min_rows and len({r['task'] for r in rows})>=min_tasks and len(counts)>=2 and min(counts.values())>=16
            and actions['empty']>=16 and min(actions[k] for k in ('A','B','AB'))>=8)
    report={'eligible_rows':len(rows),'rows_by_model':dict(counts),'exclusions':dict(exclusions),
            'missing_randomized_outcomes':incomplete,'completeness_gate':completeness_ok,'trained':False}
    if enough:
        report.update(trained=True,evaluator=fit(rows))
    else:
        report['reason']='Insufficient randomized outcome support; refusing to substitute behavioral labels or synthetic outcomes.'
    destination.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(main(args.data,args.output)))
