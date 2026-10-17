"""Research-only source student at the actual search-result boundary."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
import time

import joblib
import numpy as np

from bench.teacher_lab.compare import candidate_pool, admit, render
from bench.teacher_lab.student_features import FEATURES, VERSION, feature_matrix
from bench.teacher_lab.intent_selector import visible_lines, already_visible


class SpecificSearchGate:
    """Defer broad globs/structural regexes before asking a relevance ranker.

    Identifier specificity is a conservative input gate, not calibrated utility.
    Keep the underlying scorer frozen; persist decisions separately in the runner.
    """
    version='identifier-search-gate-v1'
    generic=set('py pyc pyi python def class import from return self cls test tests src lib file files init todo fixme function method error exception'.split())

    def __init__(self, selector):
        self.selector=selector
        self.decisions=[]

    def __call__(self,workspace,task,query,output,previous_outputs=(),budget=1500):
        started=time.monotonic()
        anchors=[word for word in re.findall(r'[A-Za-z_][A-Za-z_0-9]*',query)
                 if len(word.strip('_'))>=4 and word.strip('_').lower() not in self.generic]
        if not anchors:
            result={'selector':self.version,'attachment':'','selected':[],'tokens':0,'defer':True,
                    'abstention':'no specific query identifier'}
        else:result=self.selector(workspace,task,query,output,previous_outputs,budget)
        result['seconds']=time.monotonic()-started
        result['query_gate']=self.version
        self.decisions.append({'query':query,'anchors':anchors,'deferred':bool(result.get('defer')),
                               'reason':result.get('abstention'),'selected_spans':len(result.get('selected',[]))})
        return result


class StudentSelector:
    def __init__(self, artifact, expected_sha256, threshold=None):
        artifact=Path(artifact)
        if sha256(artifact.read_bytes()).hexdigest()!=expected_sha256:
            raise ValueError('Student artifact hash mismatch')
        bundle=joblib.load(artifact)  # Only our hash-verified training artifact.
        if bundle['features']!=FEATURES or bundle['feature_version']!=VERSION:
            raise ValueError('Student feature protocol mismatch')
        self.bundle=bundle
        self.sha256=expected_sha256
        self.baseline=False
        self.threshold=(0. if bundle['config']['target']=='teacher' else .5) if threshold is None else threshold

    def __call__(self, workspace, task, query, output, previous_outputs=(), budget=1500):
        started=time.monotonic()
        root=Path(workspace).resolve()
        checkpoint={'task':task,'query':query,'search_output':output.replace(str(root)+'/', '')}
        candidates,_=candidate_pool(checkpoint,root)
        known=visible_lines(previous_outputs,root)
        candidates=[c for c in candidates if not already_visible(c,known)]
        if not candidates:
            return {'selector':'source-bm25f-v1' if self.baseline else 'source-student-v1','attachment':'','selected':[],'tokens':0,
                    'defer':True,'seconds':time.monotonic()-started,'abstention':'no unseen admissible candidates'}
        x=np.asarray(feature_matrix(task,query,candidates))
        if self.baseline:
            scores=x[:,0]+2*x[:,1]+2*x[:,2]
        else:
            model=self.bundle['model']
            scores=model.predict_proba(x)[:,1] if self.bundle['config']['kind']=='logistic' else model.predict(x)
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite student predictions')
        ranked=sorted(zip(candidates,scores),key=lambda pair:(-pair[1],pair[0]['id']))
        native=[c['id'] for c,score in ranked if score>=self.threshold]
        # Cap at two nonoverlapping source spans, retaining exact framing budget.
        chosen=[]
        for identifier in native:
            admitted=admit([*chosen,identifier],candidates,budget)
            chosen=admitted['selected']
            if len(chosen)==2:break
        selected=[]
        for candidate,score in ranked:
            if candidate['id'] in chosen:
                selected.append({**candidate,'score':float(score),
                                 'span_sha256':sha256(candidate['body'].encode()).hexdigest()})
        attachment=render(selected)
        result=admit(chosen,candidates,budget)
        return {'selector':'source-bm25f-v1' if self.baseline else 'source-student-v1','model_sha256':self.sha256,'model_config':self.bundle['config'],
                'supervision':self.bundle['target_meaning'],'attachment':attachment,'selected':selected,
                'tokens':result['delivered_tokens'],'tokenizer':'cl100k_base proxy; not provider billing',
                'candidates':len(candidates),'threshold':self.threshold,
                'ranking':[{'candidate_id':c['id'],'path':c['path'],'start':c['start'],'end':c['end'],'score':float(s)} for c,s in ranked],
                'seconds':time.monotonic()-started}


class BM25FSelector(StudentSelector):
    def __init__(self):
        self.baseline=True
        self.sha256=None
        self.threshold=0.
        self.bundle={'config':{'kind':'baseline','target':'relevance'},
                     'target_meaning':'fixed lexical relevance, not causal insertion utility'}
