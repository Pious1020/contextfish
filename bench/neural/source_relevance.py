"""Weak observed-search training over verified bodies and repository-held-out queries.

Returned file paths are weak behavior labels. Sampled alternatives are unlabeled
negatives, not proven irrelevant. This phase never trains success/resource heads
or reads reference patches, agent outcomes or future checkpoint source.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from torch.nn import functional as F

from bench.neural.train import read_corpus
from contextfish.neural.contract import digest
from contextfish.neural.runtime import NeuralEvaluator, component_versions, encode_text, weights_hash

VERSION="contextfish.weak-body-relevance.v1"


def words(text):return set(re.findall(r"[A-Za-z_]\w{2,}",text.lower()))


def signatures(text):
    return "\n".join(line for line in text.splitlines() if re.match(r"\s*(?:async\s+def|def|class)\s+",line)) or "# No signature available"


def prepare(corpus, output, *, alternatives=7):
    if not 2<=alternatives<=15:raise ValueError("Bounded contrastive candidate pool required")
    corpus,output=Path(corpus).resolve(),Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    rows=read_corpus(corpus);by_hash={r["source_sha256"]:r for r in rows}
    tokens={h:words(r["text"]) for h,r in by_hash.items()}
    paths={h:words(r["path"]) for h,r in by_hash.items()}
    train=[h for h,r in by_hash.items() if r["split"]=="train"]
    frequencies=Counter(t for h in train for t in tokens[h])
    idf={t:math.log(1+len(train)/(1+n)) for t,n in frequencies.items()}
    inverted={s:defaultdict(set) for s in ("train","validation")}
    for h,r in by_hash.items():
        if r["split"] in inverted:
            for term in tokens[h]|paths[h]:inverted[r["split"]][term].add(h)
    queries={};issue_sources=defaultdict(set);ambiguous=[]
    for h,row in by_hash.items():
        for c in row.get("checkpoints",[]):issue_sources[c["instance_id"]].add(h)
    for h,row in by_hash.items():
        origins={(r["repository"].lower(),r["base_commit"],r["path"]) for r in row["duplicate_sources"]}
        if len(origins)!=1:
            if row.get("checkpoints"):ambiguous.append(h)
            continue
        for c in row.get("checkpoints",[]):
            key=c["prefix_sha256"]
            q=queries.setdefault(key,{"checkpoint_sha256":key,"task_id":c["instance_id"],"repository":row["repository"],
                "base_commit":row["base_commit"],"split":row["split"],"task":c["task"],"query":c["query"],"positives":set()})
            if q["task_id"]!=c["instance_id"] or q["split"]!=row["split"]:raise ValueError("Checkpoint/source group crosses task or partition")
            q["positives"].add(h)
    examples=[];skipped=[]
    for key,q in sorted(queries.items()):
        if q["split"] not in inverted:continue
        terms=words(q["task"]+"\n"+q["query"])
        pool=set().union(*(inverted[q["split"]].get(t,set()) for t in terms)) if terms else set()
        pool-=issue_sources[q["task_id"]]
        def score(h):return sum(idf.get(t,math.log(1+len(train))) for t in terms&tokens[h])+3*sum(idf.get(t,1.) for t in terms&paths[h])
        hard=sorted(pool,key=lambda h:(-score(h),h))
        same=[h for h in hard if by_hash[h]["repository"].lower()==q["repository"].lower() and by_hash[h]["base_commit"]==q["base_commit"]]
        candidates=list(dict.fromkeys(same+hard))[:alternatives]
        if len(candidates)<2:
            skipped.append({"checkpoint_sha256":key,"reason":"fewer than two lexical unlabeled alternatives"});continue
        positives=sorted(q.pop("positives"));sources=positives+candidates
        examples.append({**q,"positives":positives,"candidates":sources,"weak_labels":[int(h in positives) for h in sources],
            "same_base_alternatives":len(set(candidates)&set(same)),
            "lexical_body_path_scores":[score(h) for h in sources],
            "path_only_scores":[sum(idf.get(t,1.) for t in terms&paths[h]) for h in sources]})
    data=output/"examples.jsonl";data.write_text("".join(json.dumps(q)+"\n" for q in examples))
    report={"schema":VERSION,"source_corpus":str(corpus),"source_corpus_sha256":sha256(corpus.read_bytes()).hexdigest(),
        "examples_sha256":sha256(data.read_bytes()).hexdigest(),"queries":len(examples),"split_queries":dict(Counter(q["split"] for q in examples)),
        "tasks":{s:len({q["task_id"] for q in examples if q["split"]==s}) for s in ("train","validation")},
        "repositories":{s:sorted({q["repository"].lower() for q in examples if q["split"]==s}) for s in ("train","validation")},
        "negatives":"lexical hard unlabeled alternatives, prioritizing available same-base bodies; exclude all observed issue sources",
        "idf_partition":"train source only; no validation fitting","labels":"weak observed returned-path membership, not verified relevance or intervention utility",
        "same_base_alternatives":sum(q["same_base_alternatives"] for q in examples),"skipped":skipped,
        "ambiguous_observed_source_origins_quarantined":ambiguous,
        "future_patch_or_outcome_columns_read":[],"implementation_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n");return report


def ranking_metrics(examples,scores):
    top=[];rr=[]
    for q,values in zip(examples,scores):
        order=sorted(range(len(values)),key=lambda i:(-values[i],q["candidates"][i]))
        rank=next(j+1 for j,i in enumerate(order) if q["weak_labels"][i])
        top.append(float(rank==1));rr.append(1/rank)
    return {"queries":len(examples),"top1_weak_positive":sum(top)/len(top),"mrr_weak_positive":sum(rr)/len(rr)}


def train(data, checkpoint, output, *, epochs=12, seed=317, learning_rate=3e-4):
    if epochs<1:raise ValueError("Positive epoch count required")
    data,checkpoint,output=map(lambda p:Path(p).resolve(),(data,checkpoint,output));output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.manual_seed(seed);rng=random.Random(seed)
    manifest=json.loads((data/"manifest.json").read_text())
    if manifest["examples_sha256"]!=sha256((data/"examples.jsonl").read_bytes()).hexdigest():raise ValueError("Frozen weak labels changed")
    corpus=Path(manifest["source_corpus"])
    if sha256(corpus.read_bytes()).hexdigest()!=manifest["source_corpus_sha256"]:raise ValueError("Frozen source corpus changed")
    rows={r["source_sha256"]:r for r in read_corpus(corpus)}
    examples=[json.loads(x) for x in (data/"examples.jsonl").read_text().splitlines()]
    evaluator=NeuralEvaluator.load(checkpoint);model,tokenizer=evaluator.model,evaluator.tokenizer
    initial_manifest=deepcopy(evaluator.manifest);initial=weights_hash(model)
    for name,p in model.named_parameters():p.requires_grad_(name.startswith("source_projection."))
    encoder_version=component_versions(model)["encoder_version"]
    cache={};provenance={};source_vectors={};signature_vectors={};task_vectors={}
    needed={h for q in examples for h in q["candidates"]}
    model.eval()
    with torch.no_grad():
        for index,h in enumerate(sorted(needed)):
            vector,windows=encode_text(model,tokenizer,rows[h]["text"]);source_vectors[h]=vector.detach();provenance[h]=windows
            signature_vectors[h]=encode_text(model,tokenizer,signatures(rows[h]["text"]))[0].detach()
            if index%250==0:(output/"progress.json").write_text(json.dumps({"phase":"cold frozen body encoding","bodies":index,"total_bodies":len(needed),"seconds":time.monotonic()-started})+"\n")
        for q in examples:task_vectors[q["checkpoint_sha256"]]=encode_text(model,tokenizer,q["task"]+"\n"+q["query"])[0].detach()
    cold_seconds=time.monotonic()-started
    for q in examples:
        task=task_vectors[q["checkpoint_sha256"]];terms=words(q["task"]+"\n"+q["query"])
        body=torch.stack([source_vectors[h] for h in q["candidates"]]);signature=torch.stack([signature_vectors[h] for h in q["candidates"]])
        features=torch.zeros((len(body),12))
        for i,h in enumerate(q["candidates"]):
            r=rows[h];features[i,1]=math.log1p(len(r["text"].splitlines()))/8;features[i,2]=1;features[i,5]=1
            features[i,8]=len(words(q["query"])&words(r["path"]))/max(1,len(words(q["query"])))
            features[i,9]=len(words(q["task"])&words(r["text"]))/max(1,len(words(q["task"])))
        tasks=task.expand(len(body),-1)
        full=torch.cat((tasks,body,tasks*body,features),-1)
        ablated=features.clone();ablated[:,1]=torch.tensor([math.log1p(len(signatures(rows[h]["text"]).splitlines()))/8 for h in q["candidates"]])
        ablated[:,9]=torch.tensor([len(words(q["task"])&words(signatures(rows[h]["text"])))/max(1,len(words(q["task"]))) for h in q["candidates"]])
        signature_input=torch.cat((tasks,signature,tasks*signature,ablated),-1)
        cache[q["checkpoint_sha256"]]=(full,signature_input,F.normalize(task,dim=0),torch.tensor(q["weak_labels"],dtype=torch.float))
    train_rows=[q for q in examples if q["split"]=="train"];validation=[q for q in examples if q["split"]=="validation"]
    def scores(q,ablation=False):
        full,signature,task,_=cache[q["checkpoint_sha256"]]
        return (model.source_projection(signature if ablation else full)*task).sum(-1)
    def evaluate(ablation=False):
        with torch.no_grad():return ranking_metrics(validation,[scores(q,ablation).tolist() for q in validation])
    baselines={"lexical_body_path":ranking_metrics(validation,[q["lexical_body_path_scores"] for q in validation]),
               "path_only":ranking_metrics(validation,[q["path_only_scores"] for q in validation]),"initial_neural_projection":evaluate()}
    optimizer=torch.optim.AdamW(model.source_projection.parameters(),lr=learning_rate,weight_decay=.05)
    curves=[];step=0;best=-1.;train_started=time.monotonic()
    tokenizer.save(output/"tokenizer.json")
    for epoch in range(epochs):
        order=list(train_rows);rng.shuffle(order);losses=[];model.train()
        for start in range(0,len(order),32):
            batch=order[start:start+32];terms=[]
            for q in batch:
                _,_,_,target=cache[q["checkpoint_sha256"]]
                logits=scores(q);positive_weight=(len(target)-target.sum())/target.sum()
                terms.append(F.binary_cross_entropy_with_logits(logits,target,pos_weight=positive_weight))
            loss=torch.stack(terms).mean();optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.source_projection.parameters(),1.);optimizer.step();step+=1;losses.append(float(loss.detach()))
        model.eval();metrics=evaluate();ablation=evaluate(True)
        curves.append({"epoch":epoch+1,"updates":step,"train_loss":sum(losses)/len(losses),"validation":metrics,"signature_only_ablation":ablation,"fit_seconds":time.monotonic()-train_started})
        final={**initial_manifest,"model_sha256":weights_hash(model),**component_versions(model),"training_target":"source MLM/contrastive pretraining, then weak observed-search body relevance",
            "status":"source-pretrained; outcome heads unrefined","calibrated":False,"supported_max_spans":0,
            "weak_relevance_data_sha256":manifest["examples_sha256"],"seed":seed,"weak_relevance_updates":step,
            "parameter_supervision":model.parameter_report(),"prior_encoder_supervision":initial_manifest["parameter_supervision"],
            "phase_supervision":"100,928 source-projection parameters weakly supervised; pretrained encoder frozen; pair/state/outcome heads unrefined",
            "outcome_training":"none; weak relevance scores are not success/resource utility"}
        saved={"state_dict":model.state_dict(),"manifest":final,"optimizer":optimizer.state_dict(),"curves":curves}
        torch.save(saved,output/"latest.pt")
        if metrics["mrr_weak_positive"]>best:best=metrics["mrr_weak_positive"];torch.save(saved,output/"best.pt")
        report={"manifest":final,"parent_model_sha256":initial,"data":manifest,"curves":curves,"baselines":baselines,
            "cold_encoding_seconds":cold_seconds,"fit_seconds":time.monotonic()-train_started,"total_seconds":time.monotonic()-started,
            "frozen_encoder_sha256":encoder_version,"cache_key":"body SHA256 + encoder version + tokenizer version; task text encoded separately",
            "limitation":"membership in a logged search result is weak relevance, not body-level human ground truth or causal utility"}
        (output/"training.json").write_text(json.dumps(report,indent=2)+"\n")
        (output/"progress.json").write_text(json.dumps(curves[-1],indent=2)+"\n")
        print(json.dumps(curves[-1]),flush=True)
    (output/"window-provenance.json").write_text(json.dumps(provenance)+"\n")
    (output/"trainer-source.py").write_bytes(Path(__file__).read_bytes())
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("operation",choices=["prepare","train"])
    parser.add_argument("--corpus",type=Path);parser.add_argument("--data",type=Path);parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--epochs",type=int,default=12)
    args=parser.parse_args();torch.set_num_threads(4)
    if args.operation=="prepare":print(json.dumps(prepare(args.corpus,args.output)))
    else:train(args.data,args.checkpoint,args.output,epochs=args.epochs)
