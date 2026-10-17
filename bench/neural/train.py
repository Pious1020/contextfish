"""Train the full source encoder, retaining exact phase/gradient supervision.

Masked subword prediction (tied vocabulary) plus contrastive masked views train
source embeddings/convolutions/pooling. These are representation objectives,
not measured intervention utility. Outcome heads remain explicitly unrefined.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from contextfish.neural import ARCHITECTURE_VERSION, FEATURE_VERSION, MODEL_KIND
from contextfish.neural.contract import text_hash
from contextfish.neural.model import BundleNetwork
from contextfish.neural.runtime import weights_hash, component_versions
from contextfish.neural.tokenizer import SourceTokenizer, WINDOW_VERSION


def read_corpus(path, partition_lock=None):
    partition_lock = partition_lock or Path(__file__).resolve().parents[2] / "bench/neural/partitions/lock.json"
    lock = json.loads(Path(partition_lock).read_text())
    reserved = {r.lower() for r in lock["confirmation_reserved_repositories"]}
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    repositories, sources = {}, {}
    for row in records:
        if row.get("split") not in {"train","validation","test"}:
            raise ValueError("Every source record requires its frozen partition")
        if not row.get("verified_checkpoint_source") or text_hash(row["text"]) != row["source_sha256"]:
            raise ValueError("Unverified or corrupted checkpoint source")
        if not row.get("repository") or not row.get("base_commit"):
            raise ValueError("Repository and exact checkpoint revision are required")
        if row["repository"].lower() in reserved:
            raise ValueError("Reserved confirmation repository cannot enter source pretraining")
        for key, table in ((row["repository"].lower(),repositories),(row["source_sha256"],sources)):
            if key in table and table[key] != row["split"]:
                raise ValueError("Repository or exact duplicate source crosses partitions")
            table[key] = row["split"]
    return records


def mask_batch(ids, generator):
    masked = ids.clone()
    positions = (torch.rand(ids.shape,generator=generator) < .15) & ids.gt(2)
    for i in range(len(ids)):
        eligible = ids[i].gt(2).nonzero().flatten()
        if len(eligible) and not positions[i].any(): positions[i,eligible[0]] = True
    masked[positions] = 2
    return masked, positions


def batch_loss(model, ids, generator):
    first, positions = mask_batch(ids,generator)
    second,_ = mask_batch(ids,generator)
    device = next(model.parameters()).device
    first,second,ids,positions = (t.to(device) for t in (first,second,ids,positions))
    logits = model.encoder.masked_logits(first,positions)
    masked_loss = F.cross_entropy(logits,ids[positions])
    a,b = F.normalize(model.encoder(first),dim=-1),F.normalize(model.encoder(second),dim=-1)
    similarity = a @ b.T / .1
    target = torch.arange(len(ids),device=device)
    contrastive = (F.cross_entropy(similarity,target)+F.cross_entropy(similarity.T,target))/2
    return masked_loss + .2*contrastive, masked_loss, contrastive


def train(corpus, output, *, epochs=3, batch_size=8, seed=317, device="cpu", max_steps=None, tokenizer_path=None,
          recovery_interval=None):
    if epochs < 1 or batch_size < 2 or (max_steps is not None and max_steps < 1):
        raise ValueError("Positive epochs/updates and at least two contrastive examples are required")
    if recovery_interval is not None and recovery_interval < 1:
        raise ValueError("Recovery checkpoint interval must be positive")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    records = read_corpus(corpus)
    training = [r for r in records if r["split"] == "train"]
    validation = [r for r in records if r["split"] == "validation"]
    if not training or not validation:
        raise ValueError("Frozen train and repository-disjoint validation source are required")
    tokenizer = SourceTokenizer.load(tokenizer_path) if tokenizer_path else SourceTokenizer.train(training)
    if set(tokenizer.provenance["source_hashes"]) != {r["source_sha256"] for r in training}:
        raise ValueError("Frozen tokenizer belongs to a different training source partition")
    tokenizer.save(output/"tokenizer.json")
    windows = {split:[] for split in ("train","validation")}
    for row in records:
        if row["split"] in windows:
            windows[row["split"]].extend(torch.tensor(w.ids,dtype=torch.long) for w in tokenizer.windows(row["text"]))
    model = BundleNetwork().to(device)
    # Only source representation receives these objectives. Other blocks are
    # present in the full checkpoint and explicitly frozen/unrefined here.
    for name,p in model.named_parameters(): p.requires_grad_(name.startswith("encoder."))
    optimizer = torch.optim.AdamW(model.encoder.parameters(),lr=3e-4,weight_decay=.01)
    coverage = torch.zeros(65536,dtype=torch.bool)
    curves,step = [],0
    started = time.perf_counter()
    initial = weights_hash(model)
    (output/"progress.json").write_text(json.dumps({"phase":"training","updates":0,"initial_weights_sha256":initial,
        "train_windows":len(windows["train"]),"validation_windows":len(windows["validation"]),
        "threads":torch.get_num_threads(),"device":device,"corpus_sha256":sha256(Path(corpus).read_bytes()).hexdigest()},indent=2)+"\n")
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        order = list(range(len(windows["train"]))); rng.shuffle(order)
        train_losses = []
        for start in range(0,len(order),batch_size):
            ids = pad_sequence([windows["train"][i] for i in order[start:start+batch_size]],batch_first=True)
            coverage[ids.unique()] = True
            optimizer.zero_grad(set_to_none=True)
            loss,masked,contrastive = batch_loss(model,ids,generator)
            if not torch.isfinite(loss): raise ValueError("Nonfinite representation training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(),1.)
            optimizer.step()
            step += 1; train_losses.append(float(loss.detach()))
            if step % 250 == 0:
                progress = {"phase":"training","epoch":epoch+1,"updates":step,"epoch_batch_start":start,
                            "train_windows":len(windows["train"]),"recent_loss":sum(train_losses[-250:])/min(250,len(train_losses)),
                            "seconds":time.perf_counter()-started,"threads":torch.get_num_threads(),"device":device}
                temporary_progress = output/"progress.tmp.json"
                temporary_progress.write_text(json.dumps(progress,indent=2)+"\n")
                temporary_progress.replace(output/"progress.json")
            if recovery_interval is not None and step % recovery_interval == 0:
                # Recovery state is distinct from validated epoch/best artifacts.
                # It preserves the shuffled order and RNGs without claiming this
                # partial epoch has completed validation or outcome training.
                recovery = {"schema":"contextfish.representation-recovery.v1", "state_dict":model.state_dict(),
                    "optimizer":optimizer.state_dict(), "epoch_index":epoch, "next_batch_start":start+batch_size,
                    "order":order, "updates":step, "coverage":coverage, "epoch_losses":train_losses,
                    "curves":curves, "best_validation_loss":best, "python_rng_state":rng.getstate(),
                    "mask_rng_state":generator.get_state(), "torch_rng_state":torch.get_rng_state(),
                    "cuda_rng_states":torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
                    "seed":seed, "batch_size":batch_size, "tokenizer_sha256":tokenizer.sha256,
                    "corpus_sha256":sha256(Path(corpus).read_bytes()).hexdigest(),
                    "trainer_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
                    "status":"partial representation epoch; not a validated or utility-refined checkpoint"}
                torch.save(recovery,output/"recovery.tmp.pt")
                (output/"recovery.tmp.pt").replace(output/"recovery.pt")
            if max_steps is not None and step >= max_steps: break
        model.eval()
        val_losses = []
        # Fixed validation corruption for comparable learning curves.
        val_generator = torch.Generator().manual_seed(seed+1)
        with torch.no_grad():
            for start in range(0,len(windows["validation"]),batch_size):
                ids = pad_sequence(windows["validation"][start:start+batch_size],batch_first=True)
                loss,_,_ = batch_loss(model,ids,val_generator)
                val_losses.append(float(loss))
        curve = {"epoch":epoch+1,"updates":step,"train_loss":sum(train_losses)/len(train_losses),
                 "validation_loss":sum(val_losses)/len(val_losses),"seconds":time.perf_counter()-started}
        curves.append(curve)
        model_hash = weights_hash(model)
        manifest = {"kind":MODEL_KIND,"architecture":ARCHITECTURE_VERSION,"parameters":model.parameter_count,
                    "model_sha256":model_hash,"tokenizer_sha256":tokenizer.sha256,"feature_version":FEATURE_VERSION,
                    **component_versions(model),
                    "training_target":"masked-source-subwords+contrastive-source-views",
                    "status":"representation-training","calibrated":False,"supported_max_spans":0,
                    "partitions":{s:sorted({r['repository'] for r in records if r['split']==s}) for s in ('train','validation','test')},
                    "corpus_sha256":sha256(Path(corpus).read_bytes()).hexdigest(),"window_version":WINDOW_VERSION,
                    "seed":seed,"updates":step,"parameter_supervision":model.parameter_report(),
                    "training_runtime":{"torch":str(torch.__version__),"device":device,"batch_size":batch_size,
                                        "threads":torch.get_num_threads(),"cuda":torch.version.cuda,
                                        "accelerator":torch.cuda.get_device_name() if device.startswith("cuda") else None},
                    "embedding_rows_seen_as_inputs":int(coverage[3:].sum()),
                    "embedding_softmax_supervision":"65,533 non-control rows receive tied-decoder gradients; input occurrence coverage reported separately",
                    "source_tokens":sum(len(tokenizer.tokenizer.encode(r['text']).ids) for r in training),
                    "unique_training_sources":len({r['source_sha256'] for r in training}),
                    "unique_training_repositories":len({r['repository'] for r in training}),
                    "unique_training_tasks":len({task for r in training for task in r.get('task_ids', [r['task_id']] if r.get('task_id') else [])}),
                    "partition_lock_sha256":sha256((Path(__file__).resolve().parents[2]/"bench/neural/partitions/lock.json").read_bytes()).hexdigest(),
                    "outcome_training":"none; all utility heads and source/pair conditioning remain unrefined"}
        checkpoint = {"state_dict":model.state_dict(),"manifest":manifest,"optimizer":optimizer.state_dict(),"curves":curves}
        temporary = output/"latest.tmp.pt"
        torch.save(checkpoint,temporary); temporary.replace(output/"latest.pt")
        if curve["validation_loss"] < best:
            best=curve["validation_loss"]
            torch.save(checkpoint,output/"best.pt")
        (output/"training.json").write_text(json.dumps({"manifest":manifest,"initial_weights_sha256":initial,
                                                      "curves":curves,"elapsed_seconds":time.perf_counter()-started},indent=2)+"\n")
        if max_steps is not None and step >= max_steps: break
    return json.loads((output/"training.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--seed",type=int,default=317)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--max-steps",type=int)
    parser.add_argument("--tokenizer",type=Path)
    args=parser.parse_args()
    print(json.dumps(train(args.corpus,args.output,epochs=args.epochs,batch_size=args.batch_size,
                           seed=args.seed,device=args.device,max_steps=args.max_steps,tokenizer_path=args.tokenizer)))
