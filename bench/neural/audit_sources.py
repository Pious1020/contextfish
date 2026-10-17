"""Bounded, checksum-verified trajectory reconstruction eligibility audit.

Commands are parsed as data and NEVER executed. Only repository/base metadata,
task prose, and observations at/before the first eligible search are exported.
Full source bodies are later fetched at that exact base and independently
verified. Unknown commands or possible earlier edits reject a base-source join.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import gzip
import itertools
import json
from pathlib import Path
import re
import time

from bench.trajectory_choices import command, candidates


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4<<20),b""): h.update(block)
    return h.hexdigest()


def inspect(row, issues):
    trajectory = row["trajectory"]
    if isinstance(trajectory,str): trajectory = json.loads(trajectory)
    if not isinstance(trajectory,list): return {"status":"invalid_trajectory"}
    metadata = issues.get(row["instance_id"],{})
    repo = row.get("repo") or metadata.get("repo")
    base = row.get("base_commit") or metadata.get("base_commit")
    task = next((m.get("text","") for m in trajectory if m.get("role")=="user"),"").split("\nINSTRUCTIONS:",1)[0]
    root = cwd = None
    safe_tools = {"open","scroll_up","scroll_down","goto","find_file","search_dir","search_file","ls","pwd"}
    for i,message in enumerate(trajectory):
        if message.get("role")=="user":
            location = re.search(r"\(Current directory: ([^\n)]+)\)",message.get("text", ""))
            if location:
                cwd=location[1];root=root or cwd
            continue
        if message.get("role") not in {"ai","assistant"}: continue
        action = command(message.get("text", ""))
        if action is None: return {"status":"unparsed_precheckpoint_action"}
        if action[0] not in safe_tools: return {"status":"potential_precheckpoint_mutation","tool":action[0]}
        if action[0] not in {"find_file","search_dir"} or len(action)<2: continue
        if root is None or i+1>=len(trajectory) or trajectory[i+1].get("role")!="user":
            return {"status":"missing_checkpoint_observation"}
        output=trajectory[i+1].get("text", "")
        paths=[p for p,_ in candidates(output,root,cwd) if p.endswith(".py")]
        if not paths: continue
        if not repo or not base: return {"status":"missing_verified_repository_base","candidate_paths":paths[:2]}
        if not re.fullmatch(r"[0-9a-f]{40}",base): return {"status":"unverified_base_revision"}
        prefix=trajectory[:i+2]
        return {"status":"base_join_eligible","instance_id":row["instance_id"],"repository":repo,
                "base_commit":base,"candidate_paths":paths[:2],"task":task,"query":action[1],
                "checkpoint_step":i,"search_output":output,
                "prefix_sha256":sha256(json.dumps(prefix,sort_keys=True).encode()).hexdigest(),
                "assumptions":["complete logged command history", "only allowlisted read-only commands precede checkpoint"],
                "source_state":"eligible for exact-base body fetch; no body joined yet"}
    return {"status":"no_eligible_search"}


def audit(cache, lock_path, issue_file, output, limit=200, mode="prefix", traces_per_issue=2, partitions=None):
    import pyarrow.parquet as pq
    import pyarrow as pa
    if limit < 1 or traces_per_issue < 1 or mode not in {"prefix", "issue-hash"}:
        raise ValueError("Invalid bounded trajectory sampling configuration")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    lock=json.loads(Path(lock_path).read_text())
    issues={r["instance_id"]:r for r in (json.loads(x) for x in Path(issue_file).read_text().splitlines() if x.strip())}
    counts,records,schemas=Counter(),[],{}
    started=time.perf_counter()
    paths=[]
    for item in lock["files"]:
        p=Path(cache)/Path(item["path"]).name
        if p.stat().st_size != item["size"] or file_hash(p)!=item["sha256"]:
            raise ValueError("Public trajectory checksum mismatch: "+p.name)
        paths.append(p)
    per_shard=(limit+len(paths)-1)//len(paths)
    scanned_rows, chosen_issues, retained = 0, set(), {}
    if mode == "issue-hash":
        if partitions is None:
            raise ValueError("Repository reservation lock required before broad source collection")
        reserved = {r.lower() for r in json.loads(Path(partitions).read_text())["confirmation_reserved_repositories"]}
        available = {identifier for path in paths for identifier in pq.read_table(path,columns=["instance_id"]).column(0).to_pylist()}
        available = [i for i in available if issues.get(i,{}).get("repo","").lower() not in reserved]
        chosen_issues = set(sorted(available,key=lambda i:sha256(("source-audit-131/"+i).encode()).hexdigest())[:limit])
    for path in paths:
        parquet=pq.ParquetFile(path)
        names=parquet.schema_arrow.names
        schemas[path.name]=names
        columns=["instance_id","model_name","trajectory"]+[c for c in ("repo","base_commit") if c in names]
        batches=parquet.iter_batches(batch_size=16,columns=columns,use_threads=False)
        if mode == "issue-hash":
            offset = 0
            for batch in batches:
                ids = batch.column(batch.schema.get_field_index("instance_id")).to_pylist()
                selected = [i for i, identifier in enumerate(ids) if identifier in chosen_issues]
                if selected:
                    rows = batch.take(pa.array(selected,type=pa.int64())).to_pylist()
                    for index,row in zip(selected,rows):
                        # Sampling priority never depends on future trajectory
                        # contents, target/patch columns, or outcome labels.
                        priority = sha256(f"source-audit-131/{path.name}/{offset+index}".encode()).hexdigest()
                        group = retained.setdefault(row["instance_id"],[])
                        group.append((priority,path.name,row))
                        group.sort(key=lambda item:item[0])
                        del group[traces_per_issue:]
                offset += len(batch)
            scanned_rows += offset
            continue
        sampled=itertools.islice((r for b in batches for r in b.to_pylist()),min(per_shard,limit-len(records)))
        for row in sampled:
            result=inspect(row,issues)
            result.update(trajectory_sha256=sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),
                          instance_id=row["instance_id"],shard=path.name)
            counts[result["status"]]+=1
            records.append(result)
    if mode == "issue-hash":
        for identifier, group in sorted(retained.items()):
            for _,shard,row in group:
                result=inspect(row,issues)
                result.update(trajectory_sha256=sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),instance_id=identifier,shard=shard)
                counts[result["status"]]+=1
                records.append(result)
    (output/"audit.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    report={"schema":"contextfish.source-reconstruction-audit.v1","trajectories":len(records),
            "unique_tasks":len({r['instance_id'] for r in records}),"counts":dict(counts),
            "dataset":lock['dataset'],"dataset_revision":lock['revision'],"shard_checksums_verified":len(paths),
            "sampling":(f"first ceil({limit}/12) records per pinned shard, capped at {limit}; not a random sample" if mode=="prefix" else
                        f"seed 131 hash-selected {len(chosen_issues)} issues, up to {traces_per_issue} traces each by shard/row identity; no future content/outcomes in priorities"),
            "sampling_mode":mode,"scanned_rows":scanned_rows,"issue_limit":limit if mode=="issue-hash" else None,
            "allowed_columns":["instance_id","model_name","trajectory","repo if present","base_commit if present"],
            "parquet_schema_names":schemas,"issue_metadata_sha256":file_hash(issue_file),
            "audit_source_sha256":file_hash(__file__),"seconds":time.perf_counter()-started,
            "source_bodies_joined":0,"source_collection_limit_bytes":(64 if mode=="prefix" else 128)<<20,
            "partition_lock_sha256":file_hash(partitions) if partitions else None,
            "status":"eligibility-audited; body integrity and learning curves still required"}
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--lock',type=Path,required=True)
    parser.add_argument('--issues',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=200)
    parser.add_argument('--mode',choices=['prefix','issue-hash'],default='prefix')
    parser.add_argument('--traces-per-issue',type=int,default=2)
    parser.add_argument('--partitions',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.cache,args.lock,args.issues,args.output,args.limit,args.mode,args.traces_per_issue,args.partitions)))
