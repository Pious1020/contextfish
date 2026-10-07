"""Contextfish command-line entry point."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from . import __version__


def _write(text, output):
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + ("" if text.endswith("\n") else "\n"))
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="contextfish", description="Select task-relevant source within a token budget.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    index_cmd = commands.add_parser("index", help="Index tracked source and text files without executing them")
    index_cmd.add_argument("--repo", required=True)
    index_cmd.add_argument("--include", action="append", default=[], help="Explicitly include an untracked file")
    index_cmd.add_argument("--output")
    pack_cmd = commands.add_parser("pack", help="Write actual source snippets for a coding task")
    pack_cmd.add_argument("--repo", required=True)
    task_group = pack_cmd.add_mutually_exclusive_group(required=True)
    task_group.add_argument("--task-file")
    task_group.add_argument("--task")
    pack_cmd.add_argument("--budget", required=True, type=int)
    pack_cmd.add_argument("--selector", choices=["rank", "greedy", "beam", "stockfish", "chess-material", "stockfish-blind", "neural-stockfish", "neural-greedy"], default="greedy")
    pack_cmd.add_argument("--model-checkpoint", help="Full 4–6M v2 neural checkpoint")
    pack_cmd.add_argument("--position-file", help="Observable contextfish.position.v2 captured state")
    pack_cmd.add_argument("--expected-model-sha256", help="Refuse a different frozen neural model")
    pack_cmd.add_argument("--evaluator", choices=["baseline", "bm25", "structure", "graph", "calibrated", "focus"], default="baseline")
    pack_cmd.add_argument("--retriever", choices=["baseline", "bm25-global"], default="baseline")
    pack_cmd.add_argument("--tokenizer-profile")
    pack_cmd.add_argument("--diagnostics-file")
    pack_cmd.add_argument("--pin", action="append", default=[])
    pack_cmd.add_argument("--format", choices=["markdown", "json"], default="markdown")
    pack_cmd.add_argument("--output")
    pack_cmd.add_argument("--beam-width", type=int, default=16)
    pack_cmd.add_argument("--max-nodes", type=int, default=10000)
    pack_cmd.add_argument("--deadline-ms", type=int, help="Search deadline (v1 default 1000 ms; neural default 50 ms)")
    pack_cmd.add_argument("--stockfish-binary", help="UCI executable for the optional chess experiment")
    pack_cmd.add_argument("--chess-nodes", type=int, default=1000, help="Stockfish nodes per encoded board")
    pack_cmd.add_argument("--chess-seed", type=int, default=0, help="Repeatable board-placement seed")
    pack_cmd.add_argument("--chess-feature", choices=["density", "utility"], default="density")
    pack_cmd.add_argument("--chess-encoding", choices=["captures", "dependency-risk", "dependency-blind"], default="captures")
    pack_cmd.add_argument("--chess-deadline-ms", type=int, default=30000)
    bench_cmd = commands.add_parser("bench", help="Run isolated A/B/C coding attempts with independent grading")
    bench_cmd.add_argument("--manifest", required=True)
    bench_cmd.add_argument("--runner-config", required=True)
    bench_cmd.add_argument("--output", required=True)
    commands.add_parser("doctor", help="Show local runtime prerequisites without reading credentials")
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            from .indexer import build_index
            result = build_index(args.repo, args.include)
            _write(json.dumps(result, indent=2), args.output)
        elif args.command == "pack":
            task = Path(args.task_file).read_text() if args.task_file else args.task
            if args.selector in {"neural-stockfish", "neural-greedy"}:
                if not args.model_checkpoint or not args.position_file:
                    raise ValueError("Neural packing requires --model-checkpoint and --position-file")
                if args.pin or args.tokenizer_profile or args.evaluator != "baseline" or args.retriever != "baseline":
                    raise ValueError("V2 pins, tokenizer and candidates must come from the captured position")
                from .neural.packing import pack as neural_pack
                result = neural_pack(args.repo, args.position_file, args.model_checkpoint,
                                     method="engine" if args.selector == "neural-stockfish" else "greedy",
                                     expected_model_sha256=args.expected_model_sha256, task=task, budget=args.budget,
                                     deadline_ms=50 if args.deadline_ms is None else args.deadline_ms, max_nodes=args.max_nodes)
                _write(json.dumps(result, indent=2) if args.format == "json" else result["text"], args.output)
                print(f"{result['tokens']}/{args.budget} tokens; {len(result['selected'])} spans; {args.selector}; "
                      f"{result['model']['parameters']} parameters; model {result['model']['model_sha256']}; "
                      f"{result['selection']['admission']}", file=sys.stderr)
                return 0
            if args.model_checkpoint or args.position_file or args.expected_model_sha256:
                raise ValueError("Neural model/position arguments require a neural selector")
            from .packing import pack
            diagnostics = Path(args.diagnostics_file).read_text() if args.diagnostics_file else ""
            result = pack(args.repo, task, args.budget, args.selector, diagnostics, args.pin, args.tokenizer_profile,
                          {"beam_width": args.beam_width, "max_nodes": args.max_nodes, "deadline_ms": 1000 if args.deadline_ms is None else args.deadline_ms,
                           "stockfish_binary": args.stockfish_binary, "chess_nodes": args.chess_nodes,
                           "chess_seed": args.chess_seed, "chess_feature": args.chess_feature,
                           "chess_encoding": args.chess_encoding,
                           "chess_deadline_ms": args.chess_deadline_ms}, evaluator=args.evaluator,
                          retriever=args.retriever)
            _write(json.dumps(result, indent=2) if args.format == "json" else result["text"], args.output)
            print(f"{result['tokens']}/{args.budget} tokens; {len(result['selected'])} spans; {args.selector}; "
                  f"index {result['stats']['index_seconds']:.3f}s, selection {result['stats']['selection_seconds']:.3f}s", file=sys.stderr)
            for warning in result["warnings"]:
                print(f"warning: {warning}", file=sys.stderr)
        elif args.command == "bench":
            from .benchmark import run_benchmark
            result = run_benchmark(args.manifest, args.runner_config, args.output)
            print(json.dumps(result, indent=2))
        else:
            from .tokenizer import TokenCounter
            print(json.dumps({"contextfish": __version__, "python": sys.version.split()[0],
                              "tools": {name: shutil.which(name) for name in ("git", "cargo", "codex", "docker")},
                              "tokenizer": TokenCounter().profile}, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        print(f"contextfish: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
