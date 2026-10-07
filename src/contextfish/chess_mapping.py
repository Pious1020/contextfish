"""Experimental literal chess encoding using an unchanged UCI Stockfish engine.

Each decision is a tournament of legal queen captures, at most eight options
per board. Four relative usefulness tiers become P/B/R/Q; relative token cost
sets capture distance to one or two squares. Budget, pins, conflicts and task
scoring remain outside the engine. Opponent replies have no coding semantics.
This is an experiment, not a claim that chess evaluation measures code value.
"""

from bisect import bisect_left
from fractions import Fraction
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import random
import shutil
import time


SELECTORS = {"stockfish", "chess-material", "stockfish-blind"}
MAPPING_VERSION = "contextfish.chess.captures.v1"
_PIECES = (1, 3, 4, 5)  # Pawn, bishop, rook, queen. Knights can check the guarded king.
_MATERIAL = {1: 1, 3: 3, 4: 5, 5: 9}
_RAYS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))


def _chess_modules():
    try:
        import chess
        import chess.engine
    except ImportError as exc:
        raise ValueError("chess selectors require the optional dependency: install contextfish[chess]") from exc
    return chess, chess.engine


def objective(candidates, relationships, selected):
    """Same integer objective as Rust, including capped endpoint bonuses."""
    chosen = [c for c in candidates if c["id"] in selected]
    covers = set().union(*(set(c.get("covers", [])) for c in chosen)) if chosen else set()
    incident = {c["id"]: 0 for c in chosen}
    for edge in relationships:
        if edge["a"] in selected and edge["b"] in selected:
            for endpoint in (edge["a"], edge["b"]):
                incident[endpoint] = min(500, incident[endpoint] + edge["bonus"])
    return sum(c.get("value", 0) for c in chosen) + 100 * len(covers) + sum(incident.values()) // 2


def encode_features(eligible, gains, *, feature="density", blind=False):
    """Quantile encoding over the whole affordable pool, shared across boards.

    Equal values receive equal piece tiers; candidate IDs never affect tiers.
    Costs above the pool's lower median use distance two. Zero marginal-value
    candidates remain eligible, as in the existing packing baselines.
    """
    if feature not in {"density", "utility"}:
        raise ValueError("chess_feature must be density or utility")
    values = {
        c["id"]: Fraction(gains[c["id"]], c["cost"] if feature == "density" else 1)
        for c in eligible
    }
    ordered = sorted(values.values())
    costs = sorted(c["cost"] for c in eligible)
    midpoint = costs[(len(costs) - 1) // 2]
    encoded = {}
    for c in eligible:
        value = values[c["id"]]
        tier = min(3, 4 * bisect_left(ordered, value) // len(ordered))
        encoded[c["id"]] = {
            "piece_type": 1 if blind else _PIECES[tier],
            "distance": 1 if blind or c["cost"] <= midpoint else 2,
            "marginal_utility": gains[c["id"]],
            "token_cost": c["cost"],
            "feature_fraction": [value.numerator, value.denominator],
        }
    return encoded


def encode_board(candidates, features, *, seed=0, decision=0, tier=0, batch=0):
    """Build a validated synthetic position and one legal capture per option."""
    if not 1 <= len(candidates) <= 8:
        raise ValueError("a chess decision board needs one to eight candidates")
    chess, _ = _chess_modules()
    board = chess.Board(None)
    for square, symbol in (("h1", "K"), ("g1", "R"), ("g2", "P"), ("h2", "P"),
                           ("d4", "Q"), ("h8", "k"), ("g7", "n"), ("h7", "n")):
        board.set_piece_at(chess.parse_square(square), chess.Piece.from_symbol(symbol))
    rays = list(_RAYS)
    random.Random(f"{seed}/{decision}/{tier}/{batch}").shuffle(rays)
    assignments = []
    for c, (dx, dy) in zip(candidates, rays):
        feature = features[c["id"]]
        distance = feature["distance"]
        square = chess.square(3 + dx * distance, 3 + dy * distance)
        board.set_piece_at(square, chess.Piece(feature["piece_type"], chess.BLACK))
        move = chess.Move(chess.D4, square)
        assignments.append({"id": c["id"], **feature, "piece": chess.piece_symbol(feature["piece_type"]),
                            "square": chess.square_name(square), "move": move.uci()})
    if not board.is_valid() or any(not board.is_legal(chess.Move.from_uci(a["move"])) for a in assignments):
        raise ValueError("chess encoder produced an invalid position or illegal capture")
    return board, assignments


class StockfishOracle:
    def __init__(self, *, binary=None, nodes=1000, timeout=10):
        chess, engine = _chess_modules()
        locator = binary or os.environ.get("CONTEXTFISH_STOCKFISH") or "stockfish"
        if not isinstance(locator, str):
            raise ValueError("stockfish_binary must name a UCI executable")
        executable = shutil.which(locator)
        if executable is None:
            raise ValueError("Stockfish binary not found; set CONTEXTFISH_STOCKFISH or --stockfish-binary")
        self.chess = chess
        self.nodes = nodes
        path = Path(executable).resolve()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        try:
            self.engine = engine.SimpleEngine.popen_uci(str(path), timeout=timeout)
        except (engine.EngineError, TimeoutError, OSError) as exc:
            raise ValueError(f"cannot initialize Stockfish: {exc}") from exc
        try:
            self.engine.configure({"Threads": 1, "Hash": 16})
            if "stockfish" not in self.engine.id.get("name", "").lower():
                raise ValueError("the chess experiment requires an actual Stockfish UCI engine")
            self.metadata = {
                "engine": dict(self.engine.id), "binary": str(path), "binary_sha256": digest.hexdigest(),
                "python_chess_version": version("chess"), "threads": 1, "hash_mb": 16,
                "nodes_per_board": nodes,
                "network_options": {k: v.default for k, v in self.engine.options.items() if k.startswith("EvalFile")},
            }
        except Exception:
            self.engine.close()
            raise

    def choose(self, board, assignments):
        _, engine = _chess_modules()
        # New game per board prevents hidden cross-board transposition-table reuse.
        try:
            result = self.engine.play(
                board, engine.Limit(nodes=self.nodes),
                root_moves=[self.chess.Move.from_uci(a["move"]) for a in assignments],
                game=object(), info=engine.INFO_ALL,
            )
        except (engine.EngineError, TimeoutError, OSError) as exc:
            raise ValueError(f"Stockfish search failed: {exc}") from exc
        move = result.move.uci() if result.move else None
        matched = next((a for a in assignments if a["move"] == move), None)
        if matched is None:
            raise ValueError("Stockfish did not return one of the mapped legal captures")
        info = result.info
        score = info.get("score")
        white_score = score.pov(self.chess.WHITE) if score is not None else None
        return matched["id"], {
            "bestmove": move, "depth": info.get("depth"), "nodes": info.get("nodes"),
            "score_cp": white_score.score() if white_score is not None else None,
            "mate": white_score.mate() if white_score is not None else None,
            "pv": [m.uci() for m in info.get("pv", [])],
        }

    def close(self):
        self.engine.close()


def _positive_int(limits, name, default, maximum):
    value = limits.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    return value


def select(request):
    """Return a budget-valid source selection plus a replayable chess trace."""
    from .core import select as rust_select

    selector = request["selector"]
    if selector not in SELECTORS:
        raise ValueError("unknown experimental chess selector")
    # Validate the full protocol with Rust before launching any chess process.
    # Its greedy selection is deliberately discarded: no greedy incumbent/fallback.
    rust_select({**request, "selector": "greedy"})
    limits = request.get("limits") or {}
    nodes = _positive_int(limits, "chess_nodes", 1000, 1_000_000)
    max_calls = _positive_int(limits, "chess_max_calls", 2000, 10000)
    deadline_ms = _positive_int(limits, "chess_deadline_ms", 30000, 300000)
    seed = limits.get("chess_seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("chess_seed must be an integer")
    feature = limits.get("chess_feature", "density")
    if feature not in {"density", "utility"}:
        raise ValueError("chess_feature must be density or utility")
    encoding = limits.get("chess_encoding", "captures")
    if encoding not in {"captures", "dependency-risk", "dependency-blind"}:
        raise ValueError("chess_encoding must be captures, dependency-risk or dependency-blind")
    width = 8 if encoding == "captures" else 7
    candidates = sorted(request["candidates"], key=lambda c: c["id"])
    relationships = request.get("relationships", [])
    selected = {c["id"] for c in candidates if c.get("mandatory")}
    used = sum(c["cost"] for c in candidates if c["id"] in selected)
    conflicts = {c["id"]: set(c.get("conflicts", [])) for c in candidates}
    for ident, others in list(conflicts.items()):
        for other in others:
            conflicts[other].add(ident)
    started = time.monotonic()
    traces, oracle, metadata = [], None, None
    try:
        decision = 0
        while True:
            eligible = [c for c in candidates if c["id"] not in selected
                        and c["cost"] + used <= request["budget"]
                        and not conflicts[c["id"]].intersection(selected)]
            if not eligible:
                break
            current_score = objective(candidates, relationships, selected)
            gains = {c["id"]: objective(candidates, relationships, selected | {c["id"]}) - current_score
                     for c in eligible}
            features = encode_features(eligible, gains, feature=feature, blind=selector == "stockfish-blind")
            contenders = eligible
            tier = 0
            # All contenders participate. No top-eight relevance prefilter.
            while True:
                winners = []
                for batch, offset in enumerate(range(0, len(contenders), width)):
                    options = contenders[offset:offset + width]
                    if len(options) == 1:
                        winners.append(options[0])
                        continue
                    if len(traces) >= max_calls or (time.monotonic() - started) * 1000 >= deadline_ms:
                        raise ValueError("chess selection reached its call/time limit; no silent heuristic fallback")
                    legend = None
                    if encoding == "captures":
                        board, assignments = encode_board(options, features, seed=seed, decision=decision, tier=tier, batch=batch)
                    else:
                        from .chess_semantics import encode_semantic_board
                        board, assignments, legend = encode_semantic_board(
                            options, features, relationships if encoding == "dependency-risk" else [], selected,
                            seed=seed + decision + tier + batch)
                    if selector == "chess-material":
                        # Semantic material control prices the explicit one-ply
                        # guard recapture at the white queen's material value.
                        winner = min(assignments, key=lambda a: (
                            -(_MATERIAL[a["piece_type"]] - (9 if a.get("guard") else 0)),
                            a["distance"], a["id"]))["id"]
                        observation = {"bestmove": next(a["move"] for a in assignments if a["id"] == winner),
                                       "nodes": 0, "depth": 0, "score_cp": None, "mate": None, "pv": []}
                    else:
                        if oracle is None:
                            oracle = StockfishOracle(binary=limits.get("stockfish_binary"), nodes=nodes)
                            metadata = oracle.metadata
                        winner, observation = oracle.choose(board, assignments)
                    traces.append({"decision": decision, "tier": tier, "batch": batch, "fen": board.fen(),
                                   "remaining_token_budget": request["budget"] - used,
                                   "assignments": assignments, "winner": winner, "semantic_legend": legend, **observation})
                    winners.append(next(c for c in options if c["id"] == winner))
                if len(winners) == 1:
                    chosen = winners[0]
                    break
                contenders = winners
                tier += 1
            selected.add(chosen["id"])
            used += chosen["cost"]
            decision += 1
    finally:
        if oracle is not None:
            oracle.close()
    # Let the authoritative Rust objective score the forced final set, which
    # also verifies constraints. Every candidate stays present for validation.
    forced = [{**c, "mandatory": c["id"] in selected, "cost": c["cost"] if c["id"] in selected else request["budget"] + 1}
              for c in candidates]
    scored = rust_select({**request, "selector": "greedy", "candidates": forced})
    if set(scored["selected"]) != selected:
        raise ValueError("chess selection disagrees with final constraint validation")
    actual_score = objective(candidates, relationships, selected)
    if actual_score != scored["score"]:
        raise ValueError("Python chess feature objective disagrees with authoritative Rust score")
    return {
        **scored, "selector": selector,
        "stats": {"candidates": len(candidates), "nodes": sum(t.get("nodes") or 0 for t in traces),
                  "states": decision, "elapsed_ms": round((time.monotonic() - started) * 1000), "timed_out": False,
                  "mapping_version": MAPPING_VERSION if encoding == "captures" else "contextfish.chess.missing-import-guard.v1",
                  "encoding": encoding, "tournament_width": width, "feature": feature, "seed": seed,
                  "board_calls": len(traces), "engine": metadata, "trace": traces,
                  "limitations": ["Synthetic positions; reachability from the opening is not proven.",
                                  "Four value tiers and two cost distances lose information.",
                                  "Budget/pins/conflicts and task utility are supplied by the adapter.",
                                  "Root captures select source; semantic encoding also marks immediate import-risk recapture. Later plies have no context-action semantics.",
                                  "Tournament grouping/geometry can influence choices; no bundle-search guarantee."]},
    }
