"""Experimental encoder validity, constraints, and actual Stockfish boundary."""

import itertools
import shutil

import pytest

chess = pytest.importorskip("chess")

from contextfish import chess_mapping  # noqa: E402
from contextfish.core import select  # noqa: E402


def problem(count=20, budget=30, selector="stockfish", **limits):
    return {
        "schema": "contextfish.select.v1", "selector": selector, "budget": budget,
        "candidates": [{"id": f"c{i:03d}", "cost": 10, "value": i, "covers": [],
                        "mandatory": False, "conflicts": []} for i in range(count)],
        "relationships": [], "limits": limits,
    }


class FakeOracle:
    calls = []
    closed = False
    metadata = {"test_double": True}

    def __init__(self, **kwargs):
        type(self).calls = []
        type(self).closed = False

    def choose(self, board, assignments):
        self.calls.append(assignments)
        chosen = assignments[-1]
        return chosen["id"], {"bestmove": chosen["move"], "nodes": 1}

    def close(self):
        type(self).closed = True


def test_encoder_produces_valid_positions_and_all_requested_captures_are_legal():
    entries = problem(8)["candidates"]
    for seed, count in itertools.product(range(8), range(1, 9)):
        features = {c["id"]: {"piece_type": (1, 3, 4, 5)[i % 4], "distance": 1 + ((i + seed) % 2)}
                    for i, c in enumerate(entries[:count])}
        board, assignments = chess_mapping.encode_board(entries[:count], features, seed=seed)
        assert board.is_valid()
        assert len({a["move"] for a in assignments}) == count
        for a in assignments:
            move = chess.Move.from_uci(a["move"])
            assert board.is_legal(move) and board.is_capture(move)
            assert board.piece_at(move.to_square).color == chess.BLACK


def test_equal_scores_receive_equal_pieces_and_blind_control_removes_features():
    entries = problem(8)["candidates"]
    gains = {c["id"]: 5 for c in entries}
    features = chess_mapping.encode_features(entries, gains)
    assert len({f["piece_type"] for f in features.values()}) == 1
    assert features == chess_mapping.encode_features(list(reversed(entries)), gains)
    blind = chess_mapping.encode_features(entries, {c["id"]: i * 100 for i, c in enumerate(entries)}, blind=True)
    assert {(f["piece_type"], f["distance"]) for f in blind.values()} == {(1, 1)}


def test_tournament_considers_candidates_beyond_first_eight(monkeypatch):
    monkeypatch.setattr(chess_mapping, "StockfishOracle", FakeOracle)
    result = select(problem(20, budget=10))
    assert result["selected"] == ["c019"]
    first_tier = [t for t in result["stats"]["trace"] if t["tier"] == 0]
    assert {a["id"] for t in first_tier for a in t["assignments"]} == {f"c{i:03d}" for i in range(20)}
    assert FakeOracle.closed


def test_pins_asymmetric_conflicts_and_affordability_are_enforced(monkeypatch):
    monkeypatch.setattr(chess_mapping, "StockfishOracle", FakeOracle)
    request = problem(10, budget=35)
    request["candidates"][0]["mandatory"] = True
    request["candidates"][0]["conflicts"] = ["c009"]
    request["candidates"][8]["cost"] = 500
    result = select(request)
    assert "c000" in result["selected"]
    assert "c009" not in result["selected"] and "c008" not in result["selected"]
    assert result["cost"] <= 35
    assert all(a["id"] not in {"c000", "c009", "c008"} for call in FakeOracle.calls for a in call)


def test_oversize_mandatory_material_is_rejected_before_engine(monkeypatch):
    def unexpected(**kwargs):
        raise AssertionError("engine must not start for invalid inputs")
    monkeypatch.setattr(chess_mapping, "StockfishOracle", unexpected)
    request = problem(2, budget=5)
    request["candidates"][0]["mandatory"] = True
    with pytest.raises(ValueError, match="mandatory"):
        select(request)


def test_call_limit_fails_explicitly_and_closes_engine(monkeypatch):
    monkeypatch.setattr(chess_mapping, "StockfishOracle", FakeOracle)
    with pytest.raises(ValueError, match="no silent"):
        select(problem(20, budget=10, chess_max_calls=1))
    assert len(FakeOracle.calls) == 1 and FakeOracle.closed


def test_objective_agrees_with_rust_on_odd_capped_relationship_totals():
    request = problem(4, budget=40, selector="chess-material")
    for c in request["candidates"]:
        c["mandatory"] = True
        c["covers"] = ["shared", c["id"]]
    request["relationships"] = [{"a": "c000", "b": f"c{i:03d}", "bonus": b, "kind": "test"}
                                for i, b in enumerate((501, 101, 1), start=1)]
    result = select(request)
    assert result["score"] == 1057
    assert result["stats"]["engine"] is None


@pytest.mark.parametrize("name,value", [("chess_nodes", 0), ("chess_seed", True), ("chess_feature", "invented")])
def test_invalid_experiment_limits_are_rejected(name, value):
    with pytest.raises(ValueError):
        select(problem(**{name: value}))


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="actual Stockfish UCI executable is optional")
def test_actual_stockfish_returns_auditable_legal_choices_with_provenance():
    request = problem(12, budget=30, chess_nodes=250)
    result = select(request)
    assert result["cost"] <= request["budget"]
    stats = result["stats"]
    assert "Stockfish" in stats["engine"]["engine"]["name"]
    assert len(stats["engine"]["binary_sha256"]) == 64
    assert stats["engine"]["network_options"]
    assert stats["board_calls"] > 0 and stats["nodes"] > 0
    for trace in stats["trace"]:
        board = chess.Board(trace["fen"])
        assert board.is_valid()
        assert board.is_legal(chess.Move.from_uci(trace["bestmove"]))
        assert trace["winner"] == next(a["id"] for a in trace["assignments"] if a["move"] == trace["bestmove"])


def test_material_control_is_independent_of_board_permutation():
    a = select(problem(selector="chess-material", chess_seed=0))
    b = select(problem(selector="chess-material", chess_seed=10))
    assert a["selected"] == b["selected"]
    assert a["stats"]["engine"] is None and b["stats"]["engine"] is None


def test_dependency_encoding_tournament_enforces_constraints_and_records_guards():
    request = problem(16, budget=30, selector="chess-material", chess_encoding="dependency-risk")
    request["relationships"] = [{"a": "c000", "b": "c015", "bonus": 50,
                                 "kind": "imports", "confidence": "static"}]
    result = select(request)
    assert result["cost"] <= request["budget"]
    assert result["stats"]["tournament_width"] == 7
    first = result["stats"]["trace"][0]
    assert first["semantic_legend"]["guards"][0]["candidate_id"] == "c000"
    blind = select({**request, "limits": {"chess_encoding": "dependency-blind"}})
    assert all(not t["semantic_legend"]["guards"] for t in blind["stats"]["trace"])
    assert blind["stats"]["tournament_width"] == 7
