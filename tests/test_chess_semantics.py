"""Falsifiable source-to-board invariants for the semantic chess encoder."""

import pytest

chess = pytest.importorskip("chess")

from contextfish.chess_semantics import encode_semantic_board  # noqa: E402


def _features(candidates):
    return {
        candidate["id"]: {"piece_type": (1, 3, 4, 5)[index % 4], "distance": 1 + (index % 2)}
        for index, candidate in enumerate(sorted(candidates, key=lambda item: item["id"]))
    }


def _piece_map(board):
    return {chess.square_name(square): piece.symbol() for square, piece in board.piece_map().items()}


def test_explicit_selected_dependency_removes_only_its_guard_and_order_is_stable():
    candidates = [{"id": ident} for ident in ("caller", "sibling", "unrelated")]
    features = _features(candidates)
    relationships = [
        {"a": "caller", "b": "provider", "kind": "imports", "confidence": "static"},
        {"a": "sibling", "b": "helper", "kind": "imports", "confidence": "local_include"},
        # A relation bonus does not become an import threat.
        {"a": "caller", "b": "test", "kind": "references", "confidence": "syntax_inferred_unique_local_name"},
    ]

    before, before_assignments, before_legend = encode_semantic_board(
        candidates, features, relationships, set(), seed=2
    )
    after, after_assignments, after_legend = encode_semantic_board(
        candidates, features, relationships, {"provider"}, seed=2
    )
    before_guards = {entry["candidate_id"]: entry for entry in before_legend["guards"]}
    after_guards = {entry["candidate_id"]: entry for entry in after_legend["guards"]}

    assert set(before_guards) == {"caller", "sibling"}
    assert set(after_guards) == {"sibling"}
    assert before_guards["caller"]["dependency_ids"] == ["provider"]
    assert after_guards["sibling"] == before_guards["sibling"]
    assert all(item["id"] != "provider" for item in before_assignments)
    assert {item["id"] for item in after_assignments} == {"caller", "sibling", "unrelated"}

    before_pieces = _piece_map(before)
    after_pieces = _piece_map(after)
    assert {square for square, piece in before_pieces.items() if after_pieces.get(square) != piece} == {
        before_guards["caller"]["square"]
    }
    assert before.is_valid() and after.is_valid()

    permuted, permuted_assignments, permuted_legend = encode_semantic_board(
        list(reversed(candidates)), features, list(reversed(relationships)), set(), seed=2
    )
    assert permuted.fen() == before.fen()
    assert permuted_assignments == before_assignments
    assert permuted_legend == before_legend


def test_eight_offered_legal_captures_work_without_guards():
    candidates = [{"id": f"c{index}"} for index in range(8)]
    board, assignments, legend = encode_semantic_board(candidates, _features(candidates), [], set())

    assert board.is_valid()
    assert len(assignments) == 8
    assert len({item["move"] for item in assignments}) == 8
    assert legend["guards"] == []
    for item in assignments:
        move = chess.Move.from_uci(item["move"])
        assert board.is_legal(move) and board.is_capture(move)


def test_eight_root_choices_with_seven_guards_fit_the_piece_limit():
    candidates = [{"id": f"c{index}"} for index in range(8)]
    relationships = [
        {"a": candidate["id"], "b": f"missing-{candidate['id']}", "kind": "imports", "confidence": "static"}
        for candidate in candidates[:7]
    ]
    board, assignments, legend = encode_semantic_board(candidates, _features(candidates), relationships, set())

    assert board.is_valid()
    assert len(assignments) == 8 and len(legend["guards"]) == 7
    assert all(board.is_legal(chess.Move.from_uci(item["move"])) for item in assignments)


def test_seed_changes_only_controlled_lane_geometry_not_guard_provenance():
    candidates = [{"id": "caller"}]
    features = _features(candidates)
    relationships = [{"a": "caller", "b": "provider", "kind": "imports", "confidence": "static"}]
    first, first_assignments, first_legend = encode_semantic_board(
        candidates, features, relationships, set(), seed=0
    )
    rotated, rotated_assignments, rotated_legend = encode_semantic_board(
        candidates, features, relationships, set(), seed=1
    )

    assert first.fen() != rotated.fen()
    assert first_assignments[0]["id"] == rotated_assignments[0]["id"] == "caller"
    assert first_legend["guards"][0]["candidate_id"] == rotated_legend["guards"][0]["candidate_id"] == "caller"
    assert first_legend["guards"][0]["dependency_ids"] == rotated_legend["guards"][0]["dependency_ids"] == ["provider"]


def test_seven_guarded_choices_have_legal_immediate_recaptures():
    candidates = [{"id": f"c{index}"} for index in range(7)]
    relationships = [
        {"a": candidate["id"], "b": f"missing-{candidate['id']}", "kind": "imports", "confidence": "static"}
        for candidate in candidates
    ]
    board, assignments, legend = encode_semantic_board(candidates, _features(candidates), relationships, set())

    assert board.is_valid()
    assert len(assignments) == len(legend["guards"]) == 7
    for item in assignments:
        move = chess.Move.from_uci(item["move"])
        assert board.is_legal(move) and board.is_capture(move)
        guard = item["guard"]
        assert guard is not None
        after = board.copy(stack=False)
        after.push(move)
        recapture = chess.Move.from_uci(f"{guard['square']}{item['square']}")
        assert after.is_legal(recapture) and after.is_capture(recapture)


def test_eight_independent_guards_fail_closed_due_to_legal_piece_limit():
    candidates = [{"id": f"c{index}"} for index in range(8)]
    relationships = [
        {"a": candidate["id"], "b": f"missing-{candidate['id']}", "kind": "imports", "confidence": "static"}
        for candidate in candidates
    ]

    with pytest.raises(ValueError, match="at most seven guards"):
        encode_semantic_board(candidates, _features(candidates), relationships, set())


def test_untrusted_or_untyped_relationship_evidence_does_not_create_a_guard():
    candidates = [{"id": "caller"}]
    features = _features(candidates)
    relationships = [
        {"a": "caller", "b": "target", "kind": "imports"},
        {"a": "caller", "b": "target2", "kind": "imports", "confidence": "ambiguous"},
        {"a": "caller", "b": "target3", "kind": "test_reference", "confidence": "resolved_import_binding"},
    ]
    board, assignments, legend = encode_semantic_board(candidates, features, relationships, set())

    assert board.is_valid()
    assert len(assignments) == 1 and assignments[0]["guard"] is None
    assert legend["guards"] == []
