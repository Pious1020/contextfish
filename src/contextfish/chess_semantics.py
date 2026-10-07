"""Small, explicit chess encoding for missing direct-import risk.

This module does not teach Stockfish about source code. It builds ordinary
legal chess positions whose one deliberate tactic represents one source-level
hypothesis: a candidate containing a direct import without its target in the
selected context is guarded, so a White queen capture can be recaptured. The
external engine and its evaluation remain unchanged.
"""

from __future__ import annotations

from itertools import chain


ENCODING_VERSION = "contextfish.chess.missing-import-guard.v1"
_RAYS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
_CANDIDATE_PIECES = {1, 3, 4, 5}  # pawn, bishop, rook, queen
_TRUSTED_IMPORT_CONFIDENCE = {"static", "local_include"}


def _chess_module():
    try:
        import chess
    except ImportError as exc:
        raise ValueError("chess semantics require the optional dependency: install contextfish[chess]") from exc
    return chess


def _identifier(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def encode_semantic_board(
    source_candidates,
    features,
    relationships,
    selected_context,
    *,
    seed=0,
):
    """Encode up to eight source choices and explicit missing-import guards.

    Candidate IDs are sorted before assigning fixed queen rays, so input order
    does not affect a board. ``seed`` rotates that fixed ray order to support a
    controlled geometry-sensitivity check; it never changes which source edge
    creates a guard. The result is ``(board, assignments, legend)``.

    Only directed ``imports`` edges ``candidate -> target`` with an explicit
    ``static`` or ``local_include`` confidence create guards, and only while
    ``target`` is absent from ``selected_context``. Other relation kinds remain
    source-objective bonuses and do not imply a prerequisite.
    Multiple missing imports from one candidate collapse to one guard marker.
    """
    chess = _chess_module()
    if not isinstance(source_candidates, (list, tuple)) or not 1 <= len(source_candidates) <= 8:
        raise ValueError("a semantic chess board needs one to eight source candidates")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("semantic chess seed must be an integer")
    if not isinstance(features, dict) or not isinstance(relationships, (list, tuple)):
        raise ValueError("semantic chess features and relationships have invalid types")
    if isinstance(selected_context, (str, bytes)):
        raise ValueError("selected_context must be a collection of source IDs")
    try:
        selected = {_identifier(value, "selected context ID") for value in selected_context}
    except TypeError as exc:
        raise ValueError("selected_context must be a collection of source IDs") from exc

    by_id = {}
    for candidate in source_candidates:
        if not isinstance(candidate, dict):
            raise ValueError("source candidates must be objects")
        ident = _identifier(candidate.get("id"), "candidate ID")
        if ident in by_id:
            raise ValueError(f"duplicate source candidate ID: {ident}")
        if ident in selected:
            raise ValueError(f"selected source candidate cannot also be an option: {ident}")
        feature = features.get(ident)
        if not isinstance(feature, dict):
            raise ValueError(f"missing chess features for source candidate: {ident}")
        piece_type = feature.get("piece_type")
        distance = feature.get("distance")
        if not isinstance(piece_type, int) or isinstance(piece_type, bool) or piece_type not in _CANDIDATE_PIECES:
            raise ValueError(f"invalid candidate piece type for {ident}")
        if not isinstance(distance, int) or isinstance(distance, bool) or distance not in {1, 2}:
            raise ValueError(f"invalid candidate distance for {ident}")
        by_id[ident] = (candidate, dict(feature))

    missing_edges = {ident: {} for ident in by_id}
    for edge in relationships:
        if not isinstance(edge, dict):
            raise ValueError("source relationships must be objects")
        confidence = edge.get("confidence")
        if (edge.get("kind") != "imports" or not isinstance(confidence, str)
                or confidence not in _TRUSTED_IMPORT_CONFIDENCE):
            continue
        source = edge.get("a")
        target = edge.get("b")
        if (isinstance(source, str) and source in by_id and isinstance(target, str)
                and target and target not in selected):
            # Keep the actual directed source evidence in the trace. Duplicate
            # endpoint edges do not create extra synthetic attackers.
            missing_edges[source][target] = {
                "a": source,
                "b": target,
                "kind": "imports",
                "confidence": confidence,
            }

    guarded_count = sum(bool(edges) for edges in missing_edges.values())
    # A legal side has at most 16 pieces including its king. The board also
    # carries up to eight candidate targets and the black king.
    if len(by_id) + guarded_count + 1 > 16:
        raise ValueError(
            "too many independent missing-import guards for one legal board "
            "(eight targets can carry at most seven guards)"
        )

    lane_offset = seed % len(_RAYS)
    rays = _RAYS[lane_offset:] + _RAYS[:lane_offset]
    board = chess.Board(None)
    board.turn = chess.WHITE
    board.set_piece_at(chess.D4, chess.Piece(chess.QUEEN, chess.WHITE))
    provisional = []
    occupied = {chess.D4}

    for (ident, (candidate, feature)), (dx, dy) in zip(sorted(by_id.items()), rays):
        distance = feature["distance"]
        target_file = chess.square_file(chess.D4) + dx * distance
        target_rank = chess.square_rank(chess.D4) + dy * distance
        guard_file = chess.square_file(chess.D4) + dx * (distance + 1)
        guard_rank = chess.square_rank(chess.D4) + dy * (distance + 1)
        if not all(0 <= value < 8 for value in (target_file, target_rank, guard_file, guard_rank)):
            raise ValueError(f"candidate or guard is outside the board for {ident}")
        target_square = chess.square(target_file, target_rank)
        if target_square in occupied:
            raise ValueError(f"candidate target squares collide for {ident}")
        occupied.add(target_square)
        candidate_piece_type = feature["piece_type"]
        board.set_piece_at(target_square, chess.Piece(candidate_piece_type, chess.BLACK))

        guard_square = None
        guard_piece_type = None
        dependency_edges = sorted(missing_edges[ident].values(), key=lambda edge: (edge["b"], edge.get("confidence", "")))
        if dependency_edges:
            guard_square = chess.square(guard_file, guard_rank)
            if guard_square in occupied:
                raise ValueError(f"guard square collides for {ident}")
            occupied.add(guard_square)
            guard_piece_type = chess.ROOK if dx == 0 or dy == 0 else chess.BISHOP
            board.set_piece_at(guard_square, chess.Piece(guard_piece_type, chess.BLACK))

        move = chess.Move(chess.D4, target_square)
        provisional.append({
            "id": ident,
            **feature,
            "piece": chess.piece_symbol(candidate_piece_type),
            "square": chess.square_name(target_square),
            "move": move.uci(),
            "guard": None if guard_square is None else {
                "piece": chess.piece_symbol(guard_piece_type),
                "square": chess.square_name(guard_square),
                "dependency_ids": sorted(missing_edges[ident]),
            },
            "missing_dependency_edges": dependency_edges,
        })

    # Keep the usual compact kings when possible. If an encoded candidate
    # attacks one of these squares, search deterministically for another pair
    # that is legal and leaves every offered queen capture legal.
    preferred_kings = ((chess.H1, chess.A8),)
    king_squares = list(chess.SQUARES)
    pairs = chain(preferred_kings, (
        (white, black)
        for white in king_squares
        for black in king_squares
        if (white, black) not in preferred_kings
    ))
    king_pair = None
    root_moves = [chess.Move.from_uci(item["move"]) for item in provisional]
    for white_king, black_king in pairs:
        if white_king in occupied or black_king in occupied or white_king == black_king:
            continue
        if chess.square_distance(white_king, black_king) <= 1:
            continue
        board.set_piece_at(white_king, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(black_king, chess.Piece(chess.KING, chess.BLACK))
        valid = board.is_valid() and not board.is_check()
        if valid:
            valid = all(board.is_legal(move) and board.is_capture(move) for move in root_moves)
        if valid:
            for assignment, move in zip(provisional, root_moves):
                if assignment["guard"] is None:
                    continue
                reply = chess.Move.from_uci(
                    f"{assignment['guard']['square']}{assignment['square']}"
                )
                after = board.copy(stack=False)
                after.push(move)
                if not after.is_legal(reply) or not after.is_capture(reply):
                    valid = False
                    break
        board.remove_piece_at(white_king)
        board.remove_piece_at(black_king)
        if valid:
            king_pair = (white_king, black_king)
            break

    if king_pair is None:
        raise ValueError("semantic chess encoder could not produce a valid board with all legal options")
    board.set_piece_at(king_pair[0], chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(king_pair[1], chess.Piece(chess.KING, chess.BLACK))
    if not board.is_valid():
        raise ValueError("semantic chess encoder produced an invalid position")

    guards = [
        {
            "candidate_id": item["id"],
            "square": item["guard"]["square"],
            "piece": item["guard"]["piece"],
            "dependency_ids": item["guard"]["dependency_ids"],
            "source_edges": item["missing_dependency_edges"],
        }
        for item in provisional
        if item["guard"] is not None
    ]
    legend = {
        "version": ENCODING_VERSION,
        "selected_context": sorted(selected),
        "ray_seed": seed,
        "queen_square": "d4",
        "white_king_square": chess.square_name(king_pair[0]),
        "black_king_square": chess.square_name(king_pair[1]),
        "root_choice": "capture the black piece assigned to a source candidate",
        "candidate_piece": "piece type carries the existing relative-usefulness tier",
        "missing_import_guard": (
            "one black rook or bishop per candidate with one or more explicitly confident "
            "directed imports targets absent from selected_context; this is a tactical risk "
            "hypothesis, not a claim that the source relationship is mandatory"
        ),
        "guard_collapse": "multiple missing imports from one candidate share one risk guard",
        "not_encoded": [
            "references and test_reference edges remain source-objective pair bonuses, not prerequisites",
            "token budget, pins, conflicts, and coverage remain external constraints",
            "only the root capture and the guard's immediate recapture have source meanings",
            "later Stockfish plies remain ordinary chess and do not add or evict source context",
        ],
        "guards": guards,
        "invariants": [
            "one to eight unique candidate IDs, sorted before lane assignment",
            "each root move is a legal queen capture of its assigned candidate",
            "each guard is sourced by an explicit static or local_include imports edge not satisfied by selected_context",
            "each guard can legally recapture the queen after its candidate is captured",
            "the board passes python-chess is_valid()",
        ],
    }
    return board, provisional, legend
