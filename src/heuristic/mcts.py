from math import inf, log, sqrt
from environment.hex import (
    is_winning_move,
    has_connection,
    opponent_of,
    legal_moves,
    neighbors,
    HexEnv,
)
import random


class HeuristicConfig:

    """Monte Carlo tree search for Hex."""

    def __init__(self, mcts_iterations: int = 160) -> None:

        self.mcts_iterations = mcts_iterations


def choose_mcts_move(
    env: HexEnv,
    player: int = HexEnv.BLUE,
    iterations: int = 160,
) -> tuple[int, int] | None:
    
    available_moves = env.get_legal_moves()

    if env.is_game_over():
        return None

    board = env.get_state()
    quick_move = _quick_move(
        board=board,
        moves=available_moves,
        board_size=env.size,
        player=player,
    )

    if quick_move is not None:
        return quick_move

    root = _run_search(board, player, iterations)

    if not root["children"]:
        return _best_prior_move(board, available_moves, player)

    return max(
        root["children"],
        key=lambda child: (
            child["visits"],
            child["wins"] / child["visits"] if child["visits"] else 0,
            _move_prior(board=board, move=child["move"], player=player)
            if child["move"] is not None
            else -inf,
        ),
    )["move"]


def rank_mcts_move(
    env: HexEnv,
    player: int = HexEnv.BLUE,
    iterations: int = 160,
) -> list[tuple[tuple[int, int], float, int]]:

    available_moves = env.get_legal_moves()

    if env.is_game_over():
        return []

    board = env.get_state()
    quick_rank = _quick_rank(
        board=board,
        moves=available_moves,
        board_size=env.size,
        player=player,
    )

    if quick_rank is not None:
        return quick_rank

    search_iterations = max(iterations, min(len(available_moves), 4))
    root = _run_search(board, player, search_iterations)
    ranked_by_move: dict[tuple[int, int], tuple[tuple[int, int], float, int]] = {}
    
    for child in root["children"]:
        move = child["move"]
        if move is None:
            continue
        visits = child["visits"]
        win_rate = child["wins"] / visits if visits else 0.0
        score = win_rate + visits / max(iterations, 1) * 0.1
        score += _move_prior(board=board, move=move, player=player) * 0.001
        ranked_by_move[move] = (move, score, visits)

    for move in available_moves:
        if move in ranked_by_move:
            continue
        ranked_by_move[move] = (
            move,
            _move_prior(board=board, move=move, player=player) * 0.001,
            0,
        )

    return sorted(ranked_by_move.values(), key=lambda item: item[1], reverse=True)


def _simulate(
    board: list[list[int]],
    root_player: int,
    player_to_move: int,
) -> float:

    winner = _find_winner(board)
    current_player = player_to_move

    while winner is None:
        moves = legal_moves(board)
        if not moves:
            return _static_reward(board, root_player)

        move = _rollout_move(board, moves, current_player)
        board[move[0]][move[1]] = current_player
        winner = current_player if has_connection(board, current_player) else None
        current_player = opponent_of(current_player)

    return 1.0 if winner == root_player else 0.0


def _quick_move(
    board: list[list[int]],
    moves: list[tuple[int, int]],
    board_size: int,
    player: int,
) -> tuple[int, int] | None:

    if len(moves) == board_size * board_size:
        center = board_size // 2
        return center, center

    tactical_move = _immediate_tactical_move(board, moves, player)

    if tactical_move is not None:
        return tactical_move

    if not _player_has_stone(board, player):
        return _best_prior_move(board, moves, player)

    return None


def _quick_rank(
    board: list[list[int]],
    moves: list[tuple[int, int]],
    board_size: int,
    player: int,
) -> list[tuple[tuple[int, int], float, int]] | None:

    if len(moves) == board_size * board_size:
        center = board_size // 2
        return _prior_ranked_moves(board, moves, player, preferred=(center, center))

    tactical_move = _immediate_tactical_move(board, moves, player)

    if tactical_move is not None:
        return _prior_ranked_moves(board, moves, player, preferred=tactical_move)

    if not _player_has_stone(board, player):
        return _prior_ranked_moves(board, moves, player)

    return None


def _move_prior(
    move: tuple[int, int] | None,
    board: list[list[int]],
    player: int
) -> float:
    
    if move is None:
        return -inf

    row, col = move
    size = len(board)
    opponent = opponent_of(player)
    center = (size - 1) / 2
    center_distance = abs(row - center) + abs(col - center)
    score = (size * 2) - center_distance

    if is_winning_move(move=move, board=board, player=player):
        score += 1000
    if is_winning_move(move=move, board=board, player=player):
        score += 850

    own_neighbors = 0
    opponent_neighbors = 0
    for next_row, next_col in neighbors(row, col, size):
        if board[next_row][next_col] == player:
            own_neighbors += 1
        elif board[next_row][next_col] == opponent:
            opponent_neighbors += 1

    score += own_neighbors * 12
    score += opponent_neighbors * 5
    score += _connection_span_after_move(board=board, move=move, player=player) * 4
    score += _bridge_score(board=board, move=move, player=player) * 6

    if player == HexEnv.BLUE and row in (0, size - 1):
        score += 3
    elif player == HexEnv.RED and col in (0, size - 1):
        score += 3

    return score


def _run_search(
    board: list[list[int]],
    player: int,
    iterations: int
) -> dict:

    root = _create_node(board=board, player_to_move=player)

    for _ in range(iterations):
        node = _select_and_expand(root, player)
        reward = _simulate(
            board=[row[:] for row in node["board"]],
            player_to_move=node["player_to_move"],
            root_player=player,
        )
        _backpropagate(node, reward)

    return root


def _create_node(
    board: list[list[int]],
    player_to_move: int,
    move: tuple[int, int] | None = None,
    parent: dict | None = None,
) -> dict:

    winner = _find_winner(board)
    untried = [] if winner is not None else _ordered_moves(board, player_to_move)

    return {
        "wins": 0.0,
        "move": move,
        "board": board,
        "visits": 0,
        "parent": parent,
        "children": [],
        "untried_moves": untried,
        "player_to_move": player_to_move,        
    }


def _find_winner(
    board: list[list[int]]
) -> int | None:

    if has_connection(board, HexEnv.RED):
        return HexEnv.RED

    if has_connection(board, HexEnv.BLUE):
        return HexEnv.BLUE

    return None


def _bridge_score(
    move: tuple[int, int],
    board: list[list[int]],
    player: int
) -> int:
    
    row, col = move
    size = len(board)
    bridges = 0

    for other_row in range(max(0, row - 2), min(size, row + 3)):
        for other_col in range(max(0, col - 2), min(size, col + 3)):
            if board[other_row][other_col] != player:
                continue
            common_neighbors = set(neighbors(row, col, size)).intersection(
                neighbors(other_row, other_col, size)
            )
            if len(common_neighbors) == 2 and all(
                board[r][c] == HexEnv.EMPTY or (r, c) == move
                for r, c in common_neighbors
            ):
                bridges += 1

    return bridges


def _select_child(
    node: dict, 
    root_player: int
) -> dict:

    maximizing_root = node["player_to_move"] == root_player

    def score(child: dict) -> float:

        if child["visits"] == 0:
            return inf

        win_rate = child["wins"] / child["visits"]
        exploitation = win_rate if maximizing_root else 1 - win_rate
        exploration = sqrt(2) * sqrt(
            log(max(node["visits"], 1)) / child["visits"]
        )

        return exploitation + exploration

    return max(node["children"], key=score)


def _rollout_move(
    board: list[list[int]],
    moves: list[tuple[int, int]],
    player: int
) -> tuple[int, int]:

    tactical = _immediate_tactical_move(board, moves, player)
    if tactical is not None:
        return tactical

    scored_moves = [
        (move, _move_prior(board=board, move=move, player=player))
        for move in moves
    ]
    minimum = min(score for _, score in scored_moves)
    weights = [score - minimum + 1 for _, score in scored_moves]

    return random.choices([move for move, _ in scored_moves], weights=weights, k=1)[0]


def _static_reward(
    board: list[list[int]],
    root_player: int
) -> float:
    
    root_score = _board_influence(board, root_player)
    opponent_score = _board_influence(board, opponent_of(root_player))
    if root_score == opponent_score:
        return 0.5
    
    return 1.0 if root_score > opponent_score else 0.0


def _backpropagate(
    node: dict | None,
    reward: float
) -> None:

    while node is not None:
        node["visits"] += 1
        node["wins"] += reward
        node = node["parent"]


def _ordered_moves(
    board: list[list[int]],
    player: int,
    moves: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    available_moves = legal_moves(board) if moves is None else moves
    return sorted(
        available_moves,
        key=lambda move: _move_prior(board=board, move=move, player=player),
        reverse=True,
    )


def _board_influence(
    board: list[list[int]],
    player: int
) -> float:

    score = 0.0
    for row, values in enumerate(board):
        for col, value in enumerate(values):
            if value == player:
                score += _move_prior(board=board, move=(row, col), player=player)

    return score


def _best_prior_move(
    board: list[list[int]],
    moves: list[tuple[int, int]],
    player: int,
) -> tuple[int, int]:
    return max(
        moves,
        key=lambda move: _move_prior(board=board, move=move, player=player),
    )


def _player_has_stone(
    board: list[list[int]],
    player: int
) -> bool:

    return any(value == player for row in board for value in row)


def _select_and_expand(
    root: dict, 
    root_player: int
) -> dict:

    node = root

    while not node["untried_moves"] and node["children"]:
        node = _select_child(node, root_player)

    if not node["untried_moves"]:
        return node

    move = node["untried_moves"].pop(0)
    board = [row[:] for row in node["board"]]
    board[move[0]][move[1]] = node["player_to_move"]
    child = _create_node(
        board=board,
        player_to_move=opponent_of(node["player_to_move"]),
        parent=node,
        move=move,
    )
    node["children"].append(child)

    return child


def _prior_ranked_moves(
    board: list[list[int]],
    moves: list[tuple[int, int]],
    player: int,
    preferred: tuple[int, int] | None = None,
) -> list[tuple[tuple[int, int], float, int]]:

    ranked = []

    for move in moves:
        score = _move_prior(board=board, move=move, player=player)
        if move == preferred:
            score += 10000
        ranked.append((move, score, 0))

    return sorted(ranked, key=lambda item: item[1], reverse=True)


def _immediate_tactical_move(
    board: list[list[int]],
    moves: list[tuple[int, int]],
    player: int,
) -> tuple[int, int] | None:

    for move in _ordered_moves(board, player, moves):
        if is_winning_move(move=move, board=board, player=player):
            return move

    opponent = opponent_of(player)
    opponent_wins = [
        move for move in moves if is_winning_move(move=move, board=board, player=player)
    ]

    if opponent_wins:
        return _best_prior_move(board, opponent_wins, player)

    return None


def _connection_span_after_move(
    move: tuple[int, int],
    board: list[list[int]],
    player: int
) -> int:

    row, col = move
    rows = [row]
    cols = [col]

    for board_row, values in enumerate(board):
        for board_col, value in enumerate(values):
            if value == player:
                rows.append(board_row)
                cols.append(board_col)

    if player == HexEnv.BLUE:
        return max(rows) - min(rows)

    return max(cols) - min(cols)
