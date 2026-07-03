from collections import deque


class HexStone:

    empty = 0
    red = -1
    blue = 1
    players = (red, blue)


class HexEnv:

    """Hex board state and rules."""

    RED = HexStone.red
    BLUE = HexStone.blue
    EMPTY = HexStone.empty

    def __init__(self, size: int = 5) -> None:

        if size < 2:
            raise ValueError("size must be at least 2")

        self.size = size
        self.board = self._empty_board()
        self.winner: int | None = None
        self.current_player = self.RED

    def _empty_board(self) -> list[list[int]]:

        return [[self.EMPTY for _ in range(self.size)] for _ in range(self.size)]

    def reset(self) -> list[list[int]]:

        self.board = self._empty_board()
        self.winner = None
        self.current_player = self.RED
        
        return self.get_state()

    def get_state(self) -> list[list[int]]:

        return [row[:] for row in self.board]

    def get_legal_moves(self) -> list[tuple[int, int]]:

        return legal_moves(self.board)

    def is_game_over(self) -> bool:
        
        return self.winner is not None or not any(
            value == self.EMPTY for row in self.board for value in row
        )

    def is_legal_move(self, row: int, col: int) -> bool:
        
        return (
            0 <= row < self.size
            and 0 <= col < self.size
            and self.board[row][col] == self.EMPTY
            and self.winner is None
        )

    def step(
        self,
        row: int,
        col: int,
        player: int,
    ) -> tuple[list[list[int]], int | None, bool]:
    
        validate_player(player)
        if not self.is_legal_move(row, col):
            raise ValueError(f"Illegal move: {(row, col)}")

        self.board[row][col] = player
        if self.check_winner(player):
            self.winner = player
            return self.get_state(), self.winner, True

        if self.is_game_over():
            return self.get_state(), None, True

        self.current_player = opponent_of(player)
        return self.get_state(), None, False

    def get_neighbors(self, row: int, col: int) -> list[tuple[int, int]]:
        return neighbors(row, col, self.size)

    def check_winner(self, player: int) -> bool:
        return has_connection(self.board, player)


def validate_player(
    player: int
) -> None:

    if player not in HexStone.players:
        raise ValueError("player must be HexEnv.RED (-1) or HexEnv.BLUE (1)")


def opponent_of(
    player: int
) -> int:

    validate_player(player)

    return HexStone.blue if player == HexStone.red else HexStone.red


def neighbors(
    row: int,
    col: int,
    size: int
) -> list[tuple[int, int]]:

    candidates = (
        (row - 1, col),
        (row - 1, col + 1),
        (row, col - 1),
        (row, col + 1),
        (row + 1, col - 1),
        (row + 1, col),
    )

    return [
        (next_row, next_col)
        for next_row, next_col in candidates
        if 0 <= next_row < size and 0 <= next_col < size
    ]


def legal_moves(
    board: list[list[int]]
) -> list[tuple[int, int]]:

    return [
        (row, col)
        for row, values in enumerate(board)
        for col, value in enumerate(values)
        if value == HexStone.empty
    ]


def start_cells(
    size: int,
    player: int
) -> list[tuple[int, int]]:

    validate_player(player)

    if player == HexStone.red:
        return [(row, 0) for row in range(size)]

    return [(0, col) for col in range(size)]


def is_goal_cell(
    row: int,
    col: int,
    size: int,
    player: int
) -> bool:

    validate_player(player)

    if player == HexStone.red:
        return col == size - 1
    
    return row == size - 1


def has_connection(
    board: list[list[int]],
    player: int
) -> bool:

    validate_player(player)
    size = len(board)
    visited: set[tuple[int, int]] = set()
    queue: deque[tuple[int, int]] = deque()

    for position in start_cells(size, player):
        row, col = position
        if board[row][col] == player:
            visited.add(position)
            queue.append(position)

    while queue:

        row, col = queue.popleft()
        if is_goal_cell(row, col, size, player):
            return True

        for position in neighbors(row, col, size):
            next_row, next_col = position
            if position in visited or board[next_row][next_col] != player:
                continue
            visited.add(position)
            queue.append(position)

    return False


def is_winning_move(
    move: tuple[int, int],
    board: list[list[int]],
    player: int,
) -> bool:

    validate_player(player)
    row, col = move
    original = board[row][col]

    if original not in (HexStone.empty, player):
        return False

    try:
        board[row][col] = player
        return has_connection(board, player)
    finally:
        board[row][col] = original


def winning_moves(
    board: list[list[int]],
    player: int
) -> list[tuple[int, int]]:

    return [
        move for move in legal_moves(board) if is_winning_move(move=move, board=board, player=player)
    ]


def connection_span(
    board: list[list[int]],
    player: int
) -> int:

    validate_player(player)
    positions = [
        (row, col)
        for row, values in enumerate(board)
        for col, value in enumerate(values)
        if value == player
    ]

    if not positions:
        return 0

    if player == HexStone.blue:
        axis = [row for row, _ in positions]
    else:
        axis = [col for _, col in positions]

    return max(axis) - min(axis)
