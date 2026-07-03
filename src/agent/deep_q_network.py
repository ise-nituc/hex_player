from torch.nn.utils import clip_grad_norm_
from heuristic.mcts import rank_mcts_move
from heuristic import choose_mcts_move
from heapq import heappop, heappush
from collections import deque
from environment.hex import (
    connection_span,
    winning_moves,
    is_goal_cell,
    opponent_of,
    start_cells,
    neighbors,
    HexEnv,
)
import torch.optim as optim
from pathlib import Path
import torch.nn as nn
import pathlib
import random
import torch
import os


class DQNConfig:

    """DQN player and training helpers."""

    def __init__(
        self,
        board_size: int = 5,
        hidden_size: int = 128,
        q_score_weight: float = 0.28,
        best_model_path: Path = Path(__file__).parent / "best_model.pt",
        search_score_weight: float = 0.72,
        mask_mcts_iterations: int = 10,
        position_gain_reward: float = 0.08,
        active_threat_penalty: float = 0.15,
        target_update_interval: int = 25,
        threat_reduction_reward: float = 0.05,
        training_mcts_iterations: int = 10,
        imitation_pretrain_games: int = 1_000,
        imitation_pretrain_epochs: int = 5,
        non_terminal_move_penalty: float = 0.01,
        training_progress_interval: int = 25,
        checkpoint_evaluation_games: int = 12,
        inference_mcts_iteration_floor: int = 80,
        checkpoint_evaluation_interval: int = 100,
        checkpoint_evaluation_mcts_iterations: int = 24,
    ) -> None:

        self.board_size = board_size
        self.hidden_size = hidden_size
        self.q_score_weight = q_score_weight
        self.best_model_path = best_model_path
        self.search_score_weight = search_score_weight
        self.mask_mcts_iterations = mask_mcts_iterations
        self.position_gain_reward = position_gain_reward
        self.active_threat_penalty = active_threat_penalty
        self.target_update_interval = target_update_interval
        self.threat_reduction_reward = threat_reduction_reward
        self.training_mcts_iterations = training_mcts_iterations
        self.imitation_pretrain_games = imitation_pretrain_games
        self.imitation_pretrain_epochs = imitation_pretrain_epochs
        self.non_terminal_move_penalty = non_terminal_move_penalty
        self.training_progress_interval = training_progress_interval
        self.checkpoint_evaluation_games = checkpoint_evaluation_games
        self.inference_mcts_iteration_floor = inference_mcts_iteration_floor
        self.checkpoint_evaluation_interval = checkpoint_evaluation_interval
        self.checkpoint_evaluation_mcts_iterations = checkpoint_evaluation_mcts_iterations
        self.n_actions = self.board_size * self.board_size
        self.input_size = self.n_actions * 2


class Transition:

    def __init__(
        self,
        done: bool,
        state: list[float],
        action: int,
        reward: float,
        next_mask: list[bool],
        next_state: list[float],
    ) -> None:

        self.done = done
        self.state = state
        self.action = action
        self.reward = reward
        self.next_mask = next_mask
        self.next_state = next_state     


class DeepQNetwork:

    def __init__(
        self,
        config: DQNConfig,
        seed: int = 7,
        gamma: float = 0.94,
        alpha: float = 0.003,
        epsilon: float = 1.0,
        batch_size: int = 32,
        memory_size: int = 6000,
        epsilon_min: float = 0.06,
        epsilon_decay: float = 0.992,
    ) -> None:

        self.gamma = gamma
        self.alpha = alpha
        self.config = config
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.learn_step_counter = 0
        self.target_update_interval = config.target_update_interval

        self.memory = _ReplayBuffer(memory_size)
        self.random = random.Random(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_network = _QNetwork(
            config.n_actions,
            config.board_size,
            config.hidden_size,
        ).to(self.device)
        self.target_network = _QNetwork(
            config.n_actions,
            config.board_size,
            config.hidden_size,
        ).to(self.device)
        self.target_network.load_state_dict(self.policy_network.state_dict())
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=alpha)
        self.loss_fn = nn.SmoothL1Loss()

    def choose_action(
        self,
        observation: list[float],
        valid_actions_mask: list[bool],
        exploit: bool = False,
    ) -> int:

        valid_actions = [idx for idx, valid in enumerate(valid_actions_mask) if valid]
        if not valid_actions:
            valid_actions = list(range(self.config.n_actions))

        if not exploit and self.random.random() < self.epsilon:
            action = self.random.choice(valid_actions)
        else:
            with torch.no_grad():
                state = self._state_tensor(observation).unsqueeze(0)
                q_values = self.policy_network(state).squeeze(0)
                mask = torch.tensor(
                    valid_actions_mask,
                    dtype=torch.bool,
                    device=self.device,
                )
                action = self._masked_greedy_action(mask=mask, q_values=q_values)

        if not exploit:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return action

    def remember(
        self,
        done: bool,
        state: list[float],
        action: int,
        reward: float,
        next_state: list[float],
        next_valid_actions: list[bool],
    ) -> None:
        
        self.memory.store(
            Transition(
                state=state[:],
                action=int(action),
                reward=float(reward),
                next_state=next_state[:],
                done=bool(done),
                next_mask=next_valid_actions[:],
            )
        )

    def learn(self) -> None:

        if not self.memory.ready(self.batch_size):
            return

        batch = self.memory.sample(self.batch_size, self.random)
        states = self._batch_state_tensor([transition.state for transition in batch])
        actions = torch.tensor(
            [transition.action for transition in batch],
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.tensor(
            [transition.reward for transition in batch],
            dtype=torch.float32,
            device=self.device,
        )
        next_states = self._batch_state_tensor(
            [transition.next_state for transition in batch]
        )
        dones = torch.tensor(
            [transition.done for transition in batch],
            dtype=torch.float32,
            device=self.device,
        )
        next_masks = torch.tensor(
            [transition.next_mask for transition in batch],
            dtype=torch.bool,
            device=self.device,
        )
        selected_q_values = (
            self.policy_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        )

        with torch.no_grad():
            next_policy_q = self.policy_network(next_states)
            min_q_value = torch.finfo(next_policy_q.dtype).min
            masked_next_policy_q = next_policy_q.masked_fill(
                ~next_masks,
                min_q_value,
            )
            next_actions = masked_next_policy_q.argmax(dim=1)

            next_target_q = self.target_network(next_states)
            next_q_values = next_target_q.gather(
                1,
                next_actions.unsqueeze(1),
            ).squeeze(1)
            no_valid_future = next_masks.sum(dim=1) == 0
            next_q_values = torch.where(
                no_valid_future,
                torch.zeros_like(next_q_values),
                next_q_values,
            )
            targets = rewards + self.gamma * (1 - dones) * next_q_values

        loss = self.loss_fn(selected_q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.policy_network.parameters(), 1.0)
        self.optimizer.step()

        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.policy_network.state_dict())

    def save(self, path: Path) -> None:

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self, path)

    def load(path: Path) -> "DeepQNetwork":

        map_location = "cuda" if torch.cuda.is_available() else "cpu"
        
        try:
            with _checkpoint_path_compatibility():
                try:
                    model = torch.load(
                        path,
                        map_location=map_location,
                        weights_only=False,
                    )
                except TypeError:
                    model = torch.load(
                        path,
                        map_location=map_location,
                    )
        except Exception as error:
            raise ValueError(
                "saved file is not a trained DeepQNetwork model"
            ) from error

        if not isinstance(model, DeepQNetwork):
            raise ValueError("saved model is not a DeepQNetwork instance")
        if not hasattr(model, "config"):
            raise ValueError("saved model does not include DQNConfig")
        _fill_missing_config_defaults(model.config)
        model.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.policy_network.to(model.device)
        model.target_network.to(model.device)
        model.loss_fn = nn.SmoothL1Loss()
        
        return model

    def _masked_greedy_action(
        self,
        mask: torch.Tensor,
        q_values: torch.Tensor,
    ) -> int:
        
        if not mask.any().item():
            return int(q_values.argmax().item())

        masked_q = q_values.clone()
        masked_q = masked_q.masked_fill(~mask, torch.finfo(masked_q.dtype).min)

        return int(masked_q.argmax().item())

    def _state_tensor(
        self,
        state: list[float]
    ) -> torch.Tensor:
        
        return torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).view(2, self.config.board_size, self.config.board_size)

    def _batch_state_tensor(
        self,
        states: list[list[float]]
    ) -> torch.Tensor:
        
        return torch.tensor(
            states,
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 2, self.config.board_size, self.config.board_size)


class _ReplayBuffer:

    def __init__(self, max_size: int) -> None:
        self.buffer: deque[Transition] = deque(maxlen=max_size)

    def store(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def ready(self, batch_size: int) -> bool:
        return len(self.buffer) >= batch_size

    def sample(self, batch_size: int, random_source: random.Random) -> list[Transition]:
        return random_source.sample(list(self.buffer), batch_size)


class _QNetwork(nn.Module):

    def __init__(
        self,
        n_actions: int,
        board_size: int,
        hidden_size: int,
    ) -> None:
        
        super().__init__()
        self.board_size = board_size
        self.hidden_size = hidden_size
        self.n_actions = n_actions
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 4, kernel_size=3, padding=1),
            nn.LeakyReLU(),
        )
        self.fc_input_size = 4 * board_size * board_size
        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_size, hidden_size),
            nn.Sigmoid(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(
        self,
        state: torch.Tensor
    ) -> torch.Tensor:
    
        conv_out = self.conv(state)
        flat = conv_out.view(-1, self.fc_input_size)
    
        return self.fc(flat)


class _CheckpointPathCompatibility:

    def __enter__(self) -> None:

        self.original_posix_path = pathlib.PosixPath
        self.original_windows_path = pathlib.WindowsPath
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath

    def __exit__(
        self,
        _error: object,
        _traceback: object,
        _error_type: object,
    ) -> None:
        pathlib.PosixPath = self.original_posix_path
        pathlib.WindowsPath = self.original_windows_path


def load_model(
    path: Path
) -> DeepQNetwork | None:
    
    if not path.exists():
        return None

    return DeepQNetwork.load(path)


def train_model(
    config: DQNConfig,
    epochs: int
) -> DeepQNetwork:

    print(f"RL model not found. Training DQN for {epochs} epochs...")
    random.seed(7)
    agent = DeepQNetwork(config)
    _pretrain_from_heuristic(agent)
    wins = 0
    recent_results: deque[int] = deque(maxlen=100)
    best_evaluation_win_rate = -1.0

    for epoch in range(1, epochs + 1):
        winner = _run_training_episode(agent)
        won = winner == HexEnv.BLUE
        if won:
            wins += 1
        recent_results.append(1 if won else 0)

        if (
            epoch % config.training_progress_interval == 0
            or epoch == epochs
        ):
            win_rate = wins / epoch
            recent_win_rate = sum(recent_results) / len(recent_results)
            print(
                f"DQN training {epoch}/{epochs} "
                f"epsilon={agent.epsilon:.3f} "
                f"win_rate={win_rate:.2f} recent={recent_win_rate:.2f}"
            )

        if (
            epoch % config.checkpoint_evaluation_interval == 0
            or epoch == epochs
        ):
            evaluation_win_rate = _evaluate_agent(
                agent,
                games=config.checkpoint_evaluation_games,
                opponent_iterations=config.checkpoint_evaluation_mcts_iterations,
            )
            print(
                f"DQN evaluation {epoch}/{epochs} "
                f"win_rate={evaluation_win_rate:.2f}"
            )

            if evaluation_win_rate > best_evaluation_win_rate:
                best_evaluation_win_rate = evaluation_win_rate
                agent.save(config.best_model_path)
                print(
                    f"DQN best checkpoint saved to {config.best_model_path} "
                    f"(evaluation={best_evaluation_win_rate:.2f})"
                )

    if config.best_model_path.exists():
        print(f"DQN best model available at {config.best_model_path}")
        return DeepQNetwork.load(config.best_model_path)

    agent.save(config.best_model_path)
    print(f"DQN best model saved to {config.best_model_path}")

    return agent


def encode_state(
    env: HexEnv,
    player: int = HexEnv.BLUE
) -> list[float]:

    opponent = opponent_of(player)
    board_size = env.size
    own_by_action = [0.0] * (board_size * board_size)
    opponent_by_action = [0.0] * (board_size * board_size)

    for row, values in enumerate(env.board):
        for col, value in enumerate(values):
            agent_position = real_to_agent_position((row, col), player, board_size)
            action = position_to_action(agent_position, board_size)
            if value == player:
                own_by_action[action] = 1.0
            elif value == opponent:
                opponent_by_action[action] = 1.0

    return own_by_action + opponent_by_action


def ensure_model(
    config: DQNConfig,
    epochs: int
) -> DeepQNetwork:

    if config.best_model_path.exists():
        print(f"Existing best DQN model found: {config.best_model_path}")
        try:
            model = DeepQNetwork.load(config.best_model_path)
            if not _same_config(config=config, saved_config=model.config):
                raise ValueError("saved best model config does not match main.py")
            model.config = config
            return model
        except ValueError as error:
            print(f"Ignoring invalid best DQN checkpoint: {error}")

    return train_model(config=config, epochs=epochs)


def choose_rl_move(
    env: HexEnv,
    agent: DeepQNetwork | None = None,
    player: int = HexEnv.BLUE,
) -> tuple[int, int] | None:
    
    moves = env.get_legal_moves()
    if env.is_game_over():
        return None

    if agent is None:
        return choose_mcts_move(env, player)

    forced_move = _forced_tactical_move(
        env,
        player,
        agent.config.inference_mcts_iteration_floor,
    )
    if forced_move is not None:
        return forced_move

    state = encode_state(env, player)
    move = _choose_model_move(env, agent, state, player)
    if env.is_legal_move(*move):
        return move

    return _fallback_move(env, agent, player, moves)


def mcts_action_mask(
    env: HexEnv,
    config: DQNConfig,
    player: int = HexEnv.BLUE,
    leeway: float = 0.18,
    minimum_actions: int = 4,
) -> list[bool]:
    
    legal_mask = legal_action_mask(env, config, player)
    ranked = rank_mcts_move(
        env,
        player,
        iterations=config.mask_mcts_iterations,
    )

    if not ranked:
        return legal_mask

    allowed = set(_competitive_moves(ranked, leeway, minimum_actions))

    mask = [False] * config.n_actions
    for move in allowed:
        agent_position = real_to_agent_position(move, player, config.board_size)
        action = position_to_action(agent_position, config.board_size)
        if legal_mask[action]:
            mask[action] = True

    return mask if any(mask) else legal_mask


def legal_action_mask(
    env: HexEnv,
    config: DQNConfig,
    player: int,
) -> list[bool]:
    
    board_size = config.board_size
    mask = [False] * config.n_actions
    
    for row, col in env.get_legal_moves():
        agent_position = real_to_agent_position((row, col), player, board_size)
        mask[position_to_action(agent_position, board_size)] = True
    
    return mask


def position_to_action(
    move: tuple[int, int],
    board_size: int
) -> int:

    row, col = move

    return row * board_size + col


def action_to_position(
    action: int,
    board_size: int
) -> tuple[int, int]:
    
    return divmod(action, board_size)


def real_to_agent_position(
    move: tuple[int, int],
    player: int,
    board_size: int,
) -> tuple[int, int]:
    
    row, col = move
    
    if player == HexEnv.BLUE:
        return row, col
    if player == HexEnv.RED:
        return col, board_size - 1 - row
    
    raise ValueError("player must be HexEnv.RED (-1) or HexEnv.BLUE (1)")


def agent_to_real_position(
    move: tuple[int, int],
    player: int,
    board_size: int,
) -> tuple[int, int]:
    
    row, col = move
    
    if player == HexEnv.BLUE:
        return row, col
    if player == HexEnv.RED:
        return board_size - 1 - col, row
    
    raise ValueError("player must be HexEnv.RED (-1) or HexEnv.BLUE (1)")


def _same_config(
    config: DQNConfig,
    saved_config: object,
) -> bool:
    
    compatibility_fields = (
        "n_actions",
        "input_size",
        "board_size",
        "hidden_size",
        "mask_mcts_iterations",
        "target_update_interval",
        "imitation_pretrain_games",
        "training_mcts_iterations",
        "imitation_pretrain_epochs",
    )
    for name in compatibility_fields:
        value = getattr(config, name)
        if getattr(saved_config, name, None) != value:
            return False

    return True


def _fallback_move(
    env: HexEnv,
    agent: DeepQNetwork,
    player: int,
    legal_moves: list[tuple[int, int]],
) -> tuple[int, int]:
    
    ranked = rank_mcts_move(
        env,
        player,
        iterations=agent.config.mask_mcts_iterations,
    )
    
    return ranked[0][0] if ranked else legal_moves[0]


def _evaluate_agent(
    agent: DeepQNetwork,
    games: int,
    opponent_iterations: int,
) -> float:
    
    if games <= 0:
        return 0.0

    wins = 0
    was_training = agent.policy_network.training
    agent.policy_network.eval()

    try:
        for _ in range(games):
            env = HexEnv(size=agent.config.board_size)
            player = HexEnv.RED

            while not env.is_game_over():
                if player == HexEnv.BLUE:
                    move = choose_rl_move(env, agent, HexEnv.BLUE)
                else:
                    move = choose_mcts_move(
                        env,
                        HexEnv.RED,
                        iterations=opponent_iterations,
                    )

                if move is None:
                    break

                _, winner, done = env.step(*move, player)
                if done:
                    if winner == HexEnv.BLUE:
                        wins += 1
                    break
                player = opponent_of(player)
    finally:
        if was_training:
            agent.policy_network.train()

    return wins / games


def _position_value(
    env: HexEnv,
    player: int
) -> float:

    opponent = opponent_of(player)
    board = env.board
    own_count = sum(value == player for row in board for value in row)
    opponent_count = sum(value == opponent for row in board for value in row)
    own_cost = _connection_cost(board, player)
    opponent_cost = _connection_cost(board, opponent)
    if own_cost == float("inf"):
        own_cost = env.size * env.size
    if opponent_cost == float("inf"):
        opponent_cost = env.size * env.size

    return (
        opponent_cost
        - own_cost
        + 0.1 * (own_count - opponent_count)
        + 0.25 * (connection_span(board, player) - connection_span(board, opponent))
    )


def _connection_cost(
    board: list[list[int]],
    player: int
) -> float:

    size = len(board)
    opponent = opponent_of(player)
    distances = [[float("inf") for _ in range(size)] for _ in range(size)]
    heap: list[tuple[float, int, int]] = []

    for row, col in start_cells(size, player):
        value = board[row][col]
        if value == opponent:
            continue
        cost = 0.0 if value == player else 1.0
        distances[row][col] = cost
        heappush(heap, (cost, row, col))

    while heap:
        cost, row, col = heappop(heap)
        if cost != distances[row][col]:
            continue
        if is_goal_cell(row, col, size, player):
            return cost

        for next_row, next_col in neighbors(row, col, size):
            value = board[next_row][next_col]
            if value == opponent:
                continue

            next_cost = cost + (0.0 if value == player else 1.0)
            if next_cost < distances[next_row][next_col]:
                distances[next_row][next_col] = next_cost
                heappush(heap, (next_cost, next_row, next_col))

    return float("inf")


def _move_from_action(
    action: int,
    player: int,
    board_size: int
) -> tuple[int, int]:
    
    return agent_to_real_position(
        action_to_position(action, board_size),
        player,
        board_size,
    )


def _normalize_scores(
    scores: list[float]
) -> list[float]:

    if not scores:
        return []

    minimum = min(scores)
    maximum = max(scores)
    if maximum == minimum:
        return [0.5 for _ in scores]
    
    return [(score - minimum) / (maximum - minimum) for score in scores]


def _blue_move_reward(
    env: HexEnv,
    config: DQNConfig,
    value_before_move: float,
    red_threats_before_move: int,
) -> float:

    value_after_move = _position_value(env, HexEnv.BLUE)
    red_threats_after_move = len(winning_moves(env.board, HexEnv.RED))
    reward = config.position_gain_reward * (
        value_after_move - value_before_move
    )
    reward += config.threat_reduction_reward * (
        red_threats_before_move - red_threats_after_move
    )
    if red_threats_after_move:
        reward -= config.active_threat_penalty

    return reward


def _choose_model_move(
    env: HexEnv,
    agent: DeepQNetwork,
    state: list[float],
    player: int,
) -> tuple[int, int]:
    
    ranked = rank_mcts_move(
        env,
        player,
        iterations=max(
            agent.config.mask_mcts_iterations,
            agent.config.inference_mcts_iteration_floor,
        ),
    )

    if ranked:
        return _choose_search_guided_rl_move(agent, state, ranked, player)

    mask = legal_action_mask(env, agent.config, player)
    action = agent.choose_action(state, mask, exploit=True)

    return _move_from_action(action, player, agent.config.board_size)


def _competitive_moves(
    ranked: list[tuple[tuple[int, int], float, int]],
    leeway: float,
    minimum_actions: int,
) -> list[tuple[int, int]]:
    
    if not ranked:
        return []

    best_score = ranked[0][1]
    tolerance = max(abs(best_score) * leeway, leeway)
    keep_count = min(len(ranked), max(minimum_actions, int(len(ranked) * leeway)))

    candidates = [
        move for move, score, _ in ranked if score >= best_score - tolerance
    ]
    
    for move, _, _ in ranked[:keep_count]:
        if move not in candidates:
            candidates.append(move)
    
    return candidates


def _first_valid_action(
    mask: list[bool]
) -> int:

    for action, valid in enumerate(mask):
        if valid:
            return action

    return 0


def _play_heuristic_move(
    env: HexEnv,
    player: int,
    iterations: int,
) -> int | None:
    
    move = choose_mcts_move(env, player, iterations=iterations)
    if move is None:
        return env.winner

    _, winner, _ = env.step(*move, player)

    return winner


def _forced_tactical_move(
    env: HexEnv,
    player: int,
    inference_mcts_iteration_floor: int,
) -> tuple[int, int] | None:
    
    immediate_wins = winning_moves(env.board, player)
    if immediate_wins:
        return immediate_wins[0]

    opponent_winning_moves = winning_moves(env.board, opponent_of(player))
    if not opponent_winning_moves:
        return None

    ranked = rank_mcts_move(
        env,
        player,
        iterations=max(inference_mcts_iteration_floor, 1),
    )
    opponent_threats = set(opponent_winning_moves)
    for move, _, _ in ranked:
        if move in opponent_threats:
            return move
    
    return opponent_winning_moves[0]


def _run_training_episode(
    agent: DeepQNetwork
) -> int | None:
    
    env = HexEnv(size=agent.config.board_size)
    winner = _play_heuristic_move(
        env,
        HexEnv.RED,
        agent.config.training_mcts_iterations,
    )
    done = winner is not None

    while not done:
        state = encode_state(env, HexEnv.BLUE)
        mask = mcts_action_mask(env, agent.config, HexEnv.BLUE)
        value_before_move = _position_value(env, HexEnv.BLUE)
        red_threats_before_move = len(winning_moves(env.board, HexEnv.RED))
        action, row, col = _choose_training_action(env=env, mask=mask, agent=agent, state=state)

        _, winner, done = env.step(row, col, HexEnv.BLUE)
        reward = _blue_move_reward(
            env,
            agent.config,
            value_before_move,
            red_threats_before_move,
        )

        if winner == HexEnv.BLUE:
            reward = 1.0
        elif not done:
            winner = _play_heuristic_move(
                env,
                HexEnv.RED,
                agent.config.training_mcts_iterations,
            )
            done = env.is_game_over()
            if winner == HexEnv.RED:
                reward = -1.0
            elif done:
                reward = 0.0
            else:
                reward -= agent.config.non_terminal_move_penalty

        next_state = encode_state(env, HexEnv.BLUE)
        next_mask = (
            mcts_action_mask(env, agent.config, HexEnv.BLUE)
            if not done
            else [False] * agent.config.n_actions
        )
        agent.remember(done, state, action, reward, next_state, next_mask)
        agent.learn()

    return winner


def _search_candidate_moves(
    ranked: list[tuple[tuple[int, int], float, int]],
    leeway: float = 0.22,
    minimum_actions: int = 5,
) -> list[tuple[int, int]]:
    
    return _competitive_moves(ranked, leeway, minimum_actions)


def _choose_training_action(
    env: HexEnv,
    mask: list[bool],
    agent: DeepQNetwork,
    state: list[float],
) -> tuple[int, int, int]:
    
    action = agent.choose_action(state, mask)
    row, col = _move_from_action(action, HexEnv.BLUE, agent.config.board_size)
    if env.is_legal_move(row, col):
        return action, row, col

    action = _first_valid_action(legal_action_mask(env, agent.config, HexEnv.BLUE))
    row, col = _move_from_action(action, HexEnv.BLUE, agent.config.board_size)
    
    return action, row, col


def _pretrain_from_heuristic(
    agent: DeepQNetwork
) -> None:

    if agent.config.imitation_pretrain_games <= 0:
        return

    examples: list[tuple[list[float], int]] = []
    for _ in range(agent.config.imitation_pretrain_games):
        env = HexEnv(size=agent.config.board_size)
        winner = _play_heuristic_move(
            env,
            HexEnv.RED,
            agent.config.training_mcts_iterations,
        )

        while not env.is_game_over():
            move = choose_mcts_move(
                env,
                HexEnv.BLUE,
                iterations=agent.config.training_mcts_iterations,
            )
            if move is None:
                break

            state = encode_state(env, HexEnv.BLUE)
            action = position_to_action(
                real_to_agent_position(move, HexEnv.BLUE, agent.config.board_size),
                agent.config.board_size,
            )
            examples.append((state, action))

            _, winner, done = env.step(*move, HexEnv.BLUE)
            if done:
                break

            winner = _play_heuristic_move(
                env,
                HexEnv.RED,
                agent.config.training_mcts_iterations,
            )

    if not examples:
        return

    print(
        f"DQN imitation pretraining on {len(examples)} heuristic examples "
        f"for {agent.config.imitation_pretrain_epochs} epochs..."
    )

    loss_fn = nn.CrossEntropyLoss()

    for _ in range(agent.config.imitation_pretrain_epochs):
        agent.random.shuffle(examples)
        for offset in range(0, len(examples), agent.batch_size):
            batch = examples[offset : offset + agent.batch_size]
            states = agent._batch_state_tensor([state for state, _ in batch])
            actions = torch.tensor(
                [action for _, action in batch],
                dtype=torch.long,
                device=agent.device,
            )
            logits = agent.policy_network(states)
            loss = loss_fn(logits, actions)
            agent.optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(agent.policy_network.parameters(), 1.0)
            agent.optimizer.step()

    agent.target_network.load_state_dict(agent.policy_network.state_dict())


def _fill_missing_config_defaults(
    config: object
) -> None:

    default_config = DQNConfig(board_size=getattr(config, "board_size", 5))

    for name, value in default_config.__dict__.items():
        if name in ("n_actions", "input_size"):
            continue
        if not hasattr(config, name):
            setattr(config, name, value)

    config.n_actions = config.board_size * config.board_size
    config.input_size = config.n_actions * 2


def _choose_search_guided_rl_move(
    agent: DeepQNetwork,
    state: list[float],
    ranked: list[tuple[tuple[int, int], float, int]],
    player: int,
) -> tuple[int, int]:
    
    candidate_moves = _search_candidate_moves(ranked)
    
    if not candidate_moves:
        return ranked[0][0]

    with torch.no_grad():
        q_values = agent.policy_network(
            agent._state_tensor(state).unsqueeze(0)
        ).squeeze(0)

    candidate_actions = [
        position_to_action(
            real_to_agent_position(move, player, agent.config.board_size),
            agent.config.board_size,
        )
        for move in candidate_moves
    ]
    q_scores = [float(q_values[action].item()) for action in candidate_actions]
    normalized_q = _normalize_scores(q_scores)

    search_scores_by_move = {move: score for move, score, _ in ranked}
    search_scores = [search_scores_by_move[move] for move in candidate_moves]
    normalized_search = _normalize_scores(search_scores)

    best_index = max(
        range(len(candidate_moves)),
        key=lambda index: (
            agent.config.search_score_weight * normalized_search[index]
            + agent.config.q_score_weight * normalized_q[index],
            normalized_search[index],
            normalized_q[index],
        ),
    )
    
    return candidate_moves[best_index]


def _checkpoint_path_compatibility(
) -> _CheckpointPathCompatibility:
 
    return _CheckpointPathCompatibility()
