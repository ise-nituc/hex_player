from agent.deep_q_network import DQNConfig, ensure_model
from heuristic.mcts import HeuristicConfig
from pathlib import Path


if __name__ == "__main__":

    """Application entry point."""

    # parameters
    board_size = 5
    hidden_size = 128
    training_epochs = 10_000
    mask_mcts_iterations = 10
    target_update_interval = 25
    training_mcts_iterations = 10
    imitation_pretrain_games = 1_000
    heuristic_mcts_iterations = 10
    imitation_pretrain_epochs = 10

    dqn_config = DQNConfig(
        board_size=board_size,
        hidden_size=hidden_size,
        mask_mcts_iterations=mask_mcts_iterations,
        target_update_interval=target_update_interval,
        training_mcts_iterations=training_mcts_iterations,
        imitation_pretrain_games=imitation_pretrain_games,
        imitation_pretrain_epochs=imitation_pretrain_epochs,
        best_model_path=Path(__file__).parent / "agent" / "best_model.pt",
    )
    heuristic_config = HeuristicConfig(
        mcts_iterations=heuristic_mcts_iterations
    )
    rl_agent = ensure_model(config=dqn_config, epochs=training_epochs)

    from interface.flet import run

    run(rl_agent, heuristic_config)
