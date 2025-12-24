import numpy as np
import argparse
from typing import Dict, List, Tuple

from src.CPRL.env import envWrapper, set_constants
from src.CPRL.agent import make_qtable, q_update, state_index
from src.CPRL import exploration


def train_agent(
    env_obj: envWrapper, exploration_method: str, constants: Dict, seed: int = 0
) -> Tuple[np.ndarray, List[float], Dict]:

    np.random.seed(seed)

    num_state = 13 * 13 * (2 ** env_obj.item_count)
    num_action = env_obj.env.action_space.n
    q_table = make_qtable(num_state=num_state, num_action=num_action)

    rewards = []
    episode_lengths = []
    negative_rewards_count = 0

    state_coverage = set()
    position_coverage = set()

    entropy_history = []
    items_per_episode = []
    traps_per_episode = []

    # --- Exploration initialisieren ---
    if exploration_method in ["epsilon_greedy", "epsilon_greedy_count"]:
        epsilon = constants["eps_start"]

    elif exploration_method in ["softmax", "softmax_count"]:
        temperature = constants["temp_start"]

    elif exploration_method in ["ucb", "ucb_count"]:
        visit_counts_state = np.zeros(num_state)
        visit_counts_state_action = np.zeros((num_state, num_action))
        c = constants.get("ucb_c", 2.0)

    elif exploration_method in ["noisy_q", "noisy_q_count"]:
        sigma = constants.get("sigma_start", 0.5)

    if exploration_method.endswith("_count"):
        state_visit_counts = np.zeros(num_state)

    # --- Training ---
    for episode in range(constants["num_episodes"]):
        obs, _ = env_obj.reset()
        state = state_index(obs, env_obj.items_collected)

        total_reward = 0
        steps = 0
        traps_hit_count = 0

        for step in range(constants["max_steps_per_episode"]):

            # --- Action Selection ---
            if exploration_method in ["epsilon_greedy", "epsilon_greedy_count"]:
                action = exploration.epsilon_greedy(env_obj, q_table, state, epsilon)

            elif exploration_method in ["softmax", "softmax_count"]:
                action, entropy = exploration.softmax_exploration(
                    env_obj, q_table, state, temperature
                )
                entropy_history.append((episode, entropy))

            elif exploration_method in ["ucb", "ucb_count"]:
                action = exploration.ucb_exploration(
                    env_obj,
                    q_table,
                    state,
                    visit_counts_state,
                    visit_counts_state_action,
                    c,
                )
            elif exploration_method == "count_based":
                action = exploration.epsilon_greedy(env_obj, q_table, state, constants["eps_start"])


            elif exploration_method in ["noisy_q", "noisy_q_count"]:
                action = exploration.noisy_q_exploration(env_obj, q_table, state, sigma)

            # --- Environment Step ---
            next_obs, reward, terminated, truncated, info = env_obj.step(action)
            done = terminated or truncated
            next_state = state_index(next_obs, env_obj.items_collected)

            if reward < 0:
                negative_rewards_count += 1
                if "Falle" in str(info):
                    traps_hit_count += 1

            # --- Coverage ---
            state_coverage.add(state)
            pos = (int(next_obs[0]), int(next_obs[1]))
            position_coverage.add(pos)

            # --- Reward Shaping (Count-based) ---
            effective_reward = reward
            if exploration_method.endswith("_count"):
                effective_reward = exploration.count_based_exploration(
                    state,
                    next_state,
                    reward,
                    state_visit_counts,
                    constants.get("beta", 0.5),
                )

            # --- Q-Update ---
            q_update(
                q_table,
                state,
                action,
                effective_reward,
                next_state,
                constants["alpha"],
                constants["gamma"],
            )

            if exploration_method in ["ucb", "ucb_count"]:
                exploration.update_visit_counts(
                    visit_counts_state,
                    visit_counts_state_action,
                    state,
                    action,
                    next_state,
                )

            if exploration_method.endswith("_count"):
                state_visit_counts[next_state] += 1

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        # --- Episode Metrics ---
        rewards.append(total_reward)
        episode_lengths.append(steps)
        items_per_episode.append(sum(env_obj.items_collected))
        traps_per_episode.append(traps_hit_count)

        # --- Parameter Decay ---
        if exploration_method in ["epsilon_greedy", "epsilon_greedy_count"]:
            epsilon = exploration.decay_parameter(
                epsilon, constants["eps_end"], constants["eps_decay"]
            )

        elif exploration_method in ["softmax", "softmax_count"]:
            temperature = exploration.decay_parameter(
                temperature, constants["temp_end"], constants["temp_decay"]
            )

        elif exploration_method in ["noisy_q", "noisy_q_count"]:
            sigma = exploration.decay_parameter(
                sigma,
                constants.get("sigma_min", 0.01),
                constants.get("sigma_decay", 0.995),
            )

        # --- Logging ---
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards[-100:])
            print(
                f"Episode {episode + 1}/{constants['num_episodes']} | "
                f"Avg Reward: {avg_reward:.2f} | "
                f"Coverage: {len(state_coverage)}/{num_state}"
            )

    metrics = {
        "rewards": rewards,
        "episode_lengths": episode_lengths,
        "negative_rewards_count": negative_rewards_count,
        "state_coverage": len(state_coverage),
        "final_coverage_percentage": len(state_coverage) / num_state * 100,
        "grid_coverage": len(position_coverage),
        "final_grid_coverage_percentage": len(position_coverage) / (13 * 13) * 100,
        "items_per_episode": items_per_episode,
        "traps_per_episode": traps_per_episode,
    }

    if exploration_method in ["softmax", "softmax_count"]:
        metrics["entropy_history"] = entropy_history

    return q_table, rewards, metrics


def main():
    parser = argparse.ArgumentParser(description="Train Q-Learning agent")
    parser.add_argument(
        "--method",
        type=str,
        default="epsilon_greedy",
        choices=[
            "epsilon_greedy",
            "epsilon_greedy_count",
            "softmax",
            "softmax_count",
            "ucb",
            "ucb_count",
            "noisy_q",
            "noisy_q_count",
            "count_based"
            
        ],
        help="Exploration method",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")

    args = parser.parse_args()
    constants = set_constants()
    env_obj = envWrapper(render=args.render)

    print(f"Training with {args.method} exploration...\n")

    q_table, rewards, metrics = train_agent(
        env_obj, args.method, constants, seed=args.seed
    )

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)
    print(f"Method: {args.method}")
    print(f"Final Avg Reward (last 100): {np.mean(rewards[-100:]):.2f}")
    print(f"Best Episode Reward: {max(rewards):.2f}")
    print(
        f"Q-Table Coverage: {metrics['state_coverage']}/{13*13*(2**env_obj.item_count)} "
        f"({metrics['final_coverage_percentage']:.1f}%)"
    )
    print(
        f"Grid Coverage: {metrics['grid_coverage']}/169 "
        f"({metrics['final_grid_coverage_percentage']:.1f}%)"
    )
    print(f"Negative Rewards: {metrics['negative_rewards_count']}")
    print(f"Avg Items Collected (first 50): {np.mean(metrics['items_per_episode'][:50]):.1f}")
    print(f"Avg Trap Hits (first 50): {np.mean(metrics['traps_per_episode'][:50]):.1f}")

    save_path = f"logs/qtable_{args.method}_seed{args.seed}.npy"
    np.save(save_path, q_table)
    print(f"\nQ-table saved to {save_path}")

    env_obj.close()


if __name__ == "__main__":
    main()
