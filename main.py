import numpy as np
import argparse
from typing import Dict, List, Tuple

from src.CPRL.env import envWrapper, set_constants
from src.CPRL.agent import make_qtable, q_update, state_index
from src.CPRL import exploration


def train_agent(
    env_obj: envWrapper,
    exploration_method: str,
    constants: Dict,
    seed: int = 0
) -> Tuple[np.ndarray, List[float], Dict]:
    
    np.random.seed(seed)
    num_state=13*13*(env_obj.item_count + 1)  
    num_action=env_obj.env.action_space.n
    
    q_table = make_qtable(num_state=num_state, num_action=num_action)
    
    # Tracking metrics
    rewards = []
    episode_lengths = []
    negative_rewards_count = 0
    state_coverage = set()
    entropy_history = [] # for Softmax

    # Method initialization
    if exploration_method == "epsilon_greedy":
        epsilon = constants['eps_start']
    
    elif exploration_method == "softmax":
        temperature = constants['temp_start']

    elif exploration_method == "ucb":
        visit_counts_state = np.zeros(num_state)
        visit_counts_state_action = np.zeros((num_state, num_action))
        c = constants.get('ucb_c', 2.0)
    
    elif exploration_method == "count_based":
        state_visit_counts = np.zeros(num_state)
        beta = constants.get('beta', 0.1)
        epsilon= constants['eps_start']
    
    elif exploration_method == "noisy_q":
        sigma = constants.get('sigma_start', 0.5)

    # Combinations (later)

    # Training loop
    for episode in range(constants['num_episodes']):
        state, _ = env_obj.reset()
        state = state_index(state, env_obj.items_collected)

        total_reward = 0
        steps = 0

        for step in range(constants['max_steps_per_episode']):
            if exploration_method == "epsilon_greedy":
                action = exploration.epsilon_greedy(env_obj, q_table, state, epsilon)
    
            elif exploration_method == "softmax":
                action, entropy, = exploration.softmax_exploration(
                    env_obj, q_table, state, temperature
                )
                entropy_history.append((episode, entropy)) # episode für spätere plots

            elif exploration_method == "ucb":
                action = exploration.ucb_exploration(
                    env_obj, q_table, state, visit_counts_state, visit_counts_state_action, c
                )
            
            elif exploration_method == "count_based":
                action = exploration.epsilon_greedy(
                    env_obj, q_table, state, epsilon
                )
            
            elif exploration_method == "noisy_q":
                action = exploration.noisy_q_exploration(
                    env_obj, q_table, state, sigma
                )
            
            # Combinations (later)
            
            # Environment step
            next_state, reward, terminated, truncated, info = env_obj.step(action)
            done = terminated or truncated
            next_state_idx = state_index(next_state, env_obj.items_collected)

            # track negative rewards
            if reward < 0:
                negative_rewards_count += 1
            
            # track state coverage
            state_coverage.add(state)

            # reward modification (for count-based methods)
            effective_reward = reward

            if exploration_method == "count_based":
                effective_reward = exploration.count_based_exploration(
                    state, next_state_idx, reward, state_visit_counts, beta
                )

            elif exploration_method in ["ucb_count", "softmax_count", "noisy_q_count"]:
                effective_reward = exploration.count_based_exploration(
                    state, next_state_idx, reward, state_visit_counts, beta
                )


            # Q-Learning update
            q_update(q_table, state, action, effective_reward, next_state_idx, constants['alpha'], constants['gamma'])

            # Update counters
            if exploration_method in ["ucb", "ucb_count"]:
                exploration.update_visit_counts(
                    visit_counts_state, visit_counts_state_action,
                    state, action, next_state_idx
                )
            
            if exploration_method in ["count_based", "ucb_count", "softmax_count", "noisy_q_count"]:
                state_visit_counts[next_state_idx] += 1

            # Update state
            state = next_state_idx
            total_reward += reward # track original reward (not the modified one)
            steps += 1

            if done:
                break

        # Episode finished
        rewards.append(total_reward)
        episode_lengths.append(steps)

        # Parameter deay
        if exploration_method == "epsilon_greedy":
            epsilon = exploration.decay_parameter(
                epsilon, constants['eps_end'], constants['eps_decay']
            )
        
        elif exploration_method == "softmax" or exploration_method == "softmax_count":
            temperature = exploration.decay_parameter(
                temperature,
                constants['temp_end'],
                constants['temp_decay']
            )
        elif exploration_method == "noisy_q" or exploration_method == "noisy_q_count":
            sigma = exploration.decay_parameter(
                sigma,
                constants.get('sigma_min', 0.01),
                constants.get('sigma_decay', 0.995)
            )
        elif exploration_method == "count_based":
            epsilon = exploration.decay_parameter(
                epsilon, constants['eps_end'], constants['eps_decay']
            )

        # printing
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards[-100:])
            print(f"Episode {episode+1}/{constants['num_episodes']} | "
                  f"Avg Reward: {avg_reward:2f} | "
                  f"Coverage: {len(state_coverage)}/{num_state}")
        
    # compile metrics
    metrics = {
        'rewards': rewards,
        'episode_lengths': episode_lengths,
        'negative_rewards_count': negative_rewards_count,
        'state_coverage': len(state_coverage),
        'final_coverage_percentage': len(state_coverage) / num_state * 100
    }

    if exploration_method in ["softmax", "softmax_count"]:
        metrics['entropy_history'] = entropy_history

    return q_table, rewards, metrics

def main():
    # Main entry point
    parser = argparse.ArgumentParser(description='Train Q-Learning agent')
    parser.add_argument(
        '--method',
        type=str,
        default='epsilon_greedy',
        choices=[
            'epsilon_greedy', 'softmax', 'ucb', 'count_based', 'noisy_q',
            'ucb_count', 'softmax_count', 'noisy_q_count'
        ],
        help='Exploration method to use'
    )
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--render', action='store_true', help='Render environment')
        
    args = parser.parse_args()
        
    # Setup
    constants = set_constants()
    env_obj = envWrapper(render=args.render)
        
    print(f"Training with {args.method} exploration...")
    print(f"Hyperparameters: {constants}\n")
        
    # Train
    q_table, rewards, metrics = train_agent(
        env_obj, args.method, constants, seed=args.seed
    )
        
    # Results
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Method: {args.method}")
    print(f"Final Average Reward (last 100): {np.mean(rewards[-100:]):.2f}")
    print(f"Best Episode Reward: {max(rewards):.2f}")
    print(f"State Coverage: {metrics['state_coverage']}/{13*13} "
        f"({metrics['final_coverage_percentage']:.1f}%)")
    print(f"Negative Rewards: {metrics['negative_rewards_count']}")
    
    # Save Q-table
    save_path = f"logs/qtable_{args.method}_seed{args.seed}.npy"
    np.save(save_path, q_table)
    print(f"\nQ-table saved to {save_path}")
        
    env_obj.close()

if __name__ == "__main__":
    main()

