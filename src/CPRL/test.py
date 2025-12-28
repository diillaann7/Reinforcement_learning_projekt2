import numpy as np
import cv2
import argparse
from env import envWrapper
from agent import state_index


def test_agent(
    q_table_path: str, num_episodes: int = 100, render: bool = False, seed: int = 0
):
    np.random.seed(seed)

    # Wrapper initialisieren
    env = envWrapper(render=render)
    q_table = np.load(q_table_path)

    rewards = []
    success_count = 0
    episode_lengths = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        state = state_index(obs, env.items_collected)

        total_reward = 0
        steps = 0
        done = False

        if render and num_episodes > 1:
            print(f"\n{'='*50}")
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"{'='*50}")

        while not done:
            # Q-Table Aktion auswählen
            action = np.argmax(q_table[state])
            next_obs, reward, terminated, truncated, info = env.step(action)

            # Episode beenden, wenn terminated, truncated oder max steps erreicht
            done = terminated or truncated or (steps >= 500)

            # State aktualisieren
            state = state_index(next_obs, env.items_collected)

            total_reward += reward
            steps += 1

            # Rendering
            if render:
                env.render_with_trap()
                cv2.waitKey(50)
                
                # Print wichtige Events
                if abs(reward) > 1:
                    print(f"Step {steps:3d}: {info:20s} | "
                          f"Reward: {reward:6.1f} | "
                          f"Items: {sum(env.items_collected)}/{env.item_count}")

        rewards.append(total_reward)
        episode_lengths.append(steps)
        
        success = (sum(env.items_collected) == env.item_count)
        if success:
            success_count += 1
            
        if render:
            print(f"\nEpisode Result: Reward={total_reward:.1f}, Steps={steps}, Success={'Success' if success else 'Failure'}")

    # Warten bis eine Taste gedrückt wird, bevor das Fenster geschlossen wird
    if render:
        print("\nSimulation abgeschlossen. Drücke eine Taste, um das Fenster zu schließen...")
        cv2.waitKey(0)

    env.close()

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Episodes: {num_episodes}")
    print(f"Average Reward: {np.mean(rewards):.2f}")
    print(f"Success Rate: {success_count / num_episodes * 100:.1f}%")
    print(f"Average Episode Length: {np.mean(episode_lengths):.1f}")
    print(f"Min / Max Reward: {min(rewards):.1f} / {max(rewards):.1f}")

    return rewards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test/Visualize trained Q-Learning agent')
    parser.add_argument(
        '--qtable',
        type=str,
        default='logs/qtable_epsilon_greedy_seed0.npy',
        help='Path to Q-table file'
    )
    parser.add_argument(
        '--episodes',
        type=int,
        default=1,
        help='Number of episodes to run (default: 1 for quick visualization)'
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Enable visualization (default: False for fast evaluation)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed'
    )
    
    args = parser.parse_args()
    
    test_agent(
        q_table_path=args.qtable,   # Welcher Q-Table
        num_episodes=args.episodes, # Anzahl an Episoden
        render=args.render,         # Visualisierung an/aus
        seed=args.seed              # Welcher Seed
    )