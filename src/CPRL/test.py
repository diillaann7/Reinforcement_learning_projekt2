import numpy as np
import cv2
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

        rewards.append(total_reward)
        episode_lengths.append(steps)
        if total_reward > 0:
            success_count += 1

    # Warten bis eine Taste gedrückt wird, bevor das Fenster geschlossen wird
    if render:
        print(
            "\nSimulation abgeschlossen. Drücke eine Taste, um das Fenster zu schließen..."
        )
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
    test_agent(
        q_table_path="logs/qtable_softmax_seed0.npy", num_episodes=100, render=True
    )
