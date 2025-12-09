import numpy as np
from env import envWrapper
from agent import state_index
# visualize trained agent
def visualize(q_table_path):
    q_table = np.load(q_table_path)
    
    env = envWrapper(render=True)
    obs, info = env.reset()
    state = state_index(obs)

    done = False
    total_reward = 0

    while not done:
        # Best action according to Q
        action = np.argmax(q_table[state])

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        state = state_index(obs)
        total_reward += reward

        env.render_with_trap()

    print("Total reward:", total_reward)
    env.close()

if __name__ == "__main__":
    visualize("logs/qtable_epsilon_greedy_seed0.npy")
