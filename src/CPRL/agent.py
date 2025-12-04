from stable_baselines3 import PPO
from gymnasium import Env
import numpy as np

def initialize_agent_policy(env: Env):
    """
        This function initilizes the object that serves a policy. We use a policy from stablebaselines3.
        Feel free to replace the policy and tweak hyperparameters if needed.
    """
    model = PPO("MlpPolicy", env)
    
    return model

def state_index(obs):
    x,y=obs[0],obs[1]
    return x+y*13

#make the Q-Table
def make_qtable(num_state, num_action):
    qtable = np.zeros((num_state, num_action))
    return qtable

def q_update(q_table, state, action, reward, next_state, alpha, gamma):
    best_next = np.max(q_table[next_state])
    q_table[state, action] += alpha * (reward + gamma * best_next - q_table[state, action])
    return q_table
