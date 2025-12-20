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

def state_index(obs, items_collected=0, grid_width: int = 13) -> int:
    """
    Berechnet den Index in der Q-Table:
    state = x + y*grid_width + items_collected * (grid_width*grid_width)
    """
    if isinstance(obs, np.ndarray): 
        x, y = int(obs[0]), int(obs[1])
    else:
        x, y = obs
        
    items_collected = min(items_collected, 12)  # Maximal 12 Items
    return x + y * grid_width + items_collected * (grid_width * grid_width)



def make_qtable(num_state: int, num_action: int) -> np.ndarray:
    qtable = np.zeros((num_state, num_action))
    return qtable

def q_update(q_table, state: int, action: int, reward: float, 
            next_state: int, alpha: float, gamma: float) -> np.ndarray:
    best_next_q = np.max(q_table[next_state])
    td_target = reward + gamma * best_next_q
    td_error = td_target - q_table[state, action]
    q_table[state, action] += alpha * td_error
    
    return q_table
