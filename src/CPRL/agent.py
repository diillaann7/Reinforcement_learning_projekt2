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


def state_index(obs, items_collected_bits, grid_width: int = 13) -> int:
    """
    Codiert Zustand in Q-Table:
    x + y*grid_width + items_bitvector * (grid_width^2)
    """
    x, y = int(obs[0]), int(obs[1])
    items_int = int("".join(map(str, items_collected_bits)), 2)
    return x + y * grid_width + items_int * (grid_width * grid_width)


def make_qtable(num_state: int, num_action: int) -> np.ndarray:
    return np.zeros((num_state, num_action))


def q_update(
    q_table,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
) -> np.ndarray:
    best_next_q = np.max(q_table[next_state])
    td_target = reward + gamma * best_next_q
    td_error = td_target - q_table[state, action]
    q_table[state, action] += alpha * td_error
    return q_table
