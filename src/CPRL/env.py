import gymnasium as gym
import numpy as np

def make_env(render=False):
    env = gym.make("FourRooms-v0", render_mode="human" if render else None)
    return env



def make_qtable(action_space,state_space):
    qtabel=np.zeros((state_space,action_space))
    return qtabel

def set_constants():
    constants = {
        "gamma": 0.99,
        "alpha": 0.1,
        "max_steps_per_episode": 200,
        "num_episodes": 3000,

        # Für Exploration → Exploitation
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay": 0.995,

        "seeds": list(range(10))
    }
    return constants