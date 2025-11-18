from stable_baselines3 import PPO
from gymnasium import Env

def initialize_agent_policy(env: Env):
    """
        This function initilizes the object that serves a policy. We use a policy from stablebaselines3.
        Feel free to replace the policy and tweak hyperparameters if needed.
    """
    model = PPO("MlpPolicy", env)
    
    return model