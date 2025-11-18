"""This script provides an example of how to train a simple reinforcement learning agent."""

import gymnasium as gym
import mo_gymnasium

from stable_baselines3 import PPO
from mo_gymnasium.wrappers import LinearReward

# create the environment, pay attention to render_mode
env = gym.make("mo-mountaincar-v0", render_mode=None)

# transform the different rewards into a single scalar
env = LinearReward(env, weight=None)
# vec_env = gym.make_vec("mo-mountaincar-v0", num_envs=1, wrappers=[lambda env: LinearReward(env, weight=None)])

# optionally, wrap the environment in a vectorized environment
# vec_env = SubprocVecEnv([env])

# initialize a training algorithm and provide the corresponding environment
# pay attention to the many different parameters that can be set
# use a logger (e.g. tensorboard or wandb)
model = PPO("MlpPolicy", env, verbose=1)

# train the agent for a certain number of timesteps
model.learn(total_timesteps=5000, progress_bar=True)

# save the trained agent
# good practice: save in the same folder as the logs used during training
model.save("logs/ppo_mo_mountaincar")
