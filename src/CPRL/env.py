import gymnasium as gym
import numpy as np
import mo_gymnasium as mo_gym
from PIL import Image
import cv2  


# Setze die Konstanten für Training
def set_constants():
    constants = {
        "gamma": 0.99,
        "alpha": 0.1,
        "max_steps_per_episode": 200,
        "num_episodes": 3000,
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay": 0.995,
        "seeds": list(range(10)),
    }
    return constants


class envWrapper:
    def __init__(self, render=False):
        self.render_mode = render
        if render:
            self.env = mo_gym.make("four-room-v0", render_mode="rgb_array")
        else:
            self.env = mo_gym.make("four-room-v0", render_mode="rgb_array")

        constants = set_constants()
        self.alpha = constants["alpha"]
        self.gamma = constants["gamma"]
        self.eps_start = constants["eps_start"]
        self.eps_end = constants["eps_end"]
        self.eps_decay = constants["eps_decay"]
        self.episode = constants["num_episodes"]
        self.max_steps_episodes = constants["max_steps_per_episode"]
        self.item_count = 12
        self.items_collected = 0
        self.traps = [(2, 2), (10, 2), (2, 10), (10, 10), (4, 4), (9, 9)]
        self.trap_image = np.array(
            Image.open("figures/falle2.png").convert("RGB").resize((20, 20))
        )

    def reset(self):
        obs, info = self.env.reset()
        self.items_collected = 0  # Items zurücksetzen
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Eigene Reward-Logik
        if np.any(reward == 1):
            info = "item eingesammelt"
            reward = 30
            self.items_collected += 1
        elif (obs[0], obs[1]) in self.traps:
            info = "in Falle getappt"
            reward = -30
        else:
            info = "kein item gesammelt"
            reward = 0

        # Done-Bedingung: alle Items gesammelt und Agent beim Ziel
        done = (self.items_collected == self.item_count) and (
            obs[0] == 0 and obs[1] == 12
        )

        return obs, reward, done, info  # Nur 4 Werte zurückgeben

    def render_with_trap(self):
        frame = self.env.render()
        height, width, _ = frame.shape
        cell_width = width // 13
        cell_height = height // 13
        trap_resized = np.array(
            Image.open("figures/falle2.png").convert("RGB").resize((cell_width, cell_height))
        )
        for trap in self.traps:
            x, y = trap
            frame[y*cell_height:(y+1)*cell_height, x*cell_width:(x+1)*cell_width] = trap_resized
        cv2.imshow("Environment", frame)
        cv2.waitKey(1)
    

    def close(self):
        self.env.close()
        cv2.destroyAllWindows()

    # Platzhalter für Exploration-Strategien
    def epsilon_greedy(self, state):
        return

    def softmax(self):
        return

    def entropy(self):
        return

    def upper_confidence_bounce(self):
        return

    def state_based_exploration(self):
        return


# --------------------- TEST ---------------------
env1 = envWrapper(render=True)
obs, info = env1.reset()
done = False

while not done:
    action = env1.env.action_space.sample()
    obs, reward, done, info = env1.step(action)
    env1.render_with_trap()  # Fallen sichtbar machen
    print(f"info: {info}  reward: {reward} obs: {obs[0], obs[1]}")

env1.close()
