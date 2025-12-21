import gymnasium as gym
import numpy as np
import mo_gymnasium as mo_gym
from PIL import Image
import cv2  


# Setze die Konstanten für Training
def set_constants():
    return {
        "gamma": 0.99,
        "alpha": 0.05,
        "max_steps_per_episode": 300,
        "num_episodes": 1500,
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay": 0.995,
        "temp_start": 5.0,
        "temp_end": 0.5,
        "temp_decay": 0.995,
        "beta": 0.5,
        "seeds": list(range(10))
    }


class envWrapper:
    def __init__(self, render=False):
        self.render_mode = render
        if render:
            self.env = mo_gym.make("four-room-v0", render_mode="human")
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
        self.grid_size = 13
        self.item_count = 12
        self.items_collected = 0
        self.traps = [(2, 2), (10, 2), (2, 10), (10, 10), (4, 4), (9, 9)]
        self.goal_position = (0,12)

        if render:
            self.trap_image = np.array(
                Image.open("figures/falle2.png").convert("RGB").resize((20, 20))
            )

    def reset(self):
        obs, info = self.env.reset()
        self.items_collected = 0  # Items zurücksetzen
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        pos=(int(obs[0]), int(obs[1]))
        # Eigene Reward-Logik
        if np.any(reward == 1):
            info = "item eingesammelt"
            reward = 30
            self.items_collected += 1
        elif pos in self.traps:
            info = "in Falle getappt"
            reward = -30
        else:
            info = "normal step"
            reward = -1 # statt 0, für Motivation

        # Done-Bedingung: alle Items gesammelt und Agent beim Ziel
        if self.items_collected == self.item_count and pos != self.goal_position:
            reward = -1  # kleine Motivation Richtung Ziel
        elif pos == self.goal_position and self.items_collected == self.item_count:
            reward += 100
            terminated = True
        elif pos==self.goal_position and self.items_collected < self.item_count:
            reward = -50 



        return obs, reward, terminated, truncated , info  # von 4 auf 5 Werte geändert, 
        # terminated und truncated trennen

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


# --------------------- TEST ---------------------
if __name__ == "__main__":
    print("Testing Four Rooms Environment...")
    
    env = envWrapper(render=True)
    obs, info = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    print(f"Initial observation: {obs}")
    print(f"Goal: Collect {env.item_count} items and reach {env.goal_position}")
    print(f"Traps at: {env.traps}\n")
    
    while not done and steps < 500:
        action = env.env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        total_reward += reward
        steps += 1
        
        env.render_with_trap()
        
        if abs(reward) > 0.2:  # Only print interesting events
            print(f"Step {steps}: {info} | Reward: {reward:.1f} | Pos: ({int(obs[0])}, {int(obs[1])})")
    
    print(f"\nTest finished!")
    print(f"Total steps: {steps}")
    print(f"Total reward: {total_reward:.1f}")
    print(f"Items collected: {env.items_collected}/{env.item_count}")
    
    env.close()