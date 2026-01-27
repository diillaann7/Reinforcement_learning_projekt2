import gymnasium as gym
import numpy as np
import mo_gymnasium as mo_gym
from PIL import Image
import cv2


def set_constants():
    return {
        "gamma": 0.99,
        "alpha": 0.05,
        "max_steps_per_episode": 300,
        "num_episodes": 800,
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay": 0.995,
        "temp_start": 1.0,
        "temp_end": 0.5,
        "temp_decay": 0.995,
        "beta": 0.5,
        "seeds": list(range(10)),
    }


class envWrapper:
    def __init__(self, render=False):
        self.render_mode = render
        # 1. Bugfix render_mode wird jetzt korrekt verwendet (vorher war if/else identisch)
        if render:
            self.env = mo_gym.make("four-room-v0", render_mode="rgb_array")
        else:
            self.env = mo_gym.make("four-room-v0", render_mode=None)

        constants = set_constants()
        self.alpha = constants["alpha"]
        self.gamma = constants["gamma"]
        self.grid_size = 13

        # Item-Positionen
        self.item_positions = [
            (0, 0),
            (0, 5),
            (5, 5),
            (6, 10),
            (7, 12),
            (12, 7),
            (12, 12),
            (3, 9),
            (9, 2), 
            (11, 11),
        ]
        self.item_count = len(self.item_positions)
        self.items_collected = [0] * self.item_count  # Bit-Vektor fuer jedes Item

        self.traps = [(2, 2), (10, 2), (2, 10), (10, 10), (4, 4), (9, 9)]
        self.goal_position = (0, 12)

        if render:
            self.trap_image = np.array(
                Image.open("figures/falle2.png").convert("RGB").resize((20, 20))
            )

    def reset(self):
        obs, info = self.env.reset()
        self.items_collected = [0] * self.item_count
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        pos = (int(obs[0]), int(obs[1]))

        # Items einsammeln
        item_collected = False
        for i, item_pos in enumerate(self.item_positions):
            if pos == item_pos and self.items_collected[i] == 0:
                self.items_collected[i] = 1
                reward = 30
                info = f"Item {i} eingesammelt"
                item_collected = True
                break

        # Fallen-Check nur wenn kein Item eingesammelt wurde
        if not item_collected:
            if pos in self.traps:
                reward = -30
                info = "in Falle getappt"
            else:
                reward = -1
                info = "normal step"

        # Ziel-Bedingung
        if pos == self.goal_position:
            if sum(self.items_collected) == self.item_count:
                # 2. Bugfix, Konsistente Reward-Zuweisung 
                reward += 100
                terminated = True
                info = "Ziel erreicht mit allen Items!"
            else:
                # 2. Bugfix, Jetzt auch additiv fuer Konsistenz
                reward += -50
                terminated = False
                info = "Ziel erreicht aber Items fehlen"

        return obs, reward, terminated, truncated, info

    def render_with_trap(self):
        if not self.render_mode:
            return  # 3. Bugix, nicht rendern, wenn render_mode=False
            
        frame = self.env.render()
        if frame is None:
            return
            
        height, width, _ = frame.shape
        cell_width = width // 13
        cell_height = height // 13

        trap_resized = np.array(
            Image.open("figures/falle2.png")
            .convert("RGB")
            .resize((cell_width, cell_height))
        )

        for trap in self.traps:
            x, y = trap
            frame[
                y * cell_height : (y + 1) * cell_height,
                x * cell_width : (x + 1) * cell_width,
            ] = trap_resized

        cv2.imshow("Environment", frame)
        cv2.waitKey(50)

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

        if abs(reward) > 0.2:
            print(
                f"Step {steps}: {info} | Reward: {reward:.1f} | Pos: ({int(obs[0])}, {int(obs[1])})"
            )

    print(f"\nTest finished!")
    print(f"Total steps: {steps}")
    print(f"Total reward: {total_reward:.1f}")
    print(f"Items collected: {sum(env.items_collected)}/{env.item_count}")

    env.close()