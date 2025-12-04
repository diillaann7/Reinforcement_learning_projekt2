import gymnasium as gym
import numpy as np
import mo_gymnasium as mo_gym



#set the constants for training
def set_constants():
    constants = {
        "gamma": 0.99,
        "alpha": 0.1,
        "max_steps_per_episode": 200,
        "num_episodes": 3000,
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay": 0.995,
        "seeds": list(range(10))
    }
    return constants

class envWrapper:
    def __init__(self,render=False):
        if(render):
            self.env=mo_gym.make("four-room-v0",render_mode="human")
        else:
            self.env=mo_gym.make("four-room-v0",render_mode="rgb_array")
        constants=set_constants()
        self.alpha = constants['alpha']
        self.gamma = constants['gamma']
        self.eps_start = constants['eps_start']
        self.eps_end = constants['eps_end']
        self.eps_decay = constants['eps_decay']
        self.episode=constants["num_episodes"]
        self.max_steps_epsiodes=constants["max_steps_per_episode"]
        self.item_count=12
        self.items_collected=0
        
    def reset(self):
        obs,info=self.env.reset()
        return obs,info
        

    def step(self, action):
     obs, reward, terminated, truncated, info = self.env.step(action)
 
     # Eigene Reward-Logik
     if np.any(reward == 1):
         info = "item eingesammelt"
         reward = 20
         self.items_collected += 1
     else:
         info = "kein item gesammelt"
         reward = 0
 
     # Done-Bedingung: alle Items gesammelt und Agent beim Ziel
     done = (self.items_collected == self.item_count) and (obs[0] == 0 and obs[1] == 12)
 
     return obs, reward, done, info  # Nur 4 Werte zurückgeben
 
         
    def close(self):
        self.env.close()
        
    def epsilon_greedy(self,state):
        #has to be done
        return
    def softmax(self):
        #has to be done
        return
    def entropy(self):
        #has to be done
        return
    def upper_confidence_bounce(self):
        #has to be done
        return
    def state_based_exploration(self):
        #has to be done
        return
    
#env1=envWrapper(render=True)
#obs,info=env1.env.reset()
#print(obs)
#done=False
#while not done:  
#    action=env1.env.action_space.sample()
#    obs, reward, done, info = env1.step(action)
#    print(f"info: {info}  reward: {reward} obs: {obs[0], obs[1]}")
#env1.env.close()