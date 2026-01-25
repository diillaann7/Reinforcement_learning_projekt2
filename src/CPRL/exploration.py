import numpy as np
from typing import Tuple, Optional

# exploration methods
def epsilon_greedy(env_obj, q_table: np.ndarray, state: int, epsilon: float, **kwargs) -> int:
    if np.random.random() < epsilon:
        return env_obj.env.action_space.sample()
    else:
        return np.argmax(q_table[state])

def softmax_exploration(env_obj, q_table: np.ndarray, state: int, temperature: float, **kwargs) -> Tuple[int, float]:
    # numerical stability: subtract max before exp
    q_values = q_table[state]
    q_max = np.max(q_values)
    exp_q = np.exp((q_values - q_max) / temperature)

    probs = exp_q / np.sum(exp_q)

    # sample action
    action = np.random.choice(len(probs), p = probs)

    # compute entropy (for monitoring)
    entropy = -np.sum(probs * np.log(probs + 1e-10))

    return action, entropy

def ucb_exploration(env_obj, q_table: np.ndarray, state: int, 
                    visit_counts_state: np.ndarray, visit_counts_state_action: np.ndarray, 
                    c: float = 2.0, **kwargs) -> int:
        n_actions = q_table.shape[1]
        n_s = visit_counts_state[state]
        unvisited_actions = []

        # compute ucb values
        ucb_values = np.zeros(n_actions)
        for a in range(n_actions):
            if visit_counts_state_action[state, a] == 0:
                unvisited_actions.append(a)

        # pick random unvisited action...    
        if unvisited_actions: 
            return np.random.choice(unvisited_actions)
        
        # ...otherwise compute ucb values
        ucb_values = np.zeros(n_actions)
        for a in range(n_actions):
            n_sa = visit_counts_state_action[state, a]
            exploration_bonus = c * np.sqrt(np.log(n_s + 1) / (n_sa + 1e-10))
            ucb_values[a] = q_table[state, a] + exploration_bonus 

        return np.argmax(ucb_values)

def count_based_action_selection(env_obj, q_table: np.ndarray, state: int,
                                 visit_counts_state_action: np.ndarray,
                                 beta: float = 0.5, **kwargs) -> int:
    n_actions = q_table.shape[1]
    action_values = np.zeros(n_actions)
    
    for a in range(n_actions):
        n_sa = visit_counts_state_action[state, a]
        novelty_bonus = beta / np.sqrt(n_sa + 1)
        action_values[a] = q_table[state, a] + novelty_bonus
    
    return np.argmax(action_values)

def count_based_reward_shaping(state: int, next_state: int, reward: float,
                                state_visit_counts: np.ndarray, beta: float = 0.5, **kwargs) -> float:
    novelty_bonus = beta / np.sqrt(state_visit_counts[next_state] + 1)
    return reward + novelty_bonus

def noisy_q_exploration(env_obj, q_table: np.ndarray, state: int, sigma: float, **kwargs) -> int:
    n_actions = q_table.shape[1]

    # gaussian noise to q-values
    noise = np.random.normal(0, sigma, size=n_actions)
    noisy_q = q_table[state] + noise

    return np.argmax(noisy_q)

# combination methods
def ucb_softmax_exploration(env_obj, q_table: np.ndarray, state: int,
                            visit_counts_state: np.ndarray,
                            visit_counts_state_action: np.ndarray,
                            c: float = 2.0, temperature: float = 1.0, **kwargs) -> int:
    n_actions = q_table.shape[1]
    n_s = visit_counts_state[state]

    # calculate ucb values
    ucb_values = np.zeros(n_actions)

    for a in range(n_actions):
        n_sa = visit_counts_state_action[state, a]
        if n_sa == 0:
            # unvisited actions get high value
            ucb_values[a] = 1000.0

        else:
            exploration_bonus = c * np.sqrt(np.log(n_s + 1) / n_sa)
            ucb_values[a] = q_table[state, a] + exploration_bonus
    
    # Softmax ovver ucb values
    ucb_max = np.max(ucb_values)
    exp_ucb = np.exp((ucb_values - ucb_max) / temperature)
    probs = exp_ucb / np.sum(exp_ucb)

    return np.random.choice(n_actions, p=probs)

def epsilon_ucb_decay(env_obj, q_table: np.ndarray, state: int,
                        visit_counts_state: np.ndarray,
                        visit_counts_state_action: np.ndarray,
                        episode: int, num_episodes: int,
                        epsilon: float = 0.1, c: float = 2.0, **kwargs) -> int:
    # calculate ucb weight (1.0 at start -> 0.0 at end)
    ucb_weight = 1.0 - (episode / num_episodes)

    if np.random.random() < ucb_weight:
        # ucb phase (early episodes)
        return ucb_exploration(env_obj, q_table, state, visit_counts_state, visit_counts_state_action, c)
    
    else: 
        # epsilon-greedy phase (late episodes)
        return epsilon_greedy(env_obj, q_table, state, epsilon)
        


# Hilfsfunktionen

def update_visit_counts(visit_counts_state, visit_counts_state_action, state, action, next_state):
    visit_counts_state[state] += 1
    visit_counts_state[next_state] += 1
    visit_counts_state_action[state, action] += 1

def decay_parameter(value, min_value, decay_factor):
    return max(min_value, value * decay_factor)


