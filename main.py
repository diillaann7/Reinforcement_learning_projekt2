from src.CPRL.env import envWrapper, set_constants
from src.CPRL.agent import make_qtable, q_update, state_index


def train_agent(env_obj, exploration_method, constants):
    """
    Trainiert einen Q-Learning-Agenten in einem gegebenen envWrapper.
    env_obj: envWrapper-Objekt
    exploration_method: Funktion, die (env_obj, q_table, state, epsilon) -> action liefert
    constants: Dictionary mit gamma, alpha, eps_start, eps_end, eps_decay, num_episodes, max_steps_per_episode
    """
    
    num_state=13*13
    num_action=env_obj.env.action_space.n
    
    q_table = make_qtable(num_state=num_state,num_action=num_action)
    epsilon = constants['eps_start']
    rewards = []

    for episode in range(constants['num_episodes']):
        state, info = env_obj.reset()
        state=state_index(state)
        done = False
        total_reward = 0

        for step in range(constants['max_steps_per_episode']):
            # Aktion auswählen
            action = exploration_method(env_obj, q_table, state, epsilon)
            
            next_state, reward, done, info = env_obj.step(action)
            next_state=state_index(next_state)
            total_reward += reward

            # Q-Learning Update
            q_update(q_table, state, action, reward, next_state, constants['alpha'], constants['gamma'])

            state = next_state
            if done:
                break

        rewards.append(total_reward)

        # epsilon decay (nur relevant für epsilon-greedy)
        if exploration_method.__name__ == "epsilon_greedy":
            epsilon = max(constants['eps_end'], epsilon * constants['eps_decay'])

    return q_table, rewards
