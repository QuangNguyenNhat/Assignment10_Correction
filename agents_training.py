import numpy as np
from environments import ContinuousWarehouse
from agents import TileCodedAgent


def train(n_episodes=1000, epsilon_start=1.0, epsilon_decay=0.995,
          epsilon_min=0.01, seed=42):
    np.random.seed(seed)
    env = ContinuousWarehouse()
    agent = TileCodedAgent()
    epsilon = epsilon_start
    rewards = []
    for episode in range(1, n_episodes + 1):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        while not done and steps < 200:
            action = agent.select_action(state, epsilon)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)
    return agent, rewards


def run_training(n_episodes=1000, epsilon_start=1.0, epsilon_decay=0.995,
                 epsilon_min=0.01, seed=42):
    agent, rewards = train(n_episodes, epsilon_start, epsilon_decay,
                           epsilon_min, seed)
    print(f"Completed training for {len(rewards)} episodes.")
    if len(rewards) >= 100:
        print(f"Average reward over last 100 episodes: {np.mean(rewards[-100:]):.4f}")
    print(f"Final episode reward: {rewards[-1]:.4f}")
    return agent, rewards


if __name__ == "__main__":
    run_training()
