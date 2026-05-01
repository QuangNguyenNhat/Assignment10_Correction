from agents_training import train
from utils import plot_rewards


if __name__ == "__main__":
    _, rewards = train()
    plot_rewards(rewards)
