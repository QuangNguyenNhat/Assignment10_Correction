from agents_training import run_training
from utils import plot_rewards
from parametercount import print_parameter_count


if __name__ == "__main__":
    agent, rewards = run_training()
    print_parameter_count(agent)
    plot_rewards(rewards)
