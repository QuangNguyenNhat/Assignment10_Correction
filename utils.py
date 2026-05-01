import numpy as np
import matplotlib.pyplot as plt
from typing import Sequence


def rolling_avg(data: Sequence[float], window: int = 100) -> np.ndarray:
    if len(data) < window:
        return np.array(data, dtype=float)
    return np.convolve(data, np.ones(window) / window, mode='valid')


def plot_rewards(rewards: Sequence[float], window: int = 100,
                 filename: str = 'tile_coded_curve.svg') -> None:
    rewards = np.asarray(rewards, dtype=float)
    avg = rolling_avg(rewards, window=window)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rewards, alpha=0.3, label='Episode reward')
    if len(avg) > 0:
        ax.plot(range(window - 1, window - 1 + len(avg)), avg,
                color='tab:orange', label=f'{window}-episode rolling avg')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('Tile-Coded Linear Q-Learning')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, bbox_inches='tight')
    plt.show()