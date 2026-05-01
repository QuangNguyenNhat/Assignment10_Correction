from agents import TileCodedAgent


def print_parameter_count(agent=None):
    if agent is None:
        agent = TileCodedAgent()
    print(f"Tile-coded parameters: {agent.W.size}")
    print(f"  {agent.n_tilings} tilings x "
          f"{agent.tiles_per_tiling} tiles/tiling x "
          f"{agent.n_actions} actions")


if __name__ == "__main__":
    print_parameter_count()