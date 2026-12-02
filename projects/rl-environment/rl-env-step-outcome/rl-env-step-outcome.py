def step_outcome(grid: list[str], position: list[int], steps_taken: int, time_limit: int, goal_reward: float, step_reward: float) -> dict:
    """
    Returns the step's reward and whether the episode terminated or was truncated.
    """
    terminated = grid[position[0]][position[1]] == "G"
    truncated = not terminated and steps_taken >= time_limit
    reward = goal_reward if terminated else step_reward
    return {"reward": float(reward), "terminated": terminated, "truncated": truncated}
