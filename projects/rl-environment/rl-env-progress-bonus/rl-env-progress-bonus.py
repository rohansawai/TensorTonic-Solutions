def progress_bonuses(path: list[list[int]], goal: list[int], discount: float) -> dict:
    """
    Returns each step's progress bonus and their discounted total.
    """
    scores = [-(abs(row - goal[0]) + abs(col - goal[1])) for row, col in path]
    bonuses = [float(discount * scores[t+1] - scores[t]) for t in range(len(path) - 1)]
    total = sum(discount ** t * bonus for t, bonus in enumerate(bonuses))
    print(bonuses, total)
    return { "bonuses": bonuses, "discounted_total": float(total) }
    