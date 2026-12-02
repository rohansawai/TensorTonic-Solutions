def move(grid: list[str], position: list[int], action: int) -> dict:
    """
    Returns the next position as [row, column] and whether the move was blocked.
    """
    deltas = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    row, col = position
    new_row, new_col = row + deltas[action][0], col + deltas[action][1]
    outside = not (0 <= new_row < len(grid) and 0 <= new_col < len(grid[0]))
    if outside or grid[new_row][new_col] == "#":
        return {"position": [row, col], "blocked":True}
    return {"position": [new_row, new_col], "blocked": False}
