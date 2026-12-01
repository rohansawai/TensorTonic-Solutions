def q_learning_update(Q: list, transitions: list, alpha: float, gamma: float) -> list:
    """
    Returns a new updated Q-table as a nested list. Rounding to four decimals is optional.
    """
    Q = [[float(x) for x in row] for row in Q]
    for s, a, r, sp in transitions:
        max_q = max(Q[sp])
        td_target = float(r) + gamma * max_q
        Q[s][a] = Q[s][a] + alpha * (td_target - Q[s][a])
    return [[round(q, 4) for q in row] for row in Q]
