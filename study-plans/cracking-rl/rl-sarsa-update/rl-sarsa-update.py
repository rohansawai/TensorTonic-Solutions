def sarsa_update(Q: list, transitions: list, alpha: float, gamma: float) -> list:
    """
    Returns the updated Q-table as a nested list. Rounding to four decimals is optional.
    """
    Q = [list(map(float, row)) for row in Q]
    print(Q)
    for s, a, r, sp, ap in transitions:
        td_target = float(r) + gamma * Q[sp][ap]
        Q[s][a] = Q[s][a] + alpha * (td_target - Q[s][a])
    return [[round(q, 4) for q in row] for row in Q]