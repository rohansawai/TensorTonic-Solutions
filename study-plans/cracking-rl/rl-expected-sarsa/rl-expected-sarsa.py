def expected_sarsa_update(Q: list, transitions: list, policy: list, alpha: float, gamma: float) -> list:
    """
    Returns a new updated Q-table as a nested list. Rounding to four decimals is optional.
    """
    Q = [[float(q) for q in row] for row in Q]
    A = len(Q[0])
    for s, a, r, sp in transitions:
        expected_q = sum(policy[sp][ap] * Q[sp][ap] for ap in range(A))
        td_target = float(r) + gamma * expected_q
        Q[s][a] = Q[s][a] + alpha * (td_target - Q[s][a])
    return [[round(q, 4) for q in row] for row in Q]