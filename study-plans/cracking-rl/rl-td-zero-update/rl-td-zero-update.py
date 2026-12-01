def td_zero_update(V: list, transitions: list, alpha: float, gamma: float) -> list:
    """
    Returns the updated state-value list. Rounding to four decimals is optional.
    """
    V = [float(v) for v in V]
    for s, r, sp in transitions:
        td_target = float(r) + gamma * V[sp]
        V[s] = V[s] + alpha * (td_target - V[s])
    return [round(v, 4) for v in V]