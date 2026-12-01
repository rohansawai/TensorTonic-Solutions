def mc_policy_evaluation(episodes: list, gamma: float, num_states: int) -> list:
    """
    Returns first-visit state values; unvisited states are 0.0. Rounding to four decimals is optional.
    """
    totals = [0.0] * num_states
    counts = [0] * num_states
    for ep in episodes:
        T = len(ep)
        # Backward pass to compute G_t for every timestamp
        returns_per_step = [0.0] * T
        running = 0.0
        for t in range(T-1, -1, -1):
            s, r = ep[t]
            running = float(r) + gamma * running
            returns_per_step[t] = running
        # First-visit aggregation within this episode
        seen = set()
        for t in range(T):
            s, _ = ep[t]
            if s not in seen:
                seen.add(s)
                totals[s] += returns_per_step[t]
                counts[s] += 1
    V = [0.0] * num_states
    for s in range(num_states):
        if counts[s] > 0:
            V[s] = round(totals[s] / counts[s], 4)
    return V