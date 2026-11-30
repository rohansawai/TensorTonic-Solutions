def value_iteration(P: list, R: list, gamma: float, tol: float = 1e-6, max_iters: int = 1000) -> tuple:
    """
    Returns (values, policy): float values and integer actions, one per state. Rounding the values is optional.
    """
    S = len(P)
    A = len(P[0])
    V = [0.0] * S
    for _ in range(max_iters):
        V_new = [0.0] * S
        for s in range(S):
            best = float('-inf')
            for a in range(A):
                q = sum(P[s][a][sp] * (R[s][a][sp] + gamma * V[sp]) for sp in range(S))
                if q > best:
                    best = q
            V_new[s] = best
        delta = max(abs(V_new[s] - V[s]) for s in range(S))
        V = V_new
        if delta < tol:
            break
    policy = [0] * S
    for s in range(S):
        best_q = float('-inf')
        best_a = 0
        for a in range(A):
            q = sum(P[s][a][sp] * (R[s][a][sp] + gamma * V[sp]) for sp in range(S))
            if q > best_q + 1e-12:
                best_q = q
                best_a = a
        policy[s] = best_a
    V_rounded = [round(v, 4) for v in V]
    return (V_rounded, policy)
    
    