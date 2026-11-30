def discounted_returns(rewards: list, gamma: float) -> list:
    """
    Returns one discounted return per reward. Rounding to four decimals is optional.
    """
    ans = []
    n = len(rewards)
    
    for i, reward in enumerate(rewards):
        
        if i == 0:
            ans.append(rewards[n-1])
        
        else:
            ans.append(rewards[n-1-i] + ans[i-1] * gamma)

    ans.reverse()
    return ans