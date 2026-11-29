import torch
import math
def causal_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 tensor of shape (batch, seq_q, d_v).
    """
    scores = Q@K.transpose(-1, -2)/math.sqrt(K.shape[-1])
    seq_q, seq_k = scores.shape[-2], scores.shape[-1]
    allowed = torch.tril(torch.ones(seq_q, seq_k, dtype=torch.bool))
    scores = scores.masked_fill(~allowed, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    print(weights)
    return weights @ V