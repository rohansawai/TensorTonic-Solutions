import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.h = num_heads
        self.d = d_model
        self.d_k = d_model // self.h
        self.W_q = nn.Parameter(torch.randn(d_model, d_model))
        self.W_k = nn.Parameter(torch.randn(d_model, d_model))
        self.W_v = nn.Parameter(torch.randn(d_model, d_model))
        self.W_o = nn.Parameter(torch.randn(d_model, d_model))

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, seq_len, d_model).
        """
        B, S, D = Q.shape
        Q = (Q@self.W_q).reshape(B, S, self.h, self.d_k).transpose(1, 2)
        K = (K@self.W_k).reshape(B, S, self.h, self.d_k).transpose(1, 2)
        V = (V@self.W_v).reshape(B, S, self.h, self.d_k).transpose(1, 2)
        scores = Q @ K.transpose(-2, -1) / (self.d_k) ** 0.5
        weights = torch.softmax(scores, dim=-1)
        attn = weights @ V
        concat = attn.transpose(1, 2).contiguous().reshape(B, S, D)
        return concat @ self.W_o
        