"""PyTorch building blocks for a small decoder-only Transformer."""

import torch
from torch import nn


class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, embedding_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if embedding_size % num_heads != 0:
            raise ValueError("embedding_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_size = embedding_size // num_heads
        self.qkv = nn.Linear(embedding_size, 3 * embedding_size)
        self.output = nn.Linear(embedding_size, embedding_size)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, embedding_size = hidden_states.shape
        query, key, value = self.qkv(hidden_states).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size, sequence_length, self.num_heads, self.head_size
            ).transpose(1, 2)

        query, key, value = map(split_heads, (query, key, value))
        attended = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.attention_dropout.p if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, embedding_size
        )
        return self.residual_dropout(self.output(attended))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        feed_forward_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_size)
        self.attention = MultiHeadCausalSelfAttention(
            embedding_size, num_heads, dropout
        )
        self.feed_forward_norm = nn.LayerNorm(embedding_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_size, feed_forward_size),
            nn.GELU(),
            nn.Linear(feed_forward_size, embedding_size),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(
            self.attention_norm(hidden_states)
        )
        return hidden_states + self.feed_forward(
            self.feed_forward_norm(hidden_states)
        )
