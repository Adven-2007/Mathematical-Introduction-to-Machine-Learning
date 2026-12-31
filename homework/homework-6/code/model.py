# A small decoder-only Transformer for next-token prediction.

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    context_length: int = 256
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 1024
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1e-6
    tie_weights: bool = True
    use_rope: bool = True
    init_std: float = 0.02


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # Normalize each token vector independently over its feature dimension.
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x * scale


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len, theta):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        exponents = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (exponents / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x):
        # x has shape [batch, heads, time, head_dim].
        seq_len = x.size(-2)
        if seq_len > self.cos.size(0):
            raise ValueError("Sequence is longer than the RoPE cache")
        cos = self.cos[:seq_len].to(dtype=x.dtype, device=x.device)
        sin = self.sin[:seq_len].to(dtype=x.dtype, device=x.device)
        half = x.size(-1) // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model = config.d_model
        self.use_rope = config.use_rope

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.rope = RotaryEmbedding(
            self.head_dim, config.context_length, config.rope_theta
        )
        mask = torch.triu(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x, return_attn=False):
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.n_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_rope:
            q = self.rope(q)
            k = self.rope(k)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(
            self.causal_mask[:seq_len, :seq_len], float("-inf")
        )
        weights = torch.softmax(scores, dim=-1)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        out = self.o_proj(out)

        if return_attn:
            return out, weights
        return out


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.down_proj(self.activation(self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
        self.ffn = FeedForward(config)

    def forward(self, x, return_attn=False):
        attn_out = self.attn(self.attn_norm(x), return_attn=return_attn)
        if return_attn:
            attn_out, attn_weights = attn_out
            x = x + attn_out
        else:
            x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        if return_attn:
            return x, attn_weights
        return x


class TransformerLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
        if config.tie_weights:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        # Use N(0, 0.02) for all learned projection and embedding weights.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, input_ids, targets=None, return_attn=False):
        batch, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError("Input exceeds the configured context length")

        x = self.token_embedding(input_ids)
        all_weights = []
        for block in self.blocks:
            if return_attn:
                x, weights = block(x, return_attn=True)
                all_weights.append(weights)
            else:
                x = block(x)

        x = self.final_norm(x)
        if self.lm_head is None:
            logits = F.linear(x, self.token_embedding.weight)
        else:
            logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        if return_attn:
            return logits, loss, all_weights
        return logits, loss


def count_trainable_parameters(model):
    # parameters() removes duplicate tied parameters from the count.
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
