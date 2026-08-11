import dataclasses
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

import triton
import triton.language as tl


@dataclasses.dataclass
class ModelConfig:
    head_dim: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    torch_dtype: str
    vocab_size: int


# ============================================================
# Triton RMSNorm Kernel
# ============================================================
@triton.jit
def _rms_norm_kernel(
    X_ptr, W_ptr, Y_ptr,
    stride_x_row, stride_y_row,
    hidden_size, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)

    x = tl.load(X_ptr + row_idx * stride_x_row + cols,
                mask=cols < hidden_size, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / hidden_size
    rstd = 1.0 / tl.sqrt(variance + eps)

    w = tl.load(W_ptr + cols, mask=cols < hidden_size, other=1.0).to(tl.float32)
    y = (x * rstd * w)

    tl.store(Y_ptr + row_idx * stride_y_row + cols, y, mask=cols < hidden_size)


def triton_rms_norm(x, weight, eps):
    x = x.contiguous()
    output = torch.empty_like(x)
    hidden_size = x.shape[-1]
    x_2d = x.reshape(-1, hidden_size)
    output_2d = output.reshape(-1, hidden_size)
    n_rows = x_2d.shape[0]
    BLOCK_SIZE = triton.next_power_of_2(hidden_size)

    _rms_norm_kernel[(n_rows,)](
        x_2d, weight, output_2d,
        x_2d.stride(0), output_2d.stride(0),
        hidden_size, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, input):
        return triton_rms_norm(input, self.weight, self.eps)


# ============================================================
# Triton RoPE Kernel
# ============================================================
@triton.jit
def _rope_kernel(
    X_ptr, Cos_ptr, Sin_ptr, Y_ptr,
    stride_x_b, stride_x_s, stride_x_h, stride_x_d,
    stride_cos_s, stride_cos_d,
    stride_sin_s, stride_sin_d,
    stride_y_b, stride_y_s, stride_y_h, stride_y_d,
    half_dim,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_h = tl.program_id(2)

    cols = tl.arange(0, BLOCK_SIZE)

    cos_vals = tl.load(Cos_ptr + pid_s * stride_cos_s + cols * stride_cos_d,
                       mask=cols < half_dim, other=1.0).to(tl.float32)
    sin_vals = tl.load(Sin_ptr + pid_s * stride_sin_s + cols * stride_sin_d,
                       mask=cols < half_dim, other=0.0).to(tl.float32)

    x_base = pid_b * stride_x_b + pid_s * stride_x_s + pid_h * stride_x_h

    x_first = tl.load(X_ptr + x_base + cols * stride_x_d,
                      mask=cols < half_dim, other=0.0).to(tl.float32)
    x_second = tl.load(X_ptr + x_base + (cols + half_dim) * stride_x_d,
                       mask=cols < half_dim, other=0.0).to(tl.float32)

    y_first = x_first * cos_vals - x_second * sin_vals
    y_second = x_first * sin_vals + x_second * cos_vals

    y_base = pid_b * stride_y_b + pid_s * stride_y_s + pid_h * stride_y_h

    tl.store(Y_ptr + y_base + cols * stride_y_d, y_first, mask=cols < half_dim)
    tl.store(Y_ptr + y_base + (cols + half_dim) * stride_y_d,
             y_second, mask=cols < half_dim)


def triton_apply_rope(x, sin_table, cos_table):
    # x: (batch, seq_len, num_heads, head_dim)
    x = x.contiguous()
    batch, seq_len, num_heads, head_dim = x.shape
    output = torch.empty_like(x)
    half_dim = head_dim // 2
    BLOCK_SIZE = triton.next_power_of_2(half_dim)

    _rope_kernel[(batch, seq_len, num_heads)](
        x, cos_table, sin_table, output,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        cos_table.stride(0), cos_table.stride(1),
        sin_table.stride(0), sin_table.stride(1),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        half_dim,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output


# ============================================================
# Triton Fused SwiGLU Kernel
# ============================================================
@triton.jit
def _swiglu_kernel(
    GATE_ptr, UP_ptr, OUT_ptr,
    stride_gate_row, stride_up_row, stride_out_row,
    hidden_size,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)

    gate = tl.load(GATE_ptr + row_idx * stride_gate_row + cols,
                   mask=cols < hidden_size, other=0.0).to(tl.float32)
    up = tl.load(UP_ptr + row_idx * stride_up_row + cols,
                 mask=cols < hidden_size, other=0.0).to(tl.float32)

    silu_gate = gate * tl.sigmoid(gate)
    out = silu_gate * up

    tl.store(OUT_ptr + row_idx * stride_out_row + cols, out, mask=cols < hidden_size)


def triton_swiglu(gate, up):
    gate = gate.contiguous()
    up = up.contiguous()
    output = torch.empty_like(gate)
    hidden_size = gate.shape[-1]
    gate_2d = gate.reshape(-1, hidden_size)
    up_2d = up.reshape(-1, hidden_size)
    output_2d = output.reshape(-1, hidden_size)
    n_rows = gate_2d.shape[0]
    BLOCK_SIZE = triton.next_power_of_2(hidden_size)

    _swiglu_kernel[(n_rows,)](
        gate_2d, up_2d, output_2d,
        gate_2d.stride(0), up_2d.stride(0), output_2d.stride(0),
        hidden_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output


# ============================================================
# Triton Flash Attention Kernel
# ============================================================
@triton.jit
def _flash_attn_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_ob, stride_oh, stride_os, stride_od,
    seq_len, head_dim, scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_m = tl.program_id(2)

    q_start = pid_m * BLOCK_M
    q_offs = q_start + tl.arange(0, BLOCK_M)  # (BLOCK_M,)
    d_offs = tl.arange(0, BLOCK_D)              # (BLOCK_D,)

    q_base = pid_b * stride_qb + pid_h * stride_qh
    k_base = pid_b * stride_kb + pid_h * stride_kh
    v_base = pid_b * stride_vb + pid_h * stride_vh
    o_base = pid_b * stride_ob + pid_h * stride_oh

    # Load Q: (BLOCK_M, BLOCK_D)
    q = tl.load(Q_ptr + q_base + q_offs[:, None] * stride_qs + d_offs[None, :] * stride_qd,
                mask=(q_offs[:, None] < seq_len) & (d_offs[None, :] < head_dim), other=0.0)

    # Online softmax accumulators
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # Iterate over K/V blocks along sequence dimension
    for n_start in range(0, seq_len, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)  # (BLOCK_N,)

        # Load K as (BLOCK_D, BLOCK_N) — already transposed for Q @ K^T
        k = tl.load(K_ptr + k_base + d_offs[:, None] * stride_kd + n_offs[None, :] * stride_ks,
                     mask=(d_offs[:, None] < head_dim) & (n_offs[None, :] < seq_len), other=0.0)

        # Compute S = Q @ K^T * scale: (BLOCK_M, BLOCK_N)
        scores = tl.dot(q, k) * scale

        # Causal mask: q_pos >= k_pos
        causal = q_offs[:, None] >= n_offs[None, :]
        valid = (q_offs[:, None] < seq_len) & (n_offs[None, :] < seq_len)
        scores = tl.where(causal & valid, scores, float("-inf"))

        # Online softmax
        m_ij = tl.max(scores, axis=1)  # (BLOCK_M,)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])  # (BLOCK_M, BLOCK_N)

        # Zero out padding rows to avoid NaN in tl.dot
        row_valid = q_offs < seq_len  # (BLOCK_M,)
        p = tl.where(row_valid[:, None], p, 0.0)
        alpha = tl.where(row_valid, alpha, 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        # Load V: (BLOCK_N, BLOCK_D)
        v = tl.load(V_ptr + v_base + n_offs[:, None] * stride_vs + d_offs[None, :] * stride_vd,
                     mask=(n_offs[:, None] < seq_len) & (d_offs[None, :] < head_dim), other=0.0)

        # acc += P @ V: (BLOCK_M, BLOCK_N) @ (BLOCK_N, BLOCK_D)
        acc = acc + tl.dot(p.to(v.dtype), v)

        m_i = m_new
        # Keep m_i as -inf for padding rows to avoid NaN in next iteration
        m_i = tl.where(row_valid, m_i, float("-inf"))

    # Final: O = acc / l_i
    # For padding rows, l_i is 0; avoid 0/0 by using where
    out = tl.where(l_i[:, None] > 0, acc / l_i[:, None], 0.0)

    # Store output
    tl.store(O_ptr + o_base + q_offs[:, None] * stride_os + d_offs[None, :] * stride_od,
             out, mask=(q_offs[:, None] < seq_len) & (d_offs[None, :] < head_dim))


def triton_flash_attention(query, key, value):
    # query/key/value: (batch, num_heads, seq_len, head_dim)
    batch, num_heads, seq_len, head_dim = query.shape
    output = torch.empty_like(query)
    scale = 1.0 / math.sqrt(head_dim)

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_D = triton.next_power_of_2(head_dim)

    grid = (batch, num_heads, triton.cdiv(seq_len, BLOCK_M))

    _flash_attn_kernel[grid](
        query, key, value, output,
        query.stride(0), query.stride(1), query.stride(2), query.stride(3),
        key.stride(0), key.stride(1), key.stride(2), key.stride(3),
        value.stride(0), value.stride(1), value.stride(2), value.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        seq_len, head_dim, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )
    return output


# ============================================================
# MLP with fused SwiGLU
# ============================================================
class MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, input):
        gate = self.gate_proj(input)
        up = self.up_proj(input)
        return self.down_proj(triton_swiglu(gate, up))


# ============================================================
# Attention with Triton RoPE + Flash Attention
# ============================================================
class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_attention_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim, self.hidden_size, bias=False
        )

    def forward(self, hidden_states, sin_table, cos_table):
        batch_size, seq_len = hidden_states.shape[:2]
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape)

        # Apply RoPE via Triton
        query_states = triton_apply_rope(query_states, sin_table, cos_table)
        key_states = triton_apply_rope(key_states, sin_table, cos_table)

        # (batch, num_heads, seq_len, head_dim)
        query_states = query_states.permute(0, 2, 1, 3).contiguous()
        key_states = key_states.permute(0, 2, 1, 3).contiguous()
        value_states = value_states.permute(0, 2, 1, 3).contiguous()

        # GQA expand
        num_heads_q = query_states.shape[1]
        num_heads_k = key_states.shape[1]
        if num_heads_q != num_heads_k:
            expand_factor = num_heads_q // num_heads_k
            key_states = key_states.repeat_interleave(expand_factor, dim=1).contiguous()
            value_states = value_states.repeat_interleave(expand_factor, dim=1).contiguous()

        attn_output = triton_flash_attention(query_states, key_states, value_states)

        return self.o_proj(
            attn_output.permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        )


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)

    def forward(self, hidden_states, sin_table, cos_table):
        hidden_states += self.self_attn(
            self.input_layernorm(hidden_states), sin_table, cos_table
        )
        hidden_states += self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


def generate_sin_and_cos_tables(seq_len, emb_dim, base, dtype, device):
    theta = base ** (
        -2 * (torch.arange(emb_dim // 2, dtype=dtype, device=device) / emb_dim)
    )
    positions = torch.arange(seq_len, dtype=dtype, device=device).unsqueeze(1)
    sin_table = torch.sin(positions * theta)
    cos_table = torch.cos(positions * theta)
    return sin_table, cos_table


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.num_hidden_layers = config.num_hidden_layers
        self.rms_norm_eps = config.rms_norm_eps
        self.rope_theta = config.rope_theta
        self.torch_dtype = config.torch_dtype
        self.vocab_size = config.vocab_size

        self.embed_tokens = torch.nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList(
            DecoderLayer(config) for _ in range(self.num_hidden_layers)
        )
        self.norm = RMSNorm(self.hidden_size, self.rms_norm_eps)

    def forward(self, input_ids):
        hidden_states = self.embed_tokens(input_ids)
        seq_len = hidden_states.shape[1]

        sin_table, cos_table = generate_sin_and_cos_tables(
            seq_len, self.head_dim,
            base=self.rope_theta,
            dtype=getattr(torch, self.torch_dtype),
            device=input_ids.device,
        )

        for i in range(self.num_hidden_layers):
            hidden_states = self.layers[i](hidden_states, sin_table, cos_table)

        return self.norm(hidden_states)


class ModelForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def generate(self, input_ids, max_new_tokens=20):
        for _ in range(max_new_tokens):
            hidden_states = self.model(input_ids)
            logits = self.lm_head(hidden_states[:, -1, :])
            next = torch.argmax(logits, dim=-1).unsqueeze(-1)
            input_ids = torch.cat((input_ids, next), dim=-1)
        return input_ids

    @staticmethod
    def from_pretrained(model_path):
        model_path = Path(model_path)
        with open(model_path / "config.json") as f:
            config = json.load(f)

        if "head_dim" not in config:
            config["head_dim"] = config["hidden_size"] // config["num_attention_heads"]

        config = ModelConfig(
            **{
                key: value
                for key, value in config.items()
                if key in ModelConfig.__annotations__
            }
        )

        model = ModelForCausalLM(config).to(getattr(torch, config.torch_dtype))
        state_dict = load_file(model_path / "model.safetensors")

        if "lm_head.weight" not in state_dict:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

        model.load_state_dict(state_dict)
        return model
