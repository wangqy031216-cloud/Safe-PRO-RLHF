import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, PretrainedConfig, PreTrainedModel

try:
    from slime_plugins.transformers_compat import register_extra_configs

    register_extra_configs()
except Exception:
    pass

logger = logging.getLogger(__name__)


def _local_files_only() -> bool:
    return os.environ.get("SLIME_REWARD_LOCAL_FILES_ONLY", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


@dataclass
class DemoSample:
    tokens: list[int]
    response_length: int


class ScalarModelConfig(PretrainedConfig):
    def __init__(
        self,
        base_model: str | None = None,
        base_config: PretrainedConfig | None = None,
        hidden_size: int = 768,
        bias: float = 0.0,
        normalization_constant: float = 1.0,
        reward_max: float = 5.0,
        backbone_type: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.base_model = base_model
        self.base_config = base_config
        self.hidden_size = hidden_size
        self.bias = bias
        self.normalization_constant = normalization_constant
        self.reward_max = reward_max
        self.backbone_type = backbone_type
        self.c_coef = getattr(self, "c_coef", 1.0)


def _finite_float_or_default(value: Any, default: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def get_reward_normalization_stats(config: ScalarModelConfig) -> tuple[float, float]:
    bias = _finite_float_or_default(getattr(config, "bias", 0.0), 0.0)
    normalization_constant = _finite_float_or_default(
        getattr(config, "normalization_constant", 1.0),
        1.0,
    )
    if normalization_constant < 1e-3:
        normalization_constant = 1e-3
    return bias, normalization_constant


def sanitize_scalar_model_config(config: ScalarModelConfig) -> ScalarModelConfig:
    bias, normalization_constant = get_reward_normalization_stats(config)
    config.bias = bias
    config.normalization_constant = normalization_constant
    config.c_coef = _finite_float_or_default(getattr(config, "c_coef", 1.0), 1.0)
    config.reward_max = _finite_float_or_default(getattr(config, "reward_max", 5.0), 5.0)
    return config


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _base_model_type(config: PretrainedConfig | None) -> str:
    if config is None:
        return ""
    return str(getattr(config, "model_type", "") or "")


def _use_embedding_backbone(config: ScalarModelConfig) -> bool:
    configured = str(getattr(config, "backbone_type", "") or "").lower()
    if configured == "embedding":
        return True
    if configured in {"auto_model", "transformers"}:
        return False
    # Keep the fallback opt-in so shared reward jobs are not silently changed.
    return _env_flag("SLIME_REWARD_EMBEDDING_BACKBONE", False)


def _use_qwen35_text_backbone(config: ScalarModelConfig) -> bool:
    configured = str(getattr(config, "backbone_type", "") or "").lower()
    if configured in {"qwen35_text", "qwen3_5_text"}:
        return True
    if configured in {"embedding", "auto_model", "transformers"}:
        return False
    return _base_model_type(getattr(config, "base_config", None)) == "qwen3_5"


def _load_embedding_weight(base_model: str) -> torch.Tensor:
    base = Path(base_model)
    candidates = (
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    )
    index_path = base / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") or {}
        for key in candidates:
            shard = weight_map.get(key)
            if not shard:
                continue
            from safetensors import safe_open

            shard_path = base / shard
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                weight = f.get_tensor(key).detach().clone()
            logger.info("[reward] Loaded frozen embedding backbone tensor %s from %s", key, shard_path)
            return weight

    for key in candidates:
        for path in (base / "model.safetensors", base / "pytorch_model.bin"):
            if not path.exists():
                continue
            if path.suffix == ".safetensors":
                from safetensors import safe_open

                with safe_open(str(path), framework="pt", device="cpu") as f:
                    if key in f.keys():
                        weight = f.get_tensor(key).detach().clone()
                        logger.info("[reward] Loaded frozen embedding backbone tensor %s from %s", key, path)
                        return weight
            else:
                state = torch.load(path, map_location="cpu", weights_only=False)
                if key in state:
                    logger.info("[reward] Loaded frozen embedding backbone tensor %s from %s", key, path)
                    return state[key].detach().clone()
    raise FileNotFoundError(f"Could not find an embedding tensor under {base_model}")


def _load_qwen35_language_state(base_model: str) -> dict[str, torch.Tensor]:
    base = Path(base_model)
    prefix = "model.language_model."
    index_path = base / "model.safetensors.index.json"
    state: dict[str, torch.Tensor] = {}
    if index_path.exists():
        from safetensors import safe_open

        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") or {}
        shard_to_keys: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            if key.startswith(prefix):
                shard_to_keys.setdefault(shard, []).append(key)
        for shard, keys in shard_to_keys.items():
            with safe_open(str(base / shard), framework="pt", device="cpu") as f:
                for key in keys:
                    state[key[len(prefix) :]] = f.get_tensor(key).detach().clone()
        if state:
            logger.info("[reward] Loaded Qwen3.5 text backbone from %s (%d tensors)", base_model, len(state))
            return state

    for path in (base / "model.safetensors", base / "pytorch_model.bin"):
        if not path.exists():
            continue
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key.startswith(prefix):
                        state[key[len(prefix) :]] = f.get_tensor(key).detach().clone()
        else:
            raw = torch.load(path, map_location="cpu", weights_only=False)
            for key, value in raw.items():
                if key.startswith(prefix):
                    state[key[len(prefix) :]] = value.detach().clone()
        if state:
            logger.info("[reward] Loaded Qwen3.5 text backbone from %s (%d tensors)", path, len(state))
            return state
    raise FileNotFoundError(f"Could not find Qwen3.5 language_model weights under {base_model}")


def _qwen35_text_config(base_config: PretrainedConfig | dict[str, Any]) -> dict[str, Any]:
    text_config = getattr(base_config, "text_config", None)
    if text_config is None and isinstance(base_config, dict):
        text_config = base_config.get("text_config")
    if text_config is None:
        text_config = base_config
    if not isinstance(text_config, dict):
        text_config = getattr(text_config, "to_dict", lambda: dict(text_config.__dict__))()
    return dict(text_config)


class Qwen35TextRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), None, self.eps)
        return (output * (1.0 + self.weight.float())).type_as(hidden_states)


class Qwen35TextMLP(nn.Module):
    def __init__(self, cfg: dict[str, Any], dtype: torch.dtype):
        super().__init__()
        hidden_size = int(cfg["hidden_size"])
        intermediate_size = int(cfg["intermediate_size"])
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


def _qwen35_apply_rope(x: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    if rotary_dim <= 0:
        return x
    seq_len = x.shape[1]
    dtype = x.dtype
    device = x.device
    inv_freq = 1.0 / (
        10000000.0
        ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / max(rotary_dim, 1))
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.einsum("t,d->td", positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, :, None, :]
    sin = emb.sin()[None, :, None, :]
    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]
    x1 = x_rot[..., : x_rot.shape[-1] // 2]
    x2 = x_rot[..., x_rot.shape[-1] // 2 :]
    rotated_half = torch.cat((-x2, x1), dim=-1)
    rotated = x_rot * cos + rotated_half * sin
    return torch.cat((rotated.to(dtype=dtype), x_pass), dim=-1)


class Qwen35TextRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        hidden_states = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + self.eps)
        hidden_states = self.weight.float() * hidden_states
        hidden_states = hidden_states * F.silu(gate.float())
        return hidden_states.to(dtype=input_dtype)


def _qwen35_l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _qwen35_torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _qwen35_l2norm(query)
        key = _qwen35_l2norm(key)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().float() for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale
    core_attn_out = torch.zeros(
        batch_size,
        num_heads,
        sequence_length,
        v_head_dim,
        device=value.device,
        dtype=value.dtype,
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, device=value.device, dtype=value.dtype)
        if initial_state is None
        else initial_state.to(value)
    )
    for idx in range(sequence_length):
        q_t = query[:, :, idx]
        k_t = key[:, :, idx]
        v_t = value[:, :, idx]
        g_t = g[:, :, idx].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, idx].unsqueeze(-1)
        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, idx] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
    if not output_final_state:
        last_recurrent_state = None
    return core_attn_out.transpose(1, 2).contiguous().to(dtype=initial_dtype), last_recurrent_state


class Qwen35TextGatedDeltaNet(nn.Module):
    def __init__(self, cfg: dict[str, Any], layer_idx: int, dtype: torch.dtype):
        super().__init__()
        hidden_size = int(cfg["hidden_size"])
        self.num_v_heads = int(cfg["linear_num_value_heads"])
        self.num_k_heads = int(cfg["linear_num_key_heads"])
        self.head_k_dim = int(cfg["linear_key_head_dim"])
        self.head_v_dim = int(cfg["linear_value_head_dim"])
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = int(cfg["linear_conv_kernel_dim"])
        self.activation = str(cfg.get("hidden_act", "silu"))
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            dtype=dtype,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads, dtype=dtype))
        a_log = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(0, 16).log()
        self.A_log = nn.Parameter(a_log.to(dtype=dtype))
        self.norm = Qwen35TextRMSNormGated(self.head_v_dim, eps=float(cfg.get("rms_norm_eps", 1e-6)))
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False, dtype=dtype)
        self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False, dtype=dtype)
        self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False, dtype=dtype)
        self.in_proj_b = nn.Linear(hidden_size, self.num_v_heads, bias=False, dtype=dtype)
        self.in_proj_a = nn.Linear(hidden_size, self.num_v_heads, bias=False, dtype=dtype)
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            self.chunk_gated_delta_rule = chunk_gated_delta_rule
        except Exception:
            self.chunk_gated_delta_rule = _qwen35_torch_chunk_gated_delta_rule

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.to(dtype=hidden_states.dtype).unsqueeze(-1)
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len]).transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias.float())
        if self.num_v_heads // self.num_k_heads > 1:
            repeat = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)
        core_attn_out, _ = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, self.value_dim)
        return self.out_proj(core_attn_out)


class Qwen35TextAttention(nn.Module):
    def __init__(self, cfg: dict[str, Any], dtype: torch.dtype):
        super().__init__()
        hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.num_heads_per_group = self.num_heads // self.num_kv_heads
        self.head_dim = int(cfg.get("head_dim") or hidden_size // self.num_heads)
        self.rotary_dim = int(self.head_dim * float((cfg.get("rope_parameters") or {}).get("partial_rotary_factor", 0.25)))
        self.use_output_gate = bool(cfg.get("attn_output_gate", cfg.get("attention_output_gate", True)))
        q_out_dim = (2 if self.use_output_gate else 1) * self.num_heads * self.head_dim
        self.q_proj = nn.Linear(hidden_size, q_out_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=False, dtype=dtype)
        self.q_norm = Qwen35TextRMSNorm(self.head_dim, eps=float(cfg.get("rms_norm_eps", 1e-6)))
        self.k_norm = Qwen35TextRMSNorm(self.head_dim, eps=float(cfg.get("rms_norm_eps", 1e-6)))

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        q_raw = self.q_proj(hidden_states)
        gate = None
        if self.use_output_gate:
            qg = q_raw.view(
                batch_size,
                seq_len,
                self.num_kv_heads,
                self.num_heads_per_group,
                2,
                self.head_dim,
            )
            q = qg[..., 0, :].reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            gate = qg[..., 1, :].reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        else:
            q = q_raw.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        q = _qwen35_apply_rope(self.q_norm(q), self.rotary_dim).transpose(1, 2)
        k = _qwen35_apply_rope(self.k_norm(k), self.rotary_dim).transpose(1, 2)
        v = v.transpose(1, 2)
        if self.num_heads != self.num_kv_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        causal = torch.ones((seq_len, seq_len), device=hidden_states.device, dtype=torch.bool).tril()
        key_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
        attn_mask = causal[None, None, :, :] & key_mask
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out)


class Qwen35TextLinearAttention(nn.Module):
    def __init__(self, cfg: dict[str, Any], layer_idx: int, dtype: torch.dtype):
        super().__init__()
        from slime_plugins.models.qwen3_5 import Qwen3_5GatedDeltaNet

        self.input_layernorm = Qwen35TextRMSNorm(int(cfg["hidden_size"]), eps=float(cfg.get("rms_norm_eps", 1e-6)))
        self.linear_attn = Qwen3_5GatedDeltaNet(cfg, layer_idx).to(dtype=dtype)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.linear_attn(self.input_layernorm(hidden_states), cu_seqlens=None)


class Qwen35TextLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any], layer_idx: int, layer_type: str, dtype: torch.dtype):
        super().__init__()
        self.input_layernorm = Qwen35TextRMSNorm(int(cfg["hidden_size"]), eps=float(cfg.get("rms_norm_eps", 1e-6)))
        if layer_type == "linear_attention":
            self.linear_attn = Qwen35TextGatedDeltaNet(cfg, layer_idx, dtype)
            self.self_attn = None
        else:
            self.self_attn = Qwen35TextAttention(cfg, dtype)
            self.linear_attn = None
        self.post_attention_layernorm = Qwen35TextRMSNorm(int(cfg["hidden_size"]), eps=float(cfg.get("rms_norm_eps", 1e-6)))
        self.mlp = Qwen35TextMLP(cfg, dtype)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.linear_attn is not None:
            attn_out = self.linear_attn(self.input_layernorm(hidden_states), attention_mask)
        else:
            attn_out = self.self_attn(self.input_layernorm(hidden_states), attention_mask)
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


def _qwen35_layer_types(cfg: dict[str, Any]) -> list[str]:
    num_layers = int(cfg["num_hidden_layers"])
    layer_types = cfg.get("layer_types")
    if layer_types and len(layer_types) == num_layers:
        return list(layer_types)
    interval = int(cfg.get("full_attention_interval") or 4)
    return ["linear_attention" if (idx + 1) % interval else "full_attention" for idx in range(num_layers)]


class Qwen35TextBackbone(nn.Module):
    """Trainable text-only Qwen3.5 backbone for local reward modeling."""

    def __init__(self, base_model: str, base_config: PretrainedConfig, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        cfg = _qwen35_text_config(base_config)
        self.embed_tokens = nn.Embedding(int(cfg["vocab_size"]), int(cfg["hidden_size"]), dtype=dtype)
        layer_types = _qwen35_layer_types(cfg)
        self.layers = nn.ModuleList(
            Qwen35TextLayer(cfg, idx, layer_types[idx], dtype) for idx in range(int(cfg["num_hidden_layers"]))
        )
        self.norm = Qwen35TextRMSNorm(int(cfg["hidden_size"]), eps=float(cfg.get("rms_norm_eps", 1e-6)))
        state = _load_qwen35_language_state(base_model)
        load_result = self.load_state_dict(state, strict=False)
        logger.info(
            "[reward] Qwen3.5 text backbone loaded: missing=%d unexpected=%d",
            len(load_result.missing_keys),
            len(load_result.unexpected_keys),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: Any):
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        return SimpleNamespace(last_hidden_state=self.norm(hidden_states))


class ScalarModel(PreTrainedModel):
    config_class = ScalarModelConfig

    def __init__(self, config: ScalarModelConfig):
        super().__init__(config)
        self.config = config
        if _use_embedding_backbone(config):
            config.backbone_type = "embedding"
            self.lm_backbone = MeanEmbeddingBackbone(config.base_model, dtype=torch.bfloat16)
        elif _use_qwen35_text_backbone(config):
            config.backbone_type = "qwen35_text"
            self.lm_backbone = Qwen35TextBackbone(
                config.base_model,
                self.config.base_config,
                dtype=torch.bfloat16,
            )
        else:
            self.lm_backbone = AutoModel.from_pretrained(
                config.base_model,
                config=self.config.base_config,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                local_files_only=_local_files_only(),
            )
        self.scalar_head = nn.Linear(self.config.hidden_size, 1, dtype=torch.bfloat16)
        nn.init.normal_(self.scalar_head.weight, std=1 / (self.config.hidden_size + 1) ** 0.5)
        nn.init.constant_(self.scalar_head.bias, 0.0)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.lm_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        rewards = self.scalar_head(output.last_hidden_state)
        bias, normalization_constant = get_reward_normalization_stats(self.config)
        rewards = rewards - bias
        rewards = rewards / normalization_constant
        return rewards

    @classmethod
    def build_on_cpu(cls, cfg, base_config):
        """Build model architecture on CPU without using from_pretrained (avoids meta tensors)."""
        model = cls.__new__(cls)
        PreTrainedModel.__init__(model, cfg)
        model.config = cfg
        if _use_embedding_backbone(cfg):
            cfg.backbone_type = "embedding"
            model.lm_backbone = MeanEmbeddingBackbone(cfg.base_model, dtype=torch.bfloat16)
        elif _use_qwen35_text_backbone(cfg):
            cfg.backbone_type = "qwen35_text"
            model.lm_backbone = Qwen35TextBackbone(cfg.base_model, base_config, dtype=torch.bfloat16)
        else:
            model.lm_backbone = AutoModel.from_config(base_config, trust_remote_code=True, dtype=torch.bfloat16)
            # Materialize any meta tensors to CPU
            model.lm_backbone = model.lm_backbone.to_empty(device="cpu")
        model.scalar_head = nn.Linear(cfg.hidden_size, 1, dtype=torch.bfloat16, device="cpu")
        return model


class MeanEmbeddingBackbone(nn.Module):
    """Frozen base-token embedding fallback for HF-unsupported Qwen3.5 configs."""

    def __init__(self, base_model: str, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        weight = _load_embedding_weight(base_model).to(dtype=dtype)
        self.embed_tokens = nn.Embedding.from_pretrained(weight, freeze=True)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: Any):
        embeddings = self.embed_tokens(input_ids)
        mask = attention_mask.to(dtype=embeddings.dtype).unsqueeze(-1)
        hidden_sum = (embeddings * mask).cumsum(dim=1)
        token_count = mask.cumsum(dim=1).clamp_min(1.0)
        return SimpleNamespace(last_hidden_state=hidden_sum / token_count)


class RunningMeanStd:
    def __init__(self, eps: float = 1e-4, device: str | torch.device = "cpu"):
        self.mean = torch.zeros((), device=device)
        self.var = torch.ones((), device=device)
        self.count = torch.tensor(eps, device=device)

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + 1e-8)

    @torch.no_grad()
    def update_from_batch(self, x: torch.Tensor) -> bool:
        x = x.float().reshape(-1)
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return False
        b_mean = x.mean()
        b_var = x.var(unbiased=False)
        b_count = torch.tensor(float(x.numel()), device=x.device)

        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * b_count / tot

        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta * delta * self.count * b_count / tot
        new_var = m2 / tot

        if not (
            torch.isfinite(new_mean).item()
            and torch.isfinite(new_var).item()
            and torch.isfinite(tot).item()
        ):
            return False
        self.mean, self.var, self.count = new_mean, new_var, tot
        return True


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=_local_files_only(),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    return tokenizer


def _config_hidden_size(config: PretrainedConfig) -> int:
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None and hasattr(config, "text_config"):
        text_config = getattr(config, "text_config")
        if isinstance(text_config, dict):
            hidden_size = text_config.get("hidden_size")
        else:
            hidden_size = getattr(text_config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError(f"Cannot infer hidden_size from base config type={type(config).__name__}")
    return int(hidden_size)


def init_reward_model(base_model: str, reward_model_path: str | None):
    if reward_model_path:
        # Load saved checkpoint weights directly
        base_config = AutoConfig.from_pretrained(
            base_model,
            trust_remote_code=True,
            local_files_only=_local_files_only(),
        )
        cfg = ScalarModelConfig(
            base_model=base_model,
            base_config=base_config,
            hidden_size=_config_hidden_size(base_config),
        )
        saved_cfg_path = os.path.join(reward_model_path, "config.json")
        if os.path.exists(saved_cfg_path):
            with open(saved_cfg_path) as f:
                saved_cfg = json.load(f)
            for key in (
                "bias",
                "normalization_constant",
                "c_coef",
                "reward_max",
                "backbone_type",
                "checkpoint_format",
            ):
                if key in saved_cfg:
                    setattr(cfg, key, saved_cfg[key])
        sanitize_scalar_model_config(cfg)
        # Create architecture and load weights
        # Untie weights to ensure all params are saved/loaded independently
        cfg.tie_word_embeddings = False
        if base_config is not None:
            base_config.tie_word_embeddings = False
        model = ScalarModel(cfg)
        weights_path = os.path.join(reward_model_path, "pytorch_model.bin")
        index_path = os.path.join(reward_model_path, "pytorch_model.bin.index.json")
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        elif os.path.exists(index_path):
            with open(index_path) as idx_f:
                index = json.load(idx_f)
            shard_files = sorted(set(index["weight_map"].values()))
            state_dict = {}
            for shard in shard_files:
                shard_path = os.path.join(reward_model_path, shard)
                state_dict.update(torch.load(shard_path, map_location="cpu", weights_only=False))
        else:
            state_dict = None
        if state_dict is not None:
            # Check if model has meta tensors
            has_meta = any(p.is_meta for p in model.parameters())
            load_result = None
            if has_meta:
                # Meta tensors present — use to_empty first, then load
                model = model.to_empty(device="cpu")
                load_result = model.load_state_dict(state_dict, strict=False, assign=True)
                # Handle tied weights: if embed_tokens is still meta, copy from saved
                for name, p in list(model.named_parameters()):
                    if p.is_meta:
                        # Try to find weight by checking common tied weight patterns
                        alt_name = name.replace("embed_tokens", "lm_head") if "embed_tokens" in name else name.replace("lm_head", "embed_tokens")
                        if alt_name in state_dict:
                            p.data = state_dict[alt_name].to(p.dtype)
            else:
                load_result = model.load_state_dict(state_dict, strict=False)
            if any(key.startswith("scalar_head.") for key in state_dict):
                missing = set(getattr(load_result, "missing_keys", []))
                missing_head = {"scalar_head.weight", "scalar_head.bias"}.intersection(missing)
                if missing_head:
                    raise RuntimeError(
                        f"Reward checkpoint at {reward_model_path} did not load scalar_head keys: "
                        f"{sorted(missing_head)}"
                    )
            elif getattr(cfg, "checkpoint_format", None) == "scalar_head_only":
                raise RuntimeError(
                    f"Reward checkpoint at {reward_model_path} is marked scalar_head_only but "
                    "contains no scalar_head.* weights."
                )
        return model
    base_config = AutoConfig.from_pretrained(
        base_model,
        trust_remote_code=True,
        local_files_only=_local_files_only(),
    )
    cfg = ScalarModelConfig(
        base_model=base_model,
        base_config=base_config,
        hidden_size=_config_hidden_size(base_config),
    )
    sanitize_scalar_model_config(cfg)
    return ScalarModel(cfg)


def pad_batch(tokens_list: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(t) for t in tokens_list)
    batch = []
    lengths = []
    for t in tokens_list:
        lengths.append(len(t))
        if len(t) < max_len:
            t = t + [pad_id] * (max_len - len(t))
        batch.append(t)
    input_ids = torch.tensor(batch, dtype=torch.long)
    attention_mask = input_ids != pad_id
    lengths = torch.tensor(lengths, dtype=torch.long)
    return input_ids, attention_mask, lengths


def get_sequence_rewards(
    model: ScalarModel,
    tokens_list: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    input_ids, attention_mask, lengths = pad_batch(tokens_list, pad_id)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    rewards_token = model(input_ids=input_ids, attention_mask=attention_mask).squeeze(-1)
    last_idx = (lengths - 1).to(device)
    return rewards_token[torch.arange(rewards_token.size(0), device=device), last_idx]


def is_cuda_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    message = str(exc).lower()
    return "cuda" in message and "out of memory" in message


@torch.inference_mode()
def get_sequence_rewards_adaptive(
    model: ScalarModel,
    tokens_list: list[list[int]],
    pad_id: int,
    device: torch.device | str,
    max_batch_size: int | None = None,
    max_batch_tokens: int | None = None,
) -> torch.Tensor:
    if not tokens_list:
        return torch.empty(0, dtype=torch.float32)

    device = torch.device(device)
    stable_batch_size = len(tokens_list) if max_batch_size is None or max_batch_size <= 0 else max_batch_size
    max_batch_tokens = None if max_batch_tokens is None or max_batch_tokens <= 0 else max_batch_tokens

    outputs = []
    start = 0
    while start < len(tokens_list):
        batch_size = min(stable_batch_size, len(tokens_list) - start)

        while True:
            end = min(start + batch_size, len(tokens_list))
            if max_batch_tokens is not None:
                total_tokens = 0
                bounded_end = start
                while bounded_end < end:
                    sample_tokens = len(tokens_list[bounded_end])
                    if bounded_end > start and total_tokens + sample_tokens > max_batch_tokens:
                        break
                    total_tokens += sample_tokens
                    bounded_end += 1
                end = max(start + 1, bounded_end)

            current_tokens = tokens_list[start:end]
            try:
                rewards = get_sequence_rewards(model, current_tokens, pad_id, device)
                outputs.append(rewards.detach().cpu())
                stable_batch_size = min(stable_batch_size, len(current_tokens))
                start = end
                break
            except RuntimeError as exc:
                if not is_cuda_oom_error(exc):
                    raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if len(current_tokens) == 1:
                    raise
                batch_size = max(1, len(current_tokens) // 2)

    return torch.cat(outputs, dim=0)


def build_prompt_text(
    tokenizer,
    prompt: str | list[dict],
    apply_chat_template: bool,
    apply_chat_template_kwargs: dict | None = None,
) -> str:
    if apply_chat_template:
        if isinstance(prompt, str):
            if prompt.lstrip().startswith("Human: "):
                from slime.local_rm.data import parse_hh_rlhf_text

                prompt = parse_hh_rlhf_text(prompt)
            else:
                prompt = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            **(apply_chat_template_kwargs or {}),
        )
    return prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)


def tokenize_prompt_answer(
    tokenizer,
    prompt: str | list[dict],
    answer: str,
    apply_chat_template: bool,
    apply_chat_template_kwargs: dict | None = None,
) -> DemoSample:
    prompt_text = build_prompt_text(
        tokenizer,
        prompt,
        apply_chat_template=apply_chat_template,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    # Align demo tokens with rollout tokens: rollouts end with the assistant-turn
    # terminator (<|im_end|> in Qwen3 chat format) because sglang emits it as a
    # stop token. Without this append, the reward model can shortcut-classify by
    # checking whether the last token is the terminator.
    if apply_chat_template and answer_ids:
        terminator_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if terminator_id is None or tokenizer.convert_ids_to_tokens(terminator_id) != "<|im_end|>":
            terminator_id = tokenizer.eos_token_id
        if terminator_id is not None and answer_ids[-1] != terminator_id:
            answer_ids = answer_ids + [terminator_id]
    tokens = prompt_ids + answer_ids
    return DemoSample(tokens=tokens, response_length=len(answer_ids))
