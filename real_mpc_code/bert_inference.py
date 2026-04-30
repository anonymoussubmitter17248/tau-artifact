from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from .gpt2_inference import (
    ATTN_VALUE_TRUNC_DIGIT_BITS,
    DEFAULT_LAYERNORM_PATH,
    PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
    PUBLIC_SCALE_TRUNC_DIGIT_BITS,
    _add_same_ring_truncation_modes,
    _add_truncation_modes,
    _attn_context,
    _active_attention_scale_shift_bits,
    _encode_public_tensor,
    _load_selected_gelu_bundle,
    linear_compute_ring_bits,
    linear_intermediate_output_ring_bits,
    linear_norm_input_compute_ring_bits,
    _matmul_private,
    _matmul_public,
    _matmul_raw_with_prefix,
    _session_timed,
    _scale_attention_scores_plain,
    _scale_attention_scores_shared,
    _use_model_owner_linear_for_prefix,
    _warm_same_ring_truncation_modes,
    _warm_truncation_modes,
    _maybe_dump_shared_trace,
    _norm_affine_fusion_enabled,
    private_linear_mode_name,
    private_linear_owner_rank,
)
from .offline_dealer import OfflineDealer, _random_unsigned
from .precision_configs import retarget_gelu_config, retarget_layernorm_config, retarget_softmax_config
from .protocols import (
    load_selected_layernorm_config,
    pi_gelu_selected_q5_k6,
    pi_layer_norm_selected,
    preload_selected_gelu_q5_k6,
    preload_selected_layernorm,
    warm_selected_gelu_q5_k6,
    warm_selected_layernorm,
)
from .radix_softmax import (
    RealRadixSoftmaxConfig,
    pi_radix_softmax,
    preload_radix_softmax,
    warm_radix_softmax,
)
from .reference import eval_quantized_centered_quadratic_gelu, eval_selected_layernorm
from .runtime import RealMPCSession, RealSharedTensor, ars_shift, int_matmul, wrap_signed


DEFAULT_BERT_GELU_PATH = Path(__file__).resolve().parents[1] / "research_exploration" / "selected_quantized_quadratic_gelu_targets.json"
DEFAULT_BERT_LAYERNORM_PATH = DEFAULT_LAYERNORM_PATH
DEFAULT_BERT_INPUT_STD = 0.25
DEFAULT_BERT_INPUT_MODE = "post_embedding_layernorm"


@dataclass(frozen=True)
class BERTEncoderPreset:
    id: str
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    layer_norm_epsilon: float
    initializer_std: float


BERT_ENCODER_PRESETS: dict[str, BERTEncoderPreset] = {
    "bert-base": BERTEncoderPreset(
        id="bert-base",
        hidden_size=768,
        intermediate_size=3072,
        num_attention_heads=12,
        num_hidden_layers=12,
        layer_norm_epsilon=1e-12,
        initializer_std=0.02,
    ),
    "bert-large": BERTEncoderPreset(
        id="bert-large",
        hidden_size=1024,
        intermediate_size=4096,
        num_attention_heads=16,
        num_hidden_layers=24,
        layer_norm_epsilon=1e-12,
        initializer_std=0.02,
    ),
}


def canonical_bert_preset_name(raw: str) -> str:
    value = str(raw).strip().lower()
    aliases = {
        "bert-base": "bert-base",
        "base": "bert-base",
        "bert_large": "bert-large",
        "bert-large": "bert-large",
        "large": "bert-large",
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(f"unsupported BERT preset: {raw}") from exc


def get_bert_preset(raw: str) -> BERTEncoderPreset:
    return BERT_ENCODER_PRESETS[canonical_bert_preset_name(raw)]


def build_selected_bert_layernorm_config(path: Path | str, *, hidden_size: int, eps: float) -> dict:
    cfg = dict(load_selected_layernorm_config(Path(path)))
    cfg["hidden_dim"] = int(hidden_size)
    cfg["eps"] = float(eps)
    return cfg


def synthetic_bert_input_encoded(
    *,
    preset: str | BERTEncoderPreset,
    batch_size: int,
    seq_len: int,
    frac_bits: int,
    total_bits: int,
    device: torch.device | str,
    seed: int = 20260413,
    std: float = DEFAULT_BERT_INPUT_STD,
    input_mode: str = DEFAULT_BERT_INPUT_MODE,
) -> torch.Tensor:
    spec = preset if isinstance(preset, BERTEncoderPreset) else get_bert_preset(preset)
    device_obj = torch.device(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    values = torch.randn(
        (int(batch_size), int(seq_len), int(spec.hidden_size)),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    ) * float(std)
    mode = str(input_mode).strip().lower()
    if mode == "post_embedding_layernorm":
        mean = values.mean(dim=-1, keepdim=True)
        centered = values - mean
        variance = centered.square().mean(dim=-1, keepdim=True)
        values = centered / torch.sqrt(variance + float(spec.layer_norm_epsilon))
    elif mode not in {"raw", "none"}:
        raise ValueError(f"unsupported BERT synthetic input mode: {input_mode}")
    encoded = torch.round(values.to(torch.float64) * float(1 << int(frac_bits))).to(torch.int64)
    if device_obj.type != "cpu":
        encoded = encoded.to(device_obj)
    return wrap_signed(encoded, int(total_bits), device=device_obj)


def secret_share_encoded_input(
    encoded: torch.Tensor,
    *,
    rank: int,
    total_bits: int,
    device: torch.device | str,
    seed: int = 20260414,
) -> torch.Tensor:
    device_obj = torch.device(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    mask = _random_unsigned(tuple(encoded.shape), int(total_bits), generator=generator, device=device_obj)
    if int(rank) == 0:
        return wrap_signed(encoded.to(device_obj) - mask, int(total_bits), device=device_obj)
    return wrap_signed(mask, int(total_bits), device=device_obj)


def _stable_tensor_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) & ((1 << 63) - 1)


class SyntheticBERTWeights:
    def __init__(
        self,
        preset: BERTEncoderPreset,
        *,
        frac_bits: int,
        device: torch.device | str,
        base_seed: int = 20260413,
    ) -> None:
        self.preset = preset
        self.frac_bits = int(frac_bits)
        self.device = torch.device(device)
        self.base_seed = int(base_seed)
        self._cache: dict[str, torch.Tensor] = {}

    def _normal_encoded(self, key: str, shape: tuple[int, ...]) -> torch.Tensor:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_stable_tensor_seed(self.base_seed, key))
        value = torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu") * float(self.preset.initializer_std)
        encoded = _encode_public_tensor(value, frac_bits=self.frac_bits)
        if self.device.type != "cpu":
            encoded = encoded.to(self.device)
        self._cache[key] = encoded
        return encoded

    def _constant_encoded(self, key: str, shape: tuple[int, ...], value: float) -> torch.Tensor:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        tensor = torch.full(shape, float(value), dtype=torch.float32, device="cpu")
        encoded = _encode_public_tensor(tensor, frac_bits=self.frac_bits)
        if self.device.type != "cpu":
            encoded = encoded.to(self.device)
        self._cache[key] = encoded
        return encoded

    def _zeros_encoded(self, key: str, shape: tuple[int, ...]) -> torch.Tensor:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        encoded = torch.zeros(shape, dtype=torch.int64, device=self.device)
        self._cache[key] = encoded
        return encoded

    def layernorm_weight(self, layer_idx: int, which: str) -> torch.Tensor:
        return self._constant_encoded(
            f"layer{int(layer_idx)}.{which}.weight",
            (int(self.preset.hidden_size),),
            1.0,
        )

    def layernorm_bias(self, layer_idx: int, which: str) -> torch.Tensor:
        return self._zeros_encoded(
            f"layer{int(layer_idx)}.{which}.bias",
            (int(self.preset.hidden_size),),
        )

    def query_weight(self, layer_idx: int) -> torch.Tensor:
        return self._normal_encoded(
            f"layer{int(layer_idx)}.query.weight",
            (int(self.preset.hidden_size), int(self.preset.hidden_size)),
        )

    def query_bias(self, layer_idx: int) -> torch.Tensor:
        return self._zeros_encoded(f"layer{int(layer_idx)}.query.bias", (int(self.preset.hidden_size),))

    def key_weight(self, layer_idx: int) -> torch.Tensor:
        return self._normal_encoded(
            f"layer{int(layer_idx)}.key.weight",
            (int(self.preset.hidden_size), int(self.preset.hidden_size)),
        )

    def key_bias(self, layer_idx: int) -> torch.Tensor:
        return self._zeros_encoded(f"layer{int(layer_idx)}.key.bias", (int(self.preset.hidden_size),))

    def value_weight(self, layer_idx: int) -> torch.Tensor:
        return self._normal_encoded(
            f"layer{int(layer_idx)}.value.weight",
            (int(self.preset.hidden_size), int(self.preset.hidden_size)),
        )

    def value_bias(self, layer_idx: int) -> torch.Tensor:
        return self._zeros_encoded(f"layer{int(layer_idx)}.value.bias", (int(self.preset.hidden_size),))

    def attn_out_weight(self, layer_idx: int) -> torch.Tensor:
        return self._normal_encoded(
            f"layer{int(layer_idx)}.attn_out.weight",
            (int(self.preset.hidden_size), int(self.preset.hidden_size)),
        )

    def attn_out_bias(self, layer_idx: int) -> torch.Tensor:
        return self._zeros_encoded(f"layer{int(layer_idx)}.attn_out.bias", (int(self.preset.hidden_size),))

    def ffn_in_weight(self, layer_idx: int) -> torch.Tensor:
        return self._normal_encoded(
            f"layer{int(layer_idx)}.ffn_in.weight",
            (int(self.preset.hidden_size), int(self.preset.intermediate_size)),
        )

    def ffn_in_bias(self, layer_idx: int) -> torch.Tensor:
        return self._zeros_encoded(f"layer{int(layer_idx)}.ffn_in.bias", (int(self.preset.intermediate_size),))

    def ffn_out_weight(self, layer_idx: int) -> torch.Tensor:
        return self._normal_encoded(
            f"layer{int(layer_idx)}.ffn_out.weight",
            (int(self.preset.intermediate_size), int(self.preset.hidden_size)),
        )

    def ffn_out_bias(self, layer_idx: int) -> torch.Tensor:
        return self._zeros_encoded(f"layer{int(layer_idx)}.ffn_out.bias", (int(self.preset.hidden_size),))


def _radix_softmax_square_plain(scores_fp: torch.Tensor, config: RealRadixSoftmaxConfig) -> torch.Tensor:
    seq_len = int(scores_fp.shape[-1])
    flat_rows = scores_fp.reshape(-1, seq_len)
    out = config.plain_protocol.row_softmax_encoded(flat_rows)
    return out.reshape_as(scores_fp)


def preload_private_bert(
    dealer: OfflineDealer,
    *,
    preset: str,
    input_shape: tuple[int, int],
    gelu_path: Path | str = DEFAULT_BERT_GELU_PATH,
    layernorm_path: Path | str = DEFAULT_BERT_LAYERNORM_PATH,
    prefix: str = "bert",
) -> None:
    spec = get_bert_preset(preset)
    weights = SyntheticBERTWeights(spec, frac_bits=dealer.frac_bits, device=dealer.device)
    gelu_config = retarget_gelu_config(_load_selected_gelu_bundle(Path(gelu_path))[0], frac_bits=dealer.frac_bits)
    layernorm_config = retarget_layernorm_config(
        build_selected_bert_layernorm_config(
            layernorm_path,
            hidden_size=spec.hidden_size,
            eps=spec.layer_norm_epsilon,
        ),
        frac_bits=dealer.frac_bits,
        ring_bits=dealer.total_bits,
    )
    softmax_config = retarget_softmax_config(RealRadixSoftmaxConfig.default(device=dealer.device), frac_bits=dealer.frac_bits)
    norm_affine_fusion = _norm_affine_fusion_enabled()
    batch, seq_len = int(input_shape[0]), int(input_shape[1])
    head_dim = int(spec.hidden_size) // int(spec.num_attention_heads)
    attn_scores_shape = (batch, int(spec.num_attention_heads), seq_len, seq_len)
    attn_value_shape = (batch, int(spec.num_attention_heads), seq_len, head_dim)
    hidden_shape = (batch, seq_len, int(spec.hidden_size))
    hidden_flat = (batch * seq_len, int(spec.hidden_size))
    ffn_shape = (batch, seq_len, int(spec.intermediate_size))
    ffn_flat = (batch * seq_len, int(spec.intermediate_size))
    q_shape = (batch, int(spec.num_attention_heads), seq_len, head_dim)
    k_t_shape = (batch, int(spec.num_attention_heads), head_dim, seq_len)
    v_shape = (batch, int(spec.num_attention_heads), seq_len, head_dim)
    linear_ring_bits = linear_compute_ring_bits(dealer.total_bits)
    norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(dealer.total_bits)
    linear_inner_ring_bits = linear_intermediate_output_ring_bits(dealer.total_bits)
    attn_scale_shift_bits = _active_attention_scale_shift_bits(head_dim, ring_bits=linear_ring_bits)
    qk_scale_trunc_bits = dealer.frac_bits + int(attn_scale_shift_bits) if attn_scale_shift_bits is not None else 2 * dealer.frac_bits

    for layer_idx in range(int(spec.num_hidden_layers)):
        preload_selected_layernorm(
            dealer,
            shape=hidden_shape,
            layernorm_config=layernorm_config,
            prefix=f"{prefix}/layer{layer_idx}/ln1",
            ring_bits=dealer.total_bits,
            frac_bits=dealer.frac_bits,
            fold_affine=norm_affine_fusion,
        )
        preload_selected_layernorm(
            dealer,
            shape=hidden_shape,
            layernorm_config=layernorm_config,
            prefix=f"{prefix}/layer{layer_idx}/ln2",
            ring_bits=dealer.total_bits,
            frac_bits=dealer.frac_bits,
            fold_affine=norm_affine_fusion,
        )
        preload_selected_gelu_q5_k6(
            dealer,
            shape=ffn_shape,
            gelu_config=gelu_config,
            prefix=f"{prefix}/layer{layer_idx}/gelu",
            ring_bits=linear_inner_ring_bits,
            frac_bits=dealer.frac_bits,
        )
        preload_radix_softmax(
            dealer,
            shape=attn_scores_shape,
            config=softmax_config,
            prefix=f"{prefix}/layer{layer_idx}/softmax",
        )
        dealer.add_matmul_triple(
            f"{prefix}/layer{layer_idx}/qk",
            q_shape,
            k_t_shape,
            ring_bits=linear_ring_bits,
        )
        _add_truncation_modes(
            dealer,
            f"{prefix}/layer{layer_idx}/qk/scale_trunc",
            attn_scores_shape,
            input_ring_bits=linear_ring_bits,
            output_ring_bits=linear_inner_ring_bits,
            trunc_bits=qk_scale_trunc_bits,
            digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
        )
        dealer.add_matmul_triple(
            f"{prefix}/layer{layer_idx}/pv",
            attn_scores_shape,
            v_shape,
            ring_bits=linear_ring_bits,
        )
        _add_truncation_modes(
            dealer,
            f"{prefix}/layer{layer_idx}/pv/trunc",
            attn_value_shape,
            input_ring_bits=linear_ring_bits,
            output_ring_bits=linear_inner_ring_bits,
            trunc_bits=dealer.frac_bits,
            digit_bits=ATTN_VALUE_TRUNC_DIGIT_BITS,
        )
        for linear_name, output_shape in (
            ("query", hidden_shape),
            ("key", hidden_shape),
            ("value", hidden_shape),
            ("attn_out", hidden_shape),
            ("ffn_in", ffn_shape),
            ("ffn_out", hidden_shape),
        ):
            _add_truncation_modes(
                dealer,
                f"{prefix}/layer{layer_idx}/{linear_name}_trunc",
                output_shape,
                input_ring_bits=norm_input_linear_ring_bits if linear_name in {"query", "key", "value", "ffn_in"} else linear_ring_bits,
                output_ring_bits=linear_inner_ring_bits if linear_name in {"query", "key", "value", "ffn_in"} else dealer.total_bits,
                trunc_bits=dealer.frac_bits,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
            )

        if not norm_affine_fusion:
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln1_weight",
                weights.layernorm_weight(layer_idx, "ln1"),
                ring_bits=dealer.total_bits,
            )
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln1_bias",
                weights.layernorm_bias(layer_idx, "ln1"),
                ring_bits=dealer.total_bits,
            )
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln2_weight",
                weights.layernorm_weight(layer_idx, "ln2"),
                ring_bits=dealer.total_bits,
            )
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln2_bias",
                weights.layernorm_bias(layer_idx, "ln2"),
                ring_bits=dealer.total_bits,
            )

        for bias_name, tensor in (
            ("query_bias", weights.query_bias(layer_idx)),
            ("key_bias", weights.key_bias(layer_idx)),
            ("value_bias", weights.value_bias(layer_idx)),
            ("attn_out_bias", weights.attn_out_bias(layer_idx)),
            ("ffn_in_bias", weights.ffn_in_bias(layer_idx)),
            ("ffn_out_bias", weights.ffn_out_bias(layer_idx)),
        ):
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/{bias_name}",
                tensor,
                ring_bits=dealer.total_bits,
            )

        linear_specs = (
            ("query", weights.query_weight(layer_idx), hidden_flat),
            ("key", weights.key_weight(layer_idx), hidden_flat),
            ("value", weights.value_weight(layer_idx), hidden_flat),
            ("attn_out", weights.attn_out_weight(layer_idx), hidden_flat),
            ("ffn_in", weights.ffn_in_weight(layer_idx), hidden_flat),
            ("ffn_out", weights.ffn_out_weight(layer_idx), ffn_flat),
        )
        for linear_name, weight, left_shape in linear_specs:
            preproc_key = f"{prefix}/layer{layer_idx}/{linear_name}/matmul"
            if not _use_model_owner_linear_for_prefix(preproc_key):
                dealer.add_shared_tensor(
                    f"{prefix}/layer{layer_idx}/{linear_name}_weight",
                    weight,
                    ring_bits=dealer.total_bits,
                )
                dealer.add_masked_right_matmul_preproc(
                    preproc_key,
                    left_shape,
                    weight,
                    ring_bits=norm_input_linear_ring_bits if linear_name in {"query", "key", "value", "ffn_in"} else linear_ring_bits,
                )


class PlainBERTReference:
    def __init__(
        self,
        *,
        preset: str,
        device: torch.device | str = "cpu",
        frac_bits: int = 12,
        total_bits: int = 52,
        gelu_path: Path | str = DEFAULT_BERT_GELU_PATH,
        layernorm_path: Path | str = DEFAULT_BERT_LAYERNORM_PATH,
    ) -> None:
        self.spec = get_bert_preset(preset)
        self.device = torch.device(device)
        self.frac_bits = int(frac_bits)
        self.total_bits = int(total_bits)
        self.head_dim = int(self.spec.hidden_size) // int(self.spec.num_attention_heads)
        self.attn_scale_encoded = int(round((1.0 / math.sqrt(self.head_dim)) * (1 << self.frac_bits)))
        self.attn_scale_shift_bits = _active_attention_scale_shift_bits(
            self.head_dim,
            ring_bits=linear_compute_ring_bits(self.total_bits),
        )
        self.weights = SyntheticBERTWeights(self.spec, frac_bits=self.frac_bits, device=self.device)
        self.gelu_config = retarget_gelu_config(_load_selected_gelu_bundle(Path(gelu_path))[0], frac_bits=self.frac_bits)
        self.layernorm_config = retarget_layernorm_config(
            build_selected_bert_layernorm_config(
                layernorm_path,
                hidden_size=self.spec.hidden_size,
                eps=self.spec.layer_norm_epsilon,
            ),
            frac_bits=self.frac_bits,
            ring_bits=self.total_bits,
        )
        self.softmax_config = retarget_softmax_config(RealRadixSoftmaxConfig.default(device=self.device), frac_bits=self.frac_bits)

    def forward_reference_encoded(self, encoded_input: torch.Tensor) -> torch.Tensor:
        x_fp = encoded_input.to(self.device, dtype=torch.int64)
        batch, seq_len, _ = x_fp.shape
        for layer_idx in range(int(self.spec.num_hidden_layers)):
            residual = x_fp
            q = _public_linear_plain(
                x_fp,
                self.weights.query_weight(layer_idx),
                self.weights.query_bias(layer_idx),
                ring_bits=self.total_bits,
                frac_bits=self.frac_bits,
            )
            k = _public_linear_plain(
                x_fp,
                self.weights.key_weight(layer_idx),
                self.weights.key_bias(layer_idx),
                ring_bits=self.total_bits,
                frac_bits=self.frac_bits,
            )
            v = _public_linear_plain(
                x_fp,
                self.weights.value_weight(layer_idx),
                self.weights.value_bias(layer_idx),
                ring_bits=self.total_bits,
                frac_bits=self.frac_bits,
            )
            q = q.reshape(batch, seq_len, int(self.spec.num_attention_heads), self.head_dim).transpose(1, 2)
            k = k.reshape(batch, seq_len, int(self.spec.num_attention_heads), self.head_dim).transpose(1, 2)
            v = v.reshape(batch, seq_len, int(self.spec.num_attention_heads), self.head_dim).transpose(1, 2)
            scores_raw = int_matmul(q, k.transpose(-1, -2))
            scores_fp = _scale_attention_scores_plain(
                scores_raw,
                scale_encoded=self.attn_scale_encoded,
                scale_shift_bits=self.attn_scale_shift_bits,
                frac_bits=self.frac_bits,
                ring_bits=self.total_bits,
                device=self.device,
            )
            probs_fp = _radix_softmax_square_plain(scores_fp, self.softmax_config)
            attn_out_raw = int_matmul(probs_fp, v)
            attn_out = wrap_signed(ars_shift(attn_out_raw, self.frac_bits), self.total_bits, device=self.device)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, int(self.spec.hidden_size))
            attn_out = _public_linear_plain(
                attn_out,
                self.weights.attn_out_weight(layer_idx),
                self.weights.attn_out_bias(layer_idx),
                ring_bits=self.total_bits,
                frac_bits=self.frac_bits,
            )
            x_fp = eval_selected_layernorm(
                wrap_signed(residual + attn_out, self.total_bits, device=self.device),
                self.weights.layernorm_weight(layer_idx, "ln1"),
                self.weights.layernorm_bias(layer_idx, "ln1"),
                layernorm_config=self.layernorm_config,
                total_bits=self.total_bits,
            )
            residual = x_fp
            ffn_in = _public_linear_plain(
                x_fp,
                self.weights.ffn_in_weight(layer_idx),
                self.weights.ffn_in_bias(layer_idx),
                ring_bits=self.total_bits,
                frac_bits=self.frac_bits,
            )
            ffn_act = eval_quantized_centered_quadratic_gelu(
                ffn_in,
                gelu_config=self.gelu_config,
                total_bits=self.total_bits,
            )
            ffn_out = _public_linear_plain(
                ffn_act,
                self.weights.ffn_out_weight(layer_idx),
                self.weights.ffn_out_bias(layer_idx),
                ring_bits=self.total_bits,
                frac_bits=self.frac_bits,
            )
            x_fp = eval_selected_layernorm(
                wrap_signed(residual + ffn_out, self.total_bits, device=self.device),
                self.weights.layernorm_weight(layer_idx, "ln2"),
                self.weights.layernorm_bias(layer_idx, "ln2"),
                layernorm_config=self.layernorm_config,
                total_bits=self.total_bits,
            )
        return x_fp


def _public_linear_plain(
    x_fp: torch.Tensor,
    weight_fp: torch.Tensor,
    bias_fp: torch.Tensor | None,
    *,
    ring_bits: int,
    frac_bits: int,
) -> torch.Tensor:
    x_flat = x_fp.reshape(-1, x_fp.shape[-1])
    raw = int_matmul(x_flat, weight_fp).reshape(*x_fp.shape[:-1], weight_fp.shape[-1])
    out = wrap_signed(ars_shift(raw, frac_bits), ring_bits, device=x_fp.device)
    if bias_fp is not None:
        out = wrap_signed(out + bias_fp.to(x_fp.device), ring_bits, device=x_fp.device)
    return out


def _bert_attn_scores(
    session: RealMPCSession,
    q: RealSharedTensor,
    k_t: RealSharedTensor,
    *,
    prefix: str,
    scale_encoded: int,
    scale_shift_bits: int | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    output_ring_bits = q.ring_bits
    compute_ring_bits = linear_compute_ring_bits(output_ring_bits)
    q_matmul = q if compute_ring_bits == output_ring_bits else q.downcast(compute_ring_bits)
    k_matmul = k_t if compute_ring_bits == k_t.ring_bits else k_t.downcast(compute_ring_bits)
    raw = _matmul_raw_with_prefix(session, q_matmul, k_matmul, prefix=prefix, name=f"{name}_raw" if name else None)
    return _scale_attention_scores_shared(
        session,
        raw,
        out_frac_bits=q.frac_bits,
        scale_encoded=scale_encoded,
        scale_shift_bits=scale_shift_bits,
        prefix=prefix,
        output_ring_bits=output_ring_bits,
        name=name,
    )


class RealPrivateBERTEncoder:
    def __init__(
        self,
        session: RealMPCSession | None,
        *,
        preset: str,
        gelu_path: Path | str = DEFAULT_BERT_GELU_PATH,
        layernorm_path: Path | str = DEFAULT_BERT_LAYERNORM_PATH,
        device: torch.device | str = "cpu",
        frac_bits: int = 12,
        total_bits: int = 52,
        online_preproc_mode: Literal["resident", "layer_stream", "softmax_stream"] = "resident",
    ) -> None:
        self.session = session
        self.spec = get_bert_preset(preset)
        self.device = torch.device(device)
        self.gelu_path = Path(gelu_path)
        self.layernorm_path = Path(layernorm_path)
        self.online_preproc_mode = str(online_preproc_mode)
        if self.online_preproc_mode not in {"resident", "layer_stream", "softmax_stream"}:
            raise ValueError("online_preproc_mode must be 'resident', 'layer_stream', or 'softmax_stream'")
        self.frac_bits = int(frac_bits if session is None else session.frac_bits)
        self.total_bits = int(total_bits if session is None else session.default_ring_bits)
        self.private_linear_mode = private_linear_mode_name()
        self.private_linear_owner_rank = int(private_linear_owner_rank())
        self.gelu_config = retarget_gelu_config(_load_selected_gelu_bundle(self.gelu_path)[0], frac_bits=self.frac_bits)
        self.layernorm_config = retarget_layernorm_config(
            build_selected_bert_layernorm_config(
                self.layernorm_path,
                hidden_size=self.spec.hidden_size,
                eps=self.spec.layer_norm_epsilon,
            ),
            frac_bits=self.frac_bits,
            ring_bits=self.total_bits,
        )
        self.softmax_config = retarget_softmax_config(RealRadixSoftmaxConfig.default(device=self.device), frac_bits=self.frac_bits)
        self.norm_affine_fusion = _norm_affine_fusion_enabled()
        self.head_dim = int(self.spec.hidden_size) // int(self.spec.num_attention_heads)
        self.attn_scale_encoded = int(round((1.0 / math.sqrt(self.head_dim)) * (1 << self.frac_bits)))
        self.attn_scale_shift_bits = _active_attention_scale_shift_bits(
            self.head_dim,
            ring_bits=linear_compute_ring_bits(self.total_bits),
        )
        self._prepared_online_shapes: set[tuple[str, tuple[int, int]]] = set()
        self._layernorm_shares: dict[str, RealSharedTensor] = {}
        self._model_shares: dict[str, RealSharedTensor] = {}
        self._model_owner_preproc_generator = torch.Generator()
        self._model_owner_preproc_generator.manual_seed(20260411)
        self.load_fixed_linear_weights = (
            self.private_linear_mode == "model_owner_preproc"
            and self.session is not None
            and int(self.session.rank) == int(self.private_linear_owner_rank)
        )
        self.weights = SyntheticBERTWeights(self.spec, frac_bits=self.frac_bits, device=self.device)

    @property
    def n_layer(self) -> int:
        return int(self.spec.num_hidden_layers)

    @property
    def n_head(self) -> int:
        return int(self.spec.num_attention_heads)

    @property
    def n_embd(self) -> int:
        return int(self.spec.hidden_size)

    def bind_session(self, session: RealMPCSession | None) -> None:
        self.session = session
        self._prepared_online_shapes = set()
        self._layernorm_shares = {}
        self._model_shares = {}
        if session is None:
            self.load_fixed_linear_weights = False
            return
        self.frac_bits = int(session.frac_bits)
        self.total_bits = int(session.default_ring_bits)
        self.device = session.device
        self.gelu_config = retarget_gelu_config(_load_selected_gelu_bundle(self.gelu_path)[0], frac_bits=self.frac_bits)
        self.layernorm_config = retarget_layernorm_config(
            build_selected_bert_layernorm_config(
                self.layernorm_path,
                hidden_size=self.spec.hidden_size,
                eps=self.spec.layer_norm_epsilon,
            ),
            frac_bits=self.frac_bits,
            ring_bits=self.total_bits,
        )
        self.softmax_config = retarget_softmax_config(RealRadixSoftmaxConfig.default(device=self.device), frac_bits=self.frac_bits)
        self.attn_scale_encoded = int(round((1.0 / math.sqrt(self.head_dim)) * (1 << self.frac_bits)))
        self.attn_scale_shift_bits = _active_attention_scale_shift_bits(
            self.head_dim,
            ring_bits=linear_compute_ring_bits(self.total_bits),
        )
        self.load_fixed_linear_weights = (
            self.private_linear_mode == "model_owner_preproc"
            and int(session.rank) == int(self.private_linear_owner_rank)
        )
        self.weights = SyntheticBERTWeights(self.spec, frac_bits=self.frac_bits, device=self.device)

    def _cache_layernorm_share(self, cache_key: str, *, name: str, prefix: str) -> None:
        if cache_key in self._layernorm_shares:
            return
        self._layernorm_shares[cache_key] = self.session.share_from_cache(
            prefix,
            frac_bits=self.session.frac_bits,
            ring_bits=self.session.default_ring_bits,
            name=name,
            count_preproc=False,
        )

    def _prepare_layernorm_shares(self, *, prefix: str) -> None:
        if self.norm_affine_fusion:
            return
        for layer_idx in range(int(self.spec.num_hidden_layers)):
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln1.weight",
                name=f"layer{layer_idx}.ln1_weight",
                prefix=f"{prefix}/layer{layer_idx}/ln1_weight",
            )
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln1.bias",
                name=f"layer{layer_idx}.ln1_bias",
                prefix=f"{prefix}/layer{layer_idx}/ln1_bias",
            )
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln2.weight",
                name=f"layer{layer_idx}.ln2_weight",
                prefix=f"{prefix}/layer{layer_idx}/ln2_weight",
            )
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln2.bias",
                name=f"layer{layer_idx}.ln2_bias",
                prefix=f"{prefix}/layer{layer_idx}/ln2_bias",
            )

    def _cache_model_share(self, cache_key: str, *, prefix: str, name: str) -> None:
        if cache_key in self._model_shares:
            return
        self._model_shares[cache_key] = self.session.share_from_cache(
            prefix,
            frac_bits=self.session.frac_bits,
            ring_bits=self.session.default_ring_bits,
            name=name,
            count_preproc=False,
        )

    def _prepare_model_shares(self, *, prefix: str) -> None:
        for layer_idx in range(int(self.spec.num_hidden_layers)):
            layer_prefix = f"{prefix}/layer{layer_idx}"
            for suffix in (
                "query_bias",
                "key_bias",
                "value_bias",
                "attn_out_bias",
                "ffn_in_bias",
                "ffn_out_bias",
            ):
                self._cache_model_share(
                    f"layer{layer_idx}.{suffix}",
                    prefix=f"{layer_prefix}/{suffix}",
                    name=f"layer{layer_idx}.{suffix}",
                )
            for linear_name in ("query", "key", "value", "attn_out", "ffn_in", "ffn_out"):
                if _use_model_owner_linear_for_prefix(f"{layer_prefix}/{linear_name}/matmul"):
                    continue
                self._cache_model_share(
                    f"layer{layer_idx}.{linear_name}_weight",
                    prefix=f"{layer_prefix}/{linear_name}_weight",
                    name=f"layer{layer_idx}.{linear_name}_weight",
                )

    def prepare_static_online_state(self, *, prefix: str = "bert") -> None:
        self._prepare_layernorm_shares(prefix=prefix)
        self._prepare_model_shares(prefix=prefix)

    def preload(self, dealer: OfflineDealer, *, input_shape: tuple[int, int], prefix: str = "bert") -> None:
        preload_private_bert(
            dealer,
            preset=self.spec.id,
            input_shape=input_shape,
            gelu_path=self.gelu_path,
            layernorm_path=self.layernorm_path,
            prefix=prefix,
        )

    def _model_owner_preproc_specs(self, *, prefix: str, input_shape: tuple[int, int]) -> list[dict[str, object]]:
        batch, seq_len = int(input_shape[0]), int(input_shape[1])
        hidden_flat = (batch * seq_len, int(self.spec.hidden_size))
        ffn_flat = (batch * seq_len, int(self.spec.intermediate_size))
        specs: list[dict[str, object]] = []
        for layer_idx in range(int(self.spec.num_hidden_layers)):
            layer_prefix = f"{prefix}/layer{layer_idx}"
            for linear_name, output_dim, weight, left_shape in (
                ("query", int(self.spec.hidden_size), self.weights.query_weight(layer_idx), hidden_flat),
                ("key", int(self.spec.hidden_size), self.weights.key_weight(layer_idx), hidden_flat),
                ("value", int(self.spec.hidden_size), self.weights.value_weight(layer_idx), hidden_flat),
                ("attn_out", int(self.spec.hidden_size), self.weights.attn_out_weight(layer_idx), hidden_flat),
                ("ffn_in", int(self.spec.intermediate_size), self.weights.ffn_in_weight(layer_idx), hidden_flat),
                ("ffn_out", int(self.spec.hidden_size), self.weights.ffn_out_weight(layer_idx), ffn_flat),
            ):
                preproc_key = f"{layer_prefix}/{linear_name}/matmul"
                if not _use_model_owner_linear_for_prefix(preproc_key):
                    continue
                specs.append(
                    {
                        "preproc_key": preproc_key,
                        "left_shape": tuple(left_shape),
                        "output_shape": (int(left_shape[0]), int(output_dim)),
                        "weight_encoded": weight,
                    }
                )
        return specs

    def _secret_shared_static_right_specs(self, *, prefix: str) -> list[dict[str, object]]:
        self.prepare_static_online_state(prefix=prefix)
        specs: list[dict[str, object]] = []
        for layer_idx in range(int(self.spec.num_hidden_layers)):
            layer_prefix = f"{prefix}/layer{layer_idx}"
            for linear_name in ("query", "key", "value", "attn_out", "ffn_in", "ffn_out"):
                specs.append(
                    {
                        "preproc_key": f"{layer_prefix}/{linear_name}/matmul",
                        "weight_shared": self._model_shares[f"layer{layer_idx}.{linear_name}_weight"],
                    }
                )
        return specs

    def _prepare_offline_model_owner_private_linears(self, *, prefix: str, input_shape: tuple[int, int]) -> None:
        if self.session.world_size != 2:
            raise ValueError("model_owner_preproc currently requires world_size=2")
        if linear_compute_ring_bits(self.session.default_ring_bits) != self.session.default_ring_bits:
            raise ValueError("variable linear rings are not supported with model_owner_preproc")
        cache_key = ("bert_private_model_owner_linear_preproc", str(prefix), tuple(int(dim) for dim in input_shape))
        if cache_key in self.session.object_cache:
            return
        specs = self._model_owner_preproc_specs(prefix=prefix, input_shape=input_shape)
        if not specs:
            self.session.object_cache[cache_key] = True
            return
        ring_bits = int(self.session.default_ring_bits)
        total_payload_values = sum(
            int(math.prod(spec["left_shape"])) + int(math.prod(spec["output_shape"]))
            for spec in specs
        )
        sender_payload: torch.Tensor | None = None
        local_shares: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.session.rank == self.private_linear_owner_rank:
            sender_payload = torch.empty(total_payload_values, dtype=torch.int64, device=self.device)
            offset = 0
            for spec in specs:
                preproc_key = str(spec["preproc_key"])
                left_shape = tuple(int(dim) for dim in spec["left_shape"])
                output_shape = tuple(int(dim) for dim in spec["output_shape"])
                weight_tensor = spec["weight_encoded"]
                a_full = wrap_signed(
                    _random_unsigned(left_shape, ring_bits, generator=self._model_owner_preproc_generator, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                recv_a = wrap_signed(
                    _random_unsigned(left_shape, ring_bits, generator=self._model_owner_preproc_generator, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                own_a = wrap_signed(a_full - recv_a, ring_bits, device=self.device)
                base_full = wrap_signed(int_matmul(a_full, weight_tensor), ring_bits, device=self.device)
                recv_base = wrap_signed(
                    _random_unsigned(output_shape, ring_bits, generator=self._model_owner_preproc_generator, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                own_base = wrap_signed(base_full - recv_base, ring_bits, device=self.device)
                local_shares[preproc_key] = (own_a, own_base)
                recv_a_flat = recv_a.reshape(-1)
                recv_base_flat = recv_base.reshape(-1)
                sender_payload[offset : offset + recv_a_flat.numel()] = recv_a_flat
                offset += recv_a_flat.numel()
                sender_payload[offset : offset + recv_base_flat.numel()] = recv_base_flat
                offset += recv_base_flat.numel()
        received_payload = self.session.broadcast_int64_tensor(
            sender_payload,
            src=self.private_linear_owner_rank,
            shape=(total_payload_values,),
            label="offline_private_linears/model_owner_preproc",
        )
        offset = 0
        for spec in specs:
            preproc_key = str(spec["preproc_key"])
            left_shape = tuple(int(dim) for dim in spec["left_shape"])
            output_shape = tuple(int(dim) for dim in spec["output_shape"])
            a_count = int(math.prod(left_shape))
            base_count = int(math.prod(output_shape))
            if self.session.rank == self.private_linear_owner_rank:
                local_a, local_base = local_shares[preproc_key]
            else:
                local_a = received_payload[offset : offset + a_count].reshape(left_shape).contiguous()
                local_base = received_payload[offset + a_count : offset + a_count + base_count].reshape(output_shape).contiguous()
            offset += a_count + base_count
            self.session.preproc_cache.set(f"{preproc_key}/a", local_a, ring_bits=ring_bits)
            self.session.preproc_cache.set(f"{preproc_key}/base", local_base, ring_bits=ring_bits)
            self.session.prepare_model_owner_matmul_preproc(
                preproc_key=preproc_key,
                right_frac_bits=self.session.frac_bits,
            )
            if self.online_preproc_mode != "resident":
                self.session.release_preproc(prefixes=(preproc_key,), clear_cuda_cache=False)
        self.session.record_cost(
            "offline_preproc_model_owner_private_linears",
            preproc_communication_bits_per_party=total_payload_values * ring_bits,
        )
        self.session.object_cache[cache_key] = True

    def _prepare_offline_secret_shared_private_linears(self, *, prefix: str, input_shape: tuple[int, int]) -> None:
        del input_shape
        cache_key = ("bert_private_static_right_linear_preproc", str(prefix))
        if cache_key in self.session.object_cache:
            return
        specs = self._secret_shared_static_right_specs(prefix=prefix)
        linear_ring_bits = linear_compute_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        for spec in specs:
            preproc_key = str(spec["preproc_key"])
            is_norm_input_linear = any(f"/{name}/matmul" in preproc_key for name in ("query", "key", "value", "ffn_in"))
            ring_bits = norm_input_linear_ring_bits if is_norm_input_linear else linear_ring_bits
            weight_shared = spec["weight_shared"]
            if not isinstance(weight_shared, RealSharedTensor):
                raise TypeError(f"missing secret-shared fixed weight for {preproc_key}")
            self.session.prepare_static_right_matmul_preproc(
                weight_shared if ring_bits == weight_shared.ring_bits else weight_shared.downcast(ring_bits),
                preproc_key=preproc_key,
            )
            if self.online_preproc_mode != "resident":
                self.session.release_preproc(prefixes=(preproc_key,), clear_cuda_cache=False)
        self.session.object_cache[cache_key] = True

    def prepare_offline_private_linears(self, *, prefix: str, input_shape: tuple[int, int]) -> None:
        if self.private_linear_mode == "model_owner_preproc":
            self._prepare_offline_model_owner_private_linears(prefix=prefix, input_shape=input_shape)
            return
        self._prepare_offline_secret_shared_private_linears(prefix=prefix, input_shape=input_shape)

    def prepare_online(self, *, input_shape: tuple[int, int], prefix: str = "bert", eager_warm: bool = True) -> None:
        self.prepare_static_online_state(prefix=prefix)
        self.prepare_offline_private_linears(prefix=prefix, input_shape=input_shape)
        cache_key = (str(prefix), (int(input_shape[0]), int(input_shape[1])))
        if cache_key in self._prepared_online_shapes:
            return
        batch, seq_len = cache_key[1]
        hidden_shape = (batch, seq_len, int(self.spec.hidden_size))
        ffn_shape = (batch, seq_len, int(self.spec.intermediate_size))
        attn_scores_shape = (batch, int(self.spec.num_attention_heads), seq_len, seq_len)
        attn_value_shape = (batch, int(self.spec.num_attention_heads), seq_len, self.head_dim)
        qk_scale_raw_frac_bits = 2 * self.session.frac_bits if self.attn_scale_shift_bits is not None else 3 * self.session.frac_bits
        qk_scale_trunc_bits = (
            self.session.frac_bits + int(self.attn_scale_shift_bits)
            if self.attn_scale_shift_bits is not None
            else 2 * self.session.frac_bits
        )
        linear_ring_bits = linear_compute_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        linear_inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        if not eager_warm:
            self._prepared_online_shapes.add(cache_key)
            return
        if self.online_preproc_mode == "layer_stream":
            self._prepared_online_shapes.add(cache_key)
            return
        for layer_idx in range(int(self.spec.num_hidden_layers)):
            warm_selected_layernorm(
                self.session,
                shape=hidden_shape,
                layernorm_config=self.layernorm_config,
                prefix=f"{prefix}/layer{layer_idx}/ln1",
                ring_bits=self.session.default_ring_bits,
                frac_bits=self.session.frac_bits,
                fold_affine=self.norm_affine_fusion,
            )
            warm_selected_layernorm(
                self.session,
                shape=hidden_shape,
                layernorm_config=self.layernorm_config,
                prefix=f"{prefix}/layer{layer_idx}/ln2",
                ring_bits=self.session.default_ring_bits,
                frac_bits=self.session.frac_bits,
                fold_affine=self.norm_affine_fusion,
            )
            warm_selected_gelu_q5_k6(
                self.session,
                shape=ffn_shape,
                gelu_config=self.gelu_config,
                prefix=f"{prefix}/layer{layer_idx}/gelu",
                ring_bits=linear_inner_ring_bits,
                frac_bits=self.session.frac_bits,
            )
            if self.online_preproc_mode == "resident":
                warm_radix_softmax(
                    self.session,
                    shape=attn_scores_shape,
                    config=self.softmax_config,
                    prefix=f"{prefix}/layer{layer_idx}/softmax",
                )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/qk/scale_trunc",
                attn_scores_shape,
                input_ring_bits=linear_ring_bits,
                output_ring_bits=linear_inner_ring_bits,
                frac_bits=qk_scale_raw_frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=qk_scale_trunc_bits,
                digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
            )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/pv/trunc",
                attn_value_shape,
                input_ring_bits=linear_ring_bits,
                output_ring_bits=linear_inner_ring_bits,
                frac_bits=2 * self.session.frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=self.session.frac_bits,
                digit_bits=ATTN_VALUE_TRUNC_DIGIT_BITS,
            )
            for linear_name, output_shape in (
                ("query", hidden_shape),
                ("key", hidden_shape),
                ("value", hidden_shape),
                ("attn_out", hidden_shape),
                ("ffn_in", ffn_shape),
                ("ffn_out", hidden_shape),
            ):
                _warm_truncation_modes(
                    self.session,
                    f"{prefix}/layer{layer_idx}/{linear_name}_trunc",
                    output_shape,
                    input_ring_bits=norm_input_linear_ring_bits if linear_name in {"query", "key", "value", "ffn_in"} else linear_ring_bits,
                    output_ring_bits=linear_inner_ring_bits if linear_name in {"query", "key", "value", "ffn_in"} else self.session.default_ring_bits,
                    frac_bits=2 * self.session.frac_bits,
                    out_frac_bits=self.session.frac_bits,
                    trunc_bits=self.session.frac_bits,
                    digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
                )
        self._prepared_online_shapes.add(cache_key)

    def _release_online_prefixes(self, *prefixes: str) -> None:
        if self.online_preproc_mode == "resident":
            return
        self.session.release_preproc(prefixes=prefixes, clear_cuda_cache=False)

    def _forward_attention_layer(
        self,
        x: RealSharedTensor,
        *,
        batch: int,
        seq_len: int,
        layer_idx: int,
        prefix: str,
    ) -> RealSharedTensor:
        inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        with _session_timed(self.session, f"model/layer{layer_idx}/attn_total"):
            with _session_timed(self.session, f"model/layer{layer_idx}/query"):
                q = _matmul_private(
                    x,
                    self._model_shares.get(f"layer{layer_idx}.query_weight"),
                    weight_owner_encoded=self.weights.query_weight(layer_idx) if self.load_fixed_linear_weights else None,
                    prefix=f"{prefix}/layer{layer_idx}/query",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/query_trunc",
                    output_dim=int(self.spec.hidden_size),
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.query_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.query",
                )
            with _session_timed(self.session, f"model/layer{layer_idx}/key"):
                k = _matmul_private(
                    x,
                    self._model_shares.get(f"layer{layer_idx}.key_weight"),
                    weight_owner_encoded=self.weights.key_weight(layer_idx) if self.load_fixed_linear_weights else None,
                    prefix=f"{prefix}/layer{layer_idx}/key",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/key_trunc",
                    output_dim=int(self.spec.hidden_size),
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.key_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.key",
                )
            with _session_timed(self.session, f"model/layer{layer_idx}/value"):
                v = _matmul_private(
                    x,
                    self._model_shares.get(f"layer{layer_idx}.value_weight"),
                    weight_owner_encoded=self.weights.value_weight(layer_idx) if self.load_fixed_linear_weights else None,
                    prefix=f"{prefix}/layer{layer_idx}/value",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/value_trunc",
                    output_dim=int(self.spec.hidden_size),
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.value_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.value",
                )
            q = q.reshape(batch, seq_len, int(self.spec.num_attention_heads), self.head_dim).transpose(1, 2)
            k = k.reshape(batch, seq_len, int(self.spec.num_attention_heads), self.head_dim).transpose(1, 2)
            v = v.reshape(batch, seq_len, int(self.spec.num_attention_heads), self.head_dim).transpose(1, 2)
            with _session_timed(self.session, f"model/layer{layer_idx}/qk_scores"):
                scores = _bert_attn_scores(
                    self.session,
                    q,
                    k.transpose(-1, -2),
                    prefix=f"{prefix}/layer{layer_idx}/qk",
                    scale_encoded=self.attn_scale_encoded,
                    scale_shift_bits=self.attn_scale_shift_bits,
                    name=f"layer{layer_idx}.scores",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/scores_out", scores)
            with _session_timed(self.session, f"model/layer{layer_idx}/softmax"):
                probs = pi_radix_softmax(
                    self.session,
                    scores,
                    config=self.softmax_config,
                    prefix=f"{prefix}/layer{layer_idx}/softmax",
                    name=f"layer{layer_idx}.softmax",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/softmax_out", probs)
            with _session_timed(self.session, f"model/layer{layer_idx}/attn_context"):
                attn_out = _attn_context(
                    self.session,
                    probs,
                    v,
                    prefix=f"{prefix}/layer{layer_idx}/pv",
                    name=f"layer{layer_idx}.attn_out_raw",
                )
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, int(self.spec.hidden_size))
            residual = x
            with _session_timed(self.session, f"model/layer{layer_idx}/attn_out"):
                attn_proj = _matmul_private(
                    attn_out,
                    self._model_shares.get(f"layer{layer_idx}.attn_out_weight"),
                    weight_owner_encoded=self.weights.attn_out_weight(layer_idx) if self.load_fixed_linear_weights else None,
                    prefix=f"{prefix}/layer{layer_idx}/attn_out",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/attn_out_trunc",
                    output_dim=int(self.spec.hidden_size),
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.attn_out_bias"],
                    output_ring_bits=self.session.default_ring_bits,
                    name=f"layer{layer_idx}.attn_proj",
                )
            with _session_timed(self.session, f"model/layer{layer_idx}/ln1"):
                out = pi_layer_norm_selected(
                    self.session,
                    residual + attn_proj,
                    None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln1.weight"],
                    None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln1.bias"],
                    layernorm_config=self.layernorm_config,
                    prefix=f"{prefix}/layer{layer_idx}/ln1",
                    eps=self.spec.layer_norm_epsilon,
                    fold_affine=self.norm_affine_fusion,
                    name=f"layer{layer_idx}.ln1",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/ln1_out", out)
            return out

    def _forward_ffn_layer(
        self,
        x: RealSharedTensor,
        *,
        layer_idx: int,
        prefix: str,
    ) -> RealSharedTensor:
        residual = x
        inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        with _session_timed(self.session, f"model/layer{layer_idx}/ffn_total"):
            with _session_timed(self.session, f"model/layer{layer_idx}/ffn_in"):
                ffn_in = _matmul_private(
                    x,
                    self._model_shares.get(f"layer{layer_idx}.ffn_in_weight"),
                    weight_owner_encoded=self.weights.ffn_in_weight(layer_idx) if self.load_fixed_linear_weights else None,
                    prefix=f"{prefix}/layer{layer_idx}/ffn_in",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/ffn_in_trunc",
                    output_dim=int(self.spec.intermediate_size),
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.ffn_in_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.ffn_in",
                )
            with _session_timed(self.session, f"model/layer{layer_idx}/gelu"):
                ffn_act = pi_gelu_selected_q5_k6(
                    self.session,
                    ffn_in,
                    gelu_config=self.gelu_config,
                    prefix=f"{prefix}/layer{layer_idx}/gelu",
                    name=f"layer{layer_idx}.gelu",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/gelu_out", ffn_act)
            with _session_timed(self.session, f"model/layer{layer_idx}/ffn_out"):
                ffn_out = _matmul_private(
                    ffn_act,
                    self._model_shares.get(f"layer{layer_idx}.ffn_out_weight"),
                    weight_owner_encoded=self.weights.ffn_out_weight(layer_idx) if self.load_fixed_linear_weights else None,
                    prefix=f"{prefix}/layer{layer_idx}/ffn_out",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/ffn_out_trunc",
                    output_dim=int(self.spec.hidden_size),
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.ffn_out_bias"],
                    output_ring_bits=self.session.default_ring_bits,
                    name=f"layer{layer_idx}.ffn_out",
                )
            with _session_timed(self.session, f"model/layer{layer_idx}/ln2"):
                out = pi_layer_norm_selected(
                    self.session,
                    residual + ffn_out,
                    None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln2.weight"],
                    None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln2.bias"],
                    layernorm_config=self.layernorm_config,
                    prefix=f"{prefix}/layer{layer_idx}/ln2",
                    eps=self.spec.layer_norm_epsilon,
                    fold_affine=self.norm_affine_fusion,
                    name=f"layer{layer_idx}.ln2",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/ln2_out", out)
            return out

    def forward(self, hidden_states: RealSharedTensor, *, prefix: str = "bert") -> RealSharedTensor:
        batch, seq_len, _ = hidden_states.shape
        x = hidden_states
        for layer_idx in range(int(self.spec.num_hidden_layers)):
            with _session_timed(self.session, f"model/layer{layer_idx}/total"):
                x = self._forward_attention_layer(x, batch=batch, seq_len=seq_len, layer_idx=layer_idx, prefix=prefix)
                if self.online_preproc_mode == "layer_stream":
                    self._release_online_prefixes(
                        f"{prefix}/layer{layer_idx}/query_trunc",
                        f"{prefix}/layer{layer_idx}/key_trunc",
                        f"{prefix}/layer{layer_idx}/value_trunc",
                        f"{prefix}/layer{layer_idx}/qk",
                        f"{prefix}/layer{layer_idx}/pv",
                        f"{prefix}/layer{layer_idx}/softmax",
                        f"{prefix}/layer{layer_idx}/attn_out_trunc",
                        f"{prefix}/layer{layer_idx}/ln1",
                    )
                elif self.online_preproc_mode == "softmax_stream":
                    self._release_online_prefixes(f"{prefix}/layer{layer_idx}/softmax")
                x = self._forward_ffn_layer(x, layer_idx=layer_idx, prefix=prefix)
                if self.online_preproc_mode == "layer_stream":
                    self._release_online_prefixes(
                        f"{prefix}/layer{layer_idx}/ffn_in_trunc",
                        f"{prefix}/layer{layer_idx}/gelu",
                        f"{prefix}/layer{layer_idx}/ffn_out_trunc",
                        f"{prefix}/layer{layer_idx}/ln2",
                    )
        return x
