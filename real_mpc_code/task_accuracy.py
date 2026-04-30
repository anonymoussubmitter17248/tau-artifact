from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Callable, Iterable
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


DEFAULT_OUTPUT_DIR = Path("research_exploration/paper_benchmarks/results/task_accuracy")
DEFAULT_MODEL_NAMES = {
    "bert-base": "andeskyl/bert-base-cased-sst2",
    "bert-large": "philschmid/bert-large-cased-whole-word-masking-sst2",
}
DEFAULT_GPT2_ACCURACY_PROMPTS: tuple[str, ...] = (
    "The quick brown fox",
    "In a shocking finding, scientists discovered that",
    "A short prompt for GPT2",
    "A 64-token prompt for GPT2",
)
LONG_GPT2_ACCURACY_PROMPTS: tuple[str, ...] = (
    "A 128-token prompt for GPT2",
)


def apply_public_prefix_masked_softmax(
    rows: torch.Tensor,
    *,
    row_softmax_fn: Callable[[torch.Tensor], torch.Tensor],
    mask_threshold: float,
    empty_row_policy: str = "uniform",
) -> torch.Tensor:
    if rows.dim() != 2:
        raise ValueError("rows must be a 2D tensor")
    width = int(rows.shape[-1])
    valid_counts = (rows > float(mask_threshold)).sum(dim=-1)
    out_rows = torch.zeros_like(rows, dtype=torch.float32)
    for count_tensor in torch.unique(valid_counts, sorted=True):
        count = int(count_tensor.item())
        selector = valid_counts == count
        if count <= 0:
            if empty_row_policy == "uniform":
                out_rows[selector] = 1.0 / float(width)
            elif empty_row_policy != "zeros":
                raise ValueError(f"unsupported empty_row_policy: {empty_row_policy}")
            continue
        if count >= width:
            out_rows[selector] = row_softmax_fn(rows[selector]).to(torch.float32)
            continue
        probs = row_softmax_fn(rows[selector, :count]).to(torch.float32)
        out_rows[selector, :count] = probs
    return out_rows


def compute_next_token_metrics(
    revealed_encoded,
    reference_encoded,
    *,
    frac_bits: int,
) -> dict[str, object]:
    if revealed_encoded.shape != reference_encoded.shape:
        raise ValueError(
            f"revealed/reference shape mismatch: {tuple(revealed_encoded.shape)} vs {tuple(reference_encoded.shape)}"
        )
    if revealed_encoded.ndim < 2:
        raise ValueError(f"expected at least 2 dimensions, got shape {tuple(revealed_encoded.shape)}")

    scale = float(1 << int(frac_bits))
    revealed_last = revealed_encoded[0, -1]
    reference_last = reference_encoded[0, -1]
    revealed_last_fp = revealed_last.to(torch.float64) / scale
    reference_last_fp = reference_last.to(torch.float64) / scale
    diff = (revealed_last_fp - reference_last_fp).abs()
    mean_logit_shift = revealed_last_fp.mean() - reference_last_fp.mean()
    centered_diff = (
        (revealed_last_fp - revealed_last_fp.mean()) - (reference_last_fp - reference_last_fp.mean())
    ).abs()
    revealed_log_probs = torch.log_softmax(revealed_last_fp, dim=-1)
    reference_log_probs = torch.log_softmax(reference_last_fp, dim=-1)
    revealed_probs = revealed_log_probs.exp()
    reference_probs = reference_log_probs.exp()
    logprob_diff = (revealed_log_probs - reference_log_probs).abs()
    kl_reference_to_revealed = torch.sum(reference_probs * (reference_log_probs - revealed_log_probs))
    kl_revealed_to_reference = torch.sum(revealed_probs * (revealed_log_probs - reference_log_probs))
    total_variation_distance = 0.5 * torch.sum((revealed_probs - reference_probs).abs())

    top5_real = [int(item) for item in revealed_last.topk(5).indices.tolist()]
    top5_reference = [int(item) for item in reference_last.topk(5).indices.tolist()]
    argmax_real = int(revealed_last.argmax().item())
    argmax_reference = int(reference_last.argmax().item())

    return {
        "argmax_real": argmax_real,
        "argmax_reference": argmax_reference,
        "argmax_match": bool(argmax_real == argmax_reference),
        "top5_real": top5_real,
        "top5_reference": top5_reference,
        "top5_match": bool(set(top5_real) == set(top5_reference)),
        "mean_abs_logit_diff": float(diff.mean().item()),
        "max_abs_logit_diff": float(diff.max().item()),
        "mean_logit_shift": float(mean_logit_shift.item()),
        "centered_mean_abs_logit_diff": float(centered_diff.mean().item()),
        "centered_max_abs_logit_diff": float(centered_diff.max().item()),
        "mean_abs_logprob_diff": float(logprob_diff.mean().item()),
        "max_abs_logprob_diff": float(logprob_diff.max().item()),
        "kl_reference_to_real": float(kl_reference_to_revealed.item()),
        "kl_real_to_reference": float(kl_revealed_to_reference.item()),
        "total_variation_distance": float(total_variation_distance.item()),
    }


def summarize_prompt_suite_metrics(rows: Iterable[dict[str, object]]) -> dict[str, object]:
    items = list(rows)
    prompt_count = len(items)
    if prompt_count == 0:
        return {
            "prompt_count": 0,
            "argmax_match_count": 0,
            "argmax_match_rate": 0.0,
            "top5_match_count": 0,
            "top5_match_rate": 0.0,
            "mean_mean_abs_logit_diff": 0.0,
            "mean_abs_mean_logit_shift": 0.0,
            "mean_centered_mean_abs_logit_diff": 0.0,
            "worst_max_abs_logit_diff": 0.0,
            "worst_centered_max_abs_logit_diff": 0.0,
            "mean_mean_abs_logprob_diff": 0.0,
            "worst_max_abs_logprob_diff": 0.0,
            "mean_kl_reference_to_real": 0.0,
            "mean_kl_real_to_reference": 0.0,
            "mean_total_variation_distance": 0.0,
        }

    argmax_match_count = sum(1 for item in items if bool(item["argmax_match"]))
    top5_match_count = sum(1 for item in items if bool(item["top5_match"]))
    mean_mean_abs_logit_diff = sum(float(item["mean_abs_logit_diff"]) for item in items) / float(prompt_count)
    mean_abs_mean_logit_shift = (
        sum(abs(float(item.get("mean_logit_shift", 0.0))) for item in items) / float(prompt_count)
    )
    mean_centered_mean_abs_logit_diff = (
        sum(float(item.get("centered_mean_abs_logit_diff", item["mean_abs_logit_diff"])) for item in items)
        / float(prompt_count)
    )
    worst_max_abs_logit_diff = max(float(item["max_abs_logit_diff"]) for item in items)
    worst_centered_max_abs_logit_diff = max(
        float(item.get("centered_max_abs_logit_diff", item["max_abs_logit_diff"])) for item in items
    )
    mean_mean_abs_logprob_diff = (
        sum(float(item.get("mean_abs_logprob_diff", 0.0)) for item in items) / float(prompt_count)
    )
    worst_max_abs_logprob_diff = max(float(item.get("max_abs_logprob_diff", 0.0)) for item in items)
    mean_kl_reference_to_real = (
        sum(float(item.get("kl_reference_to_real", 0.0)) for item in items) / float(prompt_count)
    )
    mean_kl_real_to_reference = (
        sum(float(item.get("kl_real_to_reference", 0.0)) for item in items) / float(prompt_count)
    )
    mean_total_variation_distance = (
        sum(float(item.get("total_variation_distance", 0.0)) for item in items) / float(prompt_count)
    )
    return {
        "prompt_count": int(prompt_count),
        "argmax_match_count": int(argmax_match_count),
        "argmax_match_rate": float(argmax_match_count / float(prompt_count)),
        "top5_match_count": int(top5_match_count),
        "top5_match_rate": float(top5_match_count / float(prompt_count)),
        "mean_mean_abs_logit_diff": float(mean_mean_abs_logit_diff),
        "mean_abs_mean_logit_shift": float(mean_abs_mean_logit_shift),
        "mean_centered_mean_abs_logit_diff": float(mean_centered_mean_abs_logit_diff),
        "worst_max_abs_logit_diff": float(worst_max_abs_logit_diff),
        "worst_centered_max_abs_logit_diff": float(worst_centered_max_abs_logit_diff),
        "mean_mean_abs_logprob_diff": float(mean_mean_abs_logprob_diff),
        "worst_max_abs_logprob_diff": float(worst_max_abs_logprob_diff),
        "mean_kl_reference_to_real": float(mean_kl_reference_to_real),
        "mean_kl_real_to_reference": float(mean_kl_real_to_reference),
        "mean_total_variation_distance": float(mean_total_variation_distance),
    }


def _device_from_arg(raw: str) -> torch.device:
    value = str(raw).strip().lower()
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(value)


def _default_gpt2_model_dir() -> Path:
    from real_mpc_code.gpt2_inference import DEFAULT_MODEL_DIR

    return Path(DEFAULT_MODEL_DIR)


def _default_bert_gelu_path() -> Path:
    from real_mpc_code.bert_inference import DEFAULT_BERT_GELU_PATH

    return Path(DEFAULT_BERT_GELU_PATH)


def _default_bert_layernorm_path() -> Path:
    from real_mpc_code.bert_inference import DEFAULT_BERT_LAYERNORM_PATH

    return Path(DEFAULT_BERT_LAYERNORM_PATH)


class TauBertApproximation:
    def __init__(
        self,
        *,
        hidden_size: int,
        layernorm_eps: float,
        device: torch.device,
        frac_bits: int,
        total_bits: int,
        gelu_path: Path,
        layernorm_path: Path,
    ) -> None:
        from real_mpc_code.bert_inference import build_selected_bert_layernorm_config
        from real_mpc_code.gpt2_inference import _load_selected_gelu_bundle
        from real_mpc_code.radix_softmax import RealRadixSoftmaxConfig

        self.device = device
        self.frac_bits = int(frac_bits)
        self.total_bits = int(total_bits)
        self.scale = float(1 << int(self.frac_bits))
        self.public_mask_threshold = -1.0e4
        self.gelu_config = _load_selected_gelu_bundle(gelu_path)[0]
        self.layernorm_config = build_selected_bert_layernorm_config(
            layernorm_path,
            hidden_size=int(hidden_size),
            eps=float(layernorm_eps),
        )
        self.softmax_device = torch.device("cpu") if device.type == "mps" else device
        self.softmax_protocol = RealRadixSoftmaxConfig.default(device=self.softmax_device).plain_protocol
        self._orig_softmax = torch.nn.functional.softmax

    def gelu(self, x: torch.Tensor) -> torch.Tensor:
        from real_mpc_code.gpt2_inference import _encode_public_tensor
        from real_mpc_code.reference import eval_quantized_centered_quadratic_gelu

        x_fp = _encode_public_tensor(x.to(torch.float32), frac_bits=self.frac_bits)
        out_fp = eval_quantized_centered_quadratic_gelu(
            x_fp,
            gelu_config=self.gelu_config,
            total_bits=self.total_bits,
        )
        return out_fp.to(torch.float32) / self.scale

    def layernorm_forward(self, module: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
        from real_mpc_code.gpt2_inference import _encode_public_tensor
        from real_mpc_code.reference import eval_selected_layernorm

        x_fp = _encode_public_tensor(x.to(torch.float32), frac_bits=self.frac_bits)
        weight_fp = _encode_public_tensor(module.weight.detach().to(torch.float32), frac_bits=self.frac_bits)
        bias_fp = _encode_public_tensor(module.bias.detach().to(torch.float32), frac_bits=self.frac_bits)
        out_fp = eval_selected_layernorm(
            x_fp,
            weight_fp,
            bias_fp,
            layernorm_config=self.layernorm_config,
            total_bits=self.total_bits,
        )
        return out_fp.to(torch.float32) / self.scale

    def softmax(self, input: torch.Tensor, dim: int | None = None, _stacklevel: int = 3, dtype=None) -> torch.Tensor:
        if dim is None:
            dim = -1
        if dim < 0:
            dim += input.dim()
        if dim != input.dim() - 1 or input.dim() < 2:
            return self._orig_softmax(input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)
        x = input if dtype is None else input.to(dtype)
        rows = x.reshape(-1, x.shape[-1]).to(device=self.softmax_device, dtype=torch.float64)
        valid_counts = (rows > float(self.public_mask_threshold)).sum(dim=-1)
        row_width = int(rows.shape[-1])
        if bool(torch.all(valid_counts == row_width)):
            out = self.softmax_protocol.row_softmax_fixed(rows)
            return out.reshape_as(x).to(device=x.device, dtype=x.dtype)
        out_rows = apply_public_prefix_masked_softmax(
            rows,
            row_softmax_fn=self.softmax_protocol.row_softmax_fixed,
            mask_threshold=self.public_mask_threshold,
        )
        return out_rows.reshape_as(x).to(device=x.device, dtype=x.dtype)

    def apply(self, model: nn.Module) -> None:
        for module in model.modules():
            if isinstance(module, nn.LayerNorm):
                module.forward = MethodType(lambda mod, x, self=self: self.layernorm_forward(mod, x), module)
            if hasattr(module, "intermediate_act_fn"):
                module.intermediate_act_fn = _ApproxGELUModule(self)


class _ApproxGELUModule(nn.Module):
    def __init__(self, approx: TauBertApproximation) -> None:
        super().__init__()
        self._approx = approx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._approx.gelu(x)


@dataclass(frozen=True)
class LambadaExample:
    context_text: str
    target_text: str
    context_ids: tuple[int, ...]
    target_ids: tuple[int, ...]


def _split_lambada_example(text: str, tokenizer: GPT2TokenizerFast) -> LambadaExample | None:
    stripped = str(text).rstrip()
    split_at = stripped.rfind(" ")
    if split_at <= 0 or split_at >= len(stripped) - 1:
        return None
    context_text = stripped[:split_at]
    target_text = stripped[split_at + 1 :]
    context_ids = tokenizer(context_text, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(" " + target_text, add_special_tokens=False)["input_ids"]
    if not context_ids or not target_ids:
        return None
    return LambadaExample(
        context_text=context_text,
        target_text=target_text,
        context_ids=tuple(int(token) for token in context_ids),
        target_ids=tuple(int(token) for token in target_ids),
    )


def _decode_accuracy_batched(
    *,
    model: RealPublicGPT2LM,
    examples: list[LambadaExample],
    context_len: int,
    device: torch.device,
    batch_size: int,
) -> int:
    if not examples:
        return 0
    active = [
        {
            "current": list(example.context_ids[-int(context_len) :]),
            "remaining": list(example.target_ids),
        }
        for example in examples
    ]
    exact_match = 0
    batches = 0
    while active:
        next_active: list[dict[str, list[int]]] = []
        by_length: dict[int, list[dict[str, list[int]]]] = defaultdict(list)
        for row in active:
            by_length[len(row["current"])].append(row)
        for _, rows in sorted(by_length.items()):
            for start in range(0, len(rows), int(batch_size)):
                chunk = rows[start : start + int(batch_size)]
                batches += 1
                if batches % 50 == 0:
                    print(
                        f"[accuracy] Lambada context_len={int(context_len)} processed_batches={batches} active={len(active)}",
                        flush=True,
                    )
                input_ids = torch.tensor(
                    [row["current"] for row in chunk],
                    dtype=torch.long,
                    device=device,
                )
                logits = model.forward_reference_encoded(input_ids, output_positions=1)
                predictions = logits[:, -1].argmax(dim=-1).tolist()
                for row, predicted in zip(chunk, predictions):
                    expected = int(row["remaining"].pop(0))
                    if int(predicted) != expected:
                        continue
                    row["current"].append(int(predicted))
                    if len(row["current"]) > int(context_len):
                        row["current"] = row["current"][-int(context_len) :]
                    if row["remaining"]:
                        next_active.append(row)
                    else:
                        exact_match += 1
        active = next_active
    return exact_match


def evaluate_lambada(
    *,
    dataset_name: str,
    split: str,
    dataset_config: str | None,
    context_lengths: tuple[int, ...],
    max_examples: int | None,
    model_dir: Path,
    device: torch.device,
    frac_bits: int,
    total_bits: int,
    batch_size: int,
) -> dict[str, object]:
    from datasets import load_dataset
    from transformers import GPT2TokenizerFast

    from real_mpc_code.gpt2_inference import RealPublicGPT2LM

    tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)
    model = RealPublicGPT2LM(
        session=None,
        model_dir=model_dir,
        device=device,
        frac_bits=int(frac_bits),
        total_bits=int(total_bits),
        output_positions=1,
    )
    dataset = load_dataset(dataset_name, dataset_config, split=split)
    prepared_examples: list[LambadaExample] = []
    for record in dataset:
        example = _split_lambada_example(record["text"], tokenizer)
        if example is None:
            continue
        if example.context_ids:
            prepared_examples.append(example)
        if max_examples is not None and len(prepared_examples) >= int(max_examples):
            break
    print(f"[accuracy] prepared {len(prepared_examples)} Lambada examples", flush=True)

    rows: dict[int, dict[str, int]] = {}
    for context_len in context_lengths:
        eligible_examples = list(prepared_examples)
        print(f"[accuracy] evaluating Lambada context_len={int(context_len)}", flush=True)
        exact_match = _decode_accuracy_batched(
            model=model,
            examples=eligible_examples,
            context_len=int(context_len),
            device=device,
            batch_size=int(batch_size),
        )
        print(
            f"[accuracy] Lambada context_len={int(context_len)} exact_match={int(exact_match)}/{len(eligible_examples)}",
            flush=True,
        )
        rows[int(context_len)] = {
            "eligible": int(len(eligible_examples)),
            "exact_match": int(exact_match),
        }

    payload_rows: dict[str, object] = {}
    for context_len, stats in rows.items():
        eligible = int(stats["eligible"])
        exact_match = int(stats["exact_match"])
        payload_rows[str(context_len)] = {
            "context_len": int(context_len),
            "eligible_examples": eligible,
            "exact_match_count": exact_match,
            "accuracy": float(exact_match / eligible) if eligible else 0.0,
        }
    return {
        "task": "lambada",
        "dataset_name": str(dataset_name),
        "dataset_config": str(dataset_config),
        "split": str(split),
        "model_family": "gpt2",
        "model_dir": str(model_dir),
        "frac_bits": int(frac_bits),
        "total_bits": int(total_bits),
        "device": str(device),
        "max_examples": None if max_examples is None else int(max_examples),
        "batch_size": int(batch_size),
        "results": payload_rows,
    }


def build_lambada_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the current selected GPT-2 instantiation on Lambada.")
    parser.add_argument("--dataset-name", type=str, default="EleutherAI/lambada_openai")
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--context-lengths", type=str, default="64,128")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--model-dir", type=Path, default=_default_gpt2_model_dir())
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--frac-bits", type=int, default=12)
    parser.add_argument("--total-bits", type=int, default=56)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def run_lambada_from_args(args: argparse.Namespace) -> tuple[dict[str, object], Path]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = _device_from_arg(args.device)
    context_lengths = tuple(int(item.strip()) for item in str(args.context_lengths).split(",") if item.strip())
    payload = evaluate_lambada(
        dataset_name=str(args.dataset_name),
        split=str(args.split),
        dataset_config=None if args.dataset_config in (None, "", "None", "null") else str(args.dataset_config),
        context_lengths=context_lengths,
        max_examples=args.max_examples,
        model_dir=Path(args.model_dir),
        device=device,
        frac_bits=int(args.frac_bits),
        total_bits=int(args.total_bits),
        batch_size=int(args.batch_size),
    )
    output_json = args.output_json
    if output_json is None:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "full" if args.max_examples is None else f"n{int(args.max_examples)}"
        output_json = DEFAULT_OUTPUT_DIR / f"gpt2_lambada_{args.split}_{suffix}.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload, output_json


def evaluate_sst2(
    *,
    preset: str,
    model_name_or_path: str,
    split: str,
    max_examples: int | None,
    batch_size: int,
    max_length: int,
    device: torch.device,
    frac_bits: int,
    total_bits: int,
    gelu_path: Path,
    layernorm_path: Path,
) -> dict[str, object]:
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    approx = TauBertApproximation(
        hidden_size=int(model.config.hidden_size),
        layernorm_eps=float(model.config.layer_norm_eps),
        device=device,
        frac_bits=int(frac_bits),
        total_bits=int(total_bits),
        gelu_path=gelu_path,
        layernorm_path=layernorm_path,
    )
    approx.apply(model)

    dataset = load_dataset("glue", "sst2", split=split)
    if max_examples is not None:
        dataset = dataset.select(range(min(int(max_examples), len(dataset))))

    def _tokenize(batch: dict[str, list[str]]) -> dict[str, object]:
        result = tokenizer(
            batch["sentence"],
            truncation=True,
            max_length=int(max_length),
        )
        if "label" in batch:
            result["labels"] = batch["label"]
        return result

    tokenized = dataset.map(_tokenize, batched=True, remove_columns=dataset.column_names)
    data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=None)
    loader = DataLoader(tokenized, batch_size=int(batch_size), shuffle=False, collate_fn=data_collator)

    correct = 0
    total = 0
    with torch.inference_mode():
        with patch("transformers.models.bert.modeling_bert.nn.functional.softmax", new=approx.softmax):
            with patch("torch.nn.functional.softmax", new=approx.softmax):
                for batch in loader:
                    labels = batch.pop("labels").to(device)
                    batch = {
                        key: value.to(device)
                        for key, value in batch.items()
                        if key in {"input_ids", "attention_mask", "token_type_ids"}
                    }
                    logits = model(**batch).logits
                    predictions = logits.argmax(dim=-1)
                    correct += int((predictions == labels).sum().item())
                    total += int(labels.numel())
                    if total and total % (int(batch_size) * 50) == 0:
                        print(f"[accuracy] SST-2 evaluated {total} examples", flush=True)
    print(f"[accuracy] SST-2 correct={correct}/{total}", flush=True)

    return {
        "task": "sst2",
        "split": str(split),
        "preset": str(preset),
        "model_name_or_path": str(model_name_or_path),
        "model_family": "bert",
        "device": str(device),
        "frac_bits": int(frac_bits),
        "total_bits": int(total_bits),
        "max_examples": None if max_examples is None else int(max_examples),
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "sample_count": int(total),
        "correct_count": int(correct),
        "accuracy": float(correct / total) if total else 0.0,
    }


def build_sst2_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the selected TAU BERT nonlinear instantiation on SST-2.")
    parser.add_argument("--preset", choices=("bert-base", "bert-large"), required=True)
    parser.add_argument("--model-name-or-path", type=str, default=None)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--frac-bits", type=int, default=12)
    parser.add_argument("--total-bits", type=int, default=60)
    parser.add_argument("--gelu-path", type=Path, default=_default_bert_gelu_path())
    parser.add_argument("--layernorm-path", type=Path, default=_default_bert_layernorm_path())
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def run_sst2_from_args(args: argparse.Namespace) -> tuple[dict[str, object], Path]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = _device_from_arg(args.device)
    model_name_or_path = args.model_name_or_path or DEFAULT_MODEL_NAMES[str(args.preset)]
    payload = evaluate_sst2(
        preset=str(args.preset),
        model_name_or_path=str(model_name_or_path),
        split=str(args.split),
        max_examples=args.max_examples,
        batch_size=int(args.batch_size),
        max_length=int(args.max_length),
        device=device,
        frac_bits=int(args.frac_bits),
        total_bits=int(args.total_bits),
        gelu_path=Path(args.gelu_path),
        layernorm_path=Path(args.layernorm_path),
    )
    output_json = args.output_json
    if output_json is None:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "full" if args.max_examples is None else f"n{int(args.max_examples)}"
        output_json = DEFAULT_OUTPUT_DIR / f"{args.preset}_sst2_{args.split}_{suffix}.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload, output_json
