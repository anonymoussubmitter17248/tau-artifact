from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from real_mpc_code.paper_registry import (
    PAPER_ACCURACY_CASES,
    PAPER_BERT_TIMING_CASES,
    PAPER_GPT2_TIMING_CASES,
)

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LocalCommandSpec:
    id: str
    cwd: Path
    argv: tuple[str, ...]
    required_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class EvaluationGroupSpec:
    id: str
    display_name: str
    description: str
    status: str
    remote_case_ids: tuple[str, ...] = ()
    local_commands: tuple[LocalCommandSpec, ...] = ()
    notes: tuple[str, ...] = ()


TAU_GPT2_VARIANT_CASE_IDS = tuple(
    case.case_id
    for case in PAPER_GPT2_TIMING_CASES
    if int(case.seq_len) in {64, 128}
)
TAU_BERT_TIMING_CASE_IDS = tuple(case.case_id for case in PAPER_BERT_TIMING_CASES)
TAU_GPT2_ACCURACY_CASE_IDS = tuple(case.case_id for case in PAPER_ACCURACY_CASES if case.kind == "gpt2_lambada")
TAU_BERT_ACCURACY_CASE_IDS = tuple(case.case_id for case in PAPER_ACCURACY_CASES if case.kind == "bert_sst2")


EVALUATION_GROUPS: dict[str, EvaluationGroupSpec] = {
    "nonlinear_micro": EvaluationGroupSpec(
        id="nonlinear_micro",
        display_name="Nonlinearity Microbenchmarks",
        description="Activation microbenchmarks used for the paper's primitive-cost tables.",
        status="runnable",
        remote_case_ids=(
            "sigma_softmax_micro",
            "sigma_gelu_micro",
            "sigma_layernorm_micro",
            "shaft_cuda1_softmax_micro",
            "shaft_cuda1_gelu_micro",
            "shaft_cuda1_layernorm_micro",
        ),
        notes=(
            "TAU's primitive costs are produced analytically from the validated workbook rather than from this remote runner.",
            "SHAFT LayerNorm remains an explicit skip because the public artifact does not expose that entrypoint.",
        ),
    ),
    "transformer_main_gpt2": EvaluationGroupSpec(
        id="transformer_main_gpt2",
        display_name="Main GPT2 Transformer Table",
        description="The main GPT2 comparison rows for TAU, SIGMA, and SHAFT at 64 and 128 tokens.",
        status="runnable",
        remote_case_ids=(
            "tau_gpt2_seq64_secret_shared_local",
            "tau_gpt2_seq128_secret_shared_local",
            "sigma_gpt2_small_next_token_64",
            "sigma_gpt2_small_next_token_128",
            "shaft_gpt2_small_next_token_64",
            "shaft_gpt2_small_next_token_128",
        ),
    ),
    "tau_key_gpt2_nonregression": EvaluationGroupSpec(
        id="tau_key_gpt2_nonregression",
        display_name="TAU GPT2 Key Non-Regression",
        description="Fast TAU-only non-regression check for the two paper headline GPT2 LAN rows.",
        status="runnable",
        remote_case_ids=(
            "tau_gpt2_seq64_secret_shared_local",
            "tau_gpt2_seq128_secret_shared_local",
        ),
        notes=(
            "Use this group for fast TAU performance/correctness non-regression checks before wider paper reruns.",
        ),
    ),
    "transformer_wan_gpt2_128": EvaluationGroupSpec(
        id="transformer_wan_gpt2_128",
        display_name="WAN GPT2-128 Table",
        description="WAN-only GPT2 comparison rows at 128 tokens for TAU, SIGMA, and SHAFT.",
        status="runnable",
        remote_case_ids=(
            "tau_gpt2_seq128_secret_shared_local",
            "sigma_gpt2_small_next_token_128",
            "shaft_gpt2_small_next_token_128",
        ),
        notes=(
            "This group is intended to be run under the WAN profile only.",
        ),
    ),
    "transformer_main_bert": EvaluationGroupSpec(
        id="transformer_main_bert",
        display_name="Main BERT Transformer Table",
        description="BERT-base and BERT-large rows for the main transformer comparison table.",
        status="runnable",
        remote_case_ids=(
            *TAU_BERT_TIMING_CASE_IDS,
            "sigma_bert_base_encoder_128",
            "sigma_bert_large_encoder_128",
            "shaft_bert_base_encoder_128",
            "shaft_bert_large_encoder_128",
        ),
        notes=(
            "TAU and SIGMA use encoder-body runs on 128-position hidden-state input.",
            "The SHAFT BERT rows use the public QNLI computation and communication scripts on one host and are converted to total time with SHAFT's own formula.",
            "The TAU paper-facing suite excludes owner-assisted fixed-weight modes.",
        ),
    ),
    "gpt2_variant_grid": EvaluationGroupSpec(
        id="gpt2_variant_grid",
        display_name="GPT2 Variant Grid",
        description="Strict secret-shared TAU GPT2 variants across the currently validated 64- and 128-token LAN points.",
        status="runnable",
        remote_case_ids=TAU_GPT2_VARIANT_CASE_IDS,
        notes=(
            "GPT2 256- and 512-token timing rows are not part of the paper-facing suite until their correctness path is resolved.",
        ),
    ),
    "gpt2_accuracy_lambada": EvaluationGroupSpec(
        id="gpt2_accuracy_lambada",
        display_name="GPT2 Lambada Accuracy",
        description="TAU Lambada accuracy harness for GPT2 so the paper can use the same headline metric as SIGMA.",
        status="runnable",
        remote_case_ids=(
            *TAU_GPT2_ACCURACY_CASE_IDS,
        ),
        notes=(
            "These are single-host plaintext reproductions of the selected TAU GPT2 instantiation.",
        ),
    ),
    "bert_accuracy_sst2": EvaluationGroupSpec(
        id="bert_accuracy_sst2",
        display_name="BERT SST-2 Accuracy",
        description="TAU SST-2 accuracy reproductions for BERT-base and BERT-large.",
        status="runnable",
        remote_case_ids=(
            *TAU_BERT_ACCURACY_CASE_IDS,
        ),
        notes=(
            "TAU rows are single-host plaintext reproductions of the selected BERT nonlinear instantiation.",
            "Baseline SST-2 accuracy entries in the paper are taken from the cited baseline papers.",
        ),
    ),
    "multiparty_scaling": EvaluationGroupSpec(
        id="multiparty_scaling",
        display_name="Multi-Party Scaling",
        description="GPT2-64 scaling study for 2, 4, 8, and 16 parties in the secret-shared probabilistic setting.",
        status="runnable",
        remote_case_ids=(
            "tau_gpt2_seq64_multiparty_probabilistic",
        ),
        notes=(
            "This same-host case launches multiple processes on cuda1 and applies the LAN tc profile to loopback.",
            "The sequence length and party counts are tunable in the dedicated launcher.",
        ),
    ),
}


DEFAULT_GROUP_IDS = tuple(EVALUATION_GROUPS)
