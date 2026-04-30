from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PaperGpt2TimingCase:
    case_id: str
    seq_len: int
    truncation_mode: str
    total_bits: int
    frac_bits: int
    online_preproc_mode: str
    dealer_device: str
    generated_output_device: str
    max_group_batch_size: int
    small_ltz_batch_target_entries: int
    small_ltz_dealer_target_bytes: int | None
    max_dense_lut_batch_size: int = 24
    max_sign_batch_size: int = 24
    benchmark_mode: str = "current_e2e_next_token"
    private_linear_mode: str = "secret_shared"
    model_weight_visibility: str = "private"
    output_positions: str = "1"
    reveal_mode: str = "untimed"
    warmup_runs: int = 0
    benchmark_runs: int = 1
    fresh_query_runs: int = 2
    setup_warmup_queries: int = 1


@dataclass(frozen=True)
class PaperBertTimingCase:
    case_id: str
    preset: str
    truncation_mode: str
    total_bits: int
    input_std: float
    dealer_device: str
    generated_output_device: str = "cuda"
    online_preproc_mode: str = "layer_stream"
    private_linear_mode: str = "secret_shared"
    private_linear_owner_rank: int = 0
    seq_len: int = 128
    batch_size: int = 1
    frac_bits: int = 12
    warmup_runs: int = 0
    benchmark_runs: int = 1
    fresh_query_runs: int = 1
    setup_warmup_queries: int = 1


@dataclass(frozen=True)
class PaperAccuracyCase:
    case_id: str
    kind: str
    model_id: str
    batch_size: int
    seq_len: int | None = None


PAPER_SECURE_RUNTIME_ENV: dict[str, str] = {
    "ACTFUNCTION_INSECURE_PLAINTEXT_LAYERNORM": "0",
    "ACTFUNCTION_E2E_DIRECT_DENSE_LUT": "0",
    "ACTFUNCTION_E2E_DIRECT_EXP_SIGN": "0",
    "ACTFUNCTION_E2E_DIRECT_SMALL_LTZ": "0",
    "ACTFUNCTION_E2E_DIRECT_LTRAND": "0",
    "ACTFUNCTION_E2E_DIRECT_SMALL_LTZ_MATCHES": "",
    "ACTFUNCTION_E2E_DIRECT_LTRAND_MATCHES": "",
    "ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME": "1",
    "ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE": "normalized_two_stage",
    "ACTFUNCTION_NORM_AFFINE_FUSION": "1",
    "ACTFUNCTION_EXP_LUT_SELECTOR_B2A": "1",
}

APPROVED_PRIVATE_LINEAR_MODE = "secret_shared"
APPROVED_GPT2_TIMING_SEQ_LENS = (64, 128)
APPROVED_GPT2_TIMING_TRUNCATION_MODES = ("local", "exact")
APPROVED_BERT_PRESETS = ("bert-base", "bert-large")
APPROVED_BERT_TRUNCATION_MODES = ("local",)
APPROVED_GPT2_ACCURACY_SEQ_LENS = (64, 128)

# The accounting workbook still validates a slightly broader internal grid than
# the measured paper timing rows. Keep those supported inputs centralized here.
ACCOUNTING_GPT2_SEQ_LENS = (64, 128)
ACCOUNTING_GPT2_TRUNCATION_MODES = ("exact", "probabilistic", "local")
ACCOUNTING_GPT2_LINEAR_MODES = ("secret_shared", "model_owner_preproc")
ACCOUNTING_BERT_TRUNCATION_MODES = ("local", "exact")
ACCOUNTING_DEFAULT_SEQ_LEN = 128
ACCOUNTING_DEFAULT_TRUNCATION_MODE = "local"
ACCOUNTING_DEFAULT_LINEAR_MODE = "secret_shared"
ACCOUNTING_SELECTED_BREAKDOWN_SEQ_LENS = (64, 128)


def secure_runtime_env_string(*, small_ltz_dealer_target_bytes: int | None = None) -> str:
    pairs = dict(PAPER_SECURE_RUNTIME_ENV)
    if small_ltz_dealer_target_bytes is not None:
        pairs["ACTFUNCTION_SMALL_LTZ_DEALER_TARGET_BYTES"] = str(int(small_ltz_dealer_target_bytes))
    return "".join(f"{key}={value} " for key, value in pairs.items())


PAPER_GPT2_TIMING_CASES: tuple[PaperGpt2TimingCase, ...] = (
    PaperGpt2TimingCase(
        case_id="tau_gpt2_seq64_secret_shared_local",
        seq_len=64,
        truncation_mode="local",
        total_bits=56,
        frac_bits=12,
        online_preproc_mode="layer_stream",
        dealer_device="cuda",
        generated_output_device="cuda",
        max_group_batch_size=8,
        max_dense_lut_batch_size=24,
        small_ltz_batch_target_entries=100_663_296,
        small_ltz_dealer_target_bytes=1 << 26,
    ),
    PaperGpt2TimingCase(
        case_id="tau_gpt2_seq128_secret_shared_local",
        seq_len=128,
        truncation_mode="local",
        total_bits=56,
        frac_bits=12,
        online_preproc_mode="layer_stream",
        dealer_device="cuda",
        generated_output_device="cuda",
        max_group_batch_size=8,
        max_dense_lut_batch_size=24,
        small_ltz_batch_target_entries=100_663_296,
        small_ltz_dealer_target_bytes=None,
    ),
    PaperGpt2TimingCase(
        case_id="tau_gpt2_seq64_secret_shared_exact",
        seq_len=64,
        truncation_mode="exact",
        total_bits=52,
        frac_bits=12,
        online_preproc_mode="layer_stream",
        dealer_device="cuda",
        generated_output_device="cuda",
        max_group_batch_size=8,
        max_dense_lut_batch_size=24,
        small_ltz_batch_target_entries=100_663_296,
        small_ltz_dealer_target_bytes=1 << 26,
    ),
    PaperGpt2TimingCase(
        case_id="tau_gpt2_seq128_secret_shared_exact",
        seq_len=128,
        truncation_mode="exact",
        total_bits=52,
        frac_bits=12,
        online_preproc_mode="layer_stream",
        dealer_device="cuda",
        generated_output_device="cuda",
        max_group_batch_size=8,
        max_dense_lut_batch_size=24,
        small_ltz_batch_target_entries=100_663_296,
        small_ltz_dealer_target_bytes=None,
    ),
)

PAPER_BERT_TIMING_CASES: tuple[PaperBertTimingCase, ...] = (
    PaperBertTimingCase(
        case_id="tau_bert-base_encoder_secret_shared_local",
        preset="bert-base",
        truncation_mode="local",
        total_bits=60,
        input_std=0.25,
        dealer_device="cuda",
    ),
    PaperBertTimingCase(
        case_id="tau_bert-large_encoder_secret_shared_local",
        preset="bert-large",
        truncation_mode="local",
        total_bits=60,
        input_std=0.25,
        dealer_device="cuda",
    ),
)

PAPER_ACCURACY_CASES: tuple[PaperAccuracyCase, ...] = (
    PaperAccuracyCase(case_id="tau_gpt2_lambada_64", kind="gpt2_lambada", model_id="gpt2", batch_size=384, seq_len=64),
    PaperAccuracyCase(case_id="tau_gpt2_lambada_128", kind="gpt2_lambada", model_id="gpt2", batch_size=320, seq_len=128),
    PaperAccuracyCase(case_id="tau_bert-base_sst2", kind="bert_sst2", model_id="bert-base", batch_size=8, seq_len=128),
    PaperAccuracyCase(case_id="tau_bert-large_sst2", kind="bert_sst2", model_id="bert-large", batch_size=4, seq_len=128),
)

PAPER_GPT2_TIMING_CASES_BY_ID = {case.case_id: case for case in PAPER_GPT2_TIMING_CASES}
PAPER_BERT_TIMING_CASES_BY_ID = {case.case_id: case for case in PAPER_BERT_TIMING_CASES}
PAPER_ACCURACY_CASES_BY_ID = {case.case_id: case for case in PAPER_ACCURACY_CASES}
PAPER_TAU_CASE_IDS = tuple(
    [case.case_id for case in PAPER_GPT2_TIMING_CASES]
    + [case.case_id for case in PAPER_BERT_TIMING_CASES]
    + [case.case_id for case in PAPER_ACCURACY_CASES]
)
