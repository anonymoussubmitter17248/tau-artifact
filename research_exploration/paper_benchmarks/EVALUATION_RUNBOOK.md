# Evaluation Runbook

This runbook defines the paper-facing benchmark tiers for the current evaluation harness.

Policy:

- The paper-facing TAU suite is strict secret-shared only.
- Owner-assisted fixed-weight modes are excluded from the benchmark harness and from the default paper evaluation path.
- Unless the user explicitly asks for a smaller run, assume the required target is the full suite.

Always do the cheap checks first:

```bash
python3 scripts/reproduce_paper.py check
python3 scripts/reproduce_paper.py probe
```

## Very Low Effort

Use this while protocols are still moving and you need a fast correctness and timing canary.

What it covers:

- TAU GPT2 `64`, `128` secret-shared local
- TAU BERT-base `128` secret-shared local
- TAU GPT2 Lambada canary on a bounded subset
- TAU BERT SST-2 canary on a bounded subset

Commands:

```bash
python3 -m research_exploration.paper_benchmarks.run_remote_gpu_suite run \
  --case-ids \
tau_gpt2_seq64_secret_shared_local,\
tau_gpt2_seq128_secret_shared_local,\
tau_bert-base_encoder_secret_shared_local \
  --profile latency_0p5ms_rate_3gbps

ACTFUNCTION_TAU_LAMBADA_MAX_EXAMPLES=256 \
python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run \
  --groups gpt2_accuracy_lambada \
  --profile latency_0p5ms_rate_3gbps

ACTFUNCTION_TAU_BERT_SST2_MAX_EXAMPLES=256 \
python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run \
  --groups bert_accuracy_sst2 \
  --profile latency_0p5ms_rate_3gbps
```

## Mid Effort

Use this for the headline LAN tables once the protocol looks stable enough that a broader rerun is worthwhile.

What it covers:

- main GPT2 LAN comparison table
- main BERT LAN comparison table
- GPT2 Lambada accuracy
- TAU BERT SST-2 accuracy

Command:

```bash
python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run \
  --groups transformer_main_gpt2,transformer_main_bert,gpt2_accuracy_lambada,bert_accuracy_sst2 \
  --profile latency_0p5ms_rate_3gbps
```

## Full Suite

Use this only when protocol changes have stabilized and the paper tables should be refreshed end to end.

What it covers:

- LAN nonlinearity microbenchmarks
- LAN main GPT2 comparison table
- LAN main BERT comparison table
- LAN GPT2 strict secret-shared variant grid
- LAN GPT2 Lambada accuracy
- LAN TAU BERT SST-2 accuracy
- LAN multi-party scaling
- WAN GPT2-128 comparison table

Commands:

```bash
python3 scripts/reproduce_paper.py run-benchmarks
```

## Accuracy Notes

- TAU Lambada runs are much more efficient when `64` and `128` are run as separate cases rather than a single combined job.
- The suite defaults are now tuned for the current L40S hosts:
  - `64` tokens uses batch size `384`
  - `128` tokens uses batch size `320`
- Override with:
  - `ACTFUNCTION_TAU_LAMBADA_BATCH_SIZE`
  - or per-context `ACTFUNCTION_TAU_LAMBADA_BATCH_SIZE_64` / `ACTFUNCTION_TAU_LAMBADA_BATCH_SIZE_128`
- Use `ACTFUNCTION_TAU_LAMBADA_MAX_EXAMPLES` and `ACTFUNCTION_TAU_BERT_SST2_MAX_EXAMPLES` only for canary runs. Final paper numbers should leave them unset.

Not included by default:

- Slow-WAN

Slow-WAN remains a separate, explicit run.
