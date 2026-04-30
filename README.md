# TAU Reproducibility Artifact

This repository contains the code needed to reproduce the TAU evaluation results.
It intentionally excludes paper sources, cached benchmark outputs, downloaded
models, notebooks, and exploratory search logs.

## Contents

- `real_mpc_code/`: TAU protocols, end-to-end GPT-2/BERT runners, accuracy
  runners, and local tests.
- `research_exploration/`: selected nonlinearity parameters, the Python
  accounting model, the generated workbook, Google Sheets helper functions, and
  the remote benchmark harness.
- `scripts/`: one-command reproduction driver, accounting checks, and GPT-2
  model preparation.

## Environment

The benchmarked configuration used Python 3.10+, PyTorch with CUDA, CrypTen,
and two GPU hosts reachable by SSH. The remote benchmark harness also expects
the public Sigma and SHAFT artifacts to be installed on those hosts when
reproducing baseline rows.

For local accounting checks and plaintext accuracy runners, install the Python
packages listed in `requirements.txt`. CrypTen is required for MPC tests and
timing runs; install it in the same environment used to launch the benchmark
commands.

The harness defaults to two SSH aliases, `cuda1` and `cuda2`, and to the remote
checkout path `/home/ec2-user/tau_artifact`. Override these without editing the
code:

```bash
export TAU_PRIMARY_SSH=<party-0-ssh-alias>
export TAU_SECONDARY_SSH=<party-1-ssh-alias>
export TAU_REMOTE_ROOT=/path/to/remote/tau_artifact
export TAU_REMOTE_PYTHON=/path/to/python
```

Clone this repository to `TAU_REMOTE_ROOT` on both remote hosts before running
remote benchmarks.

## Quick Check

Run this first. It compiles the artifact, runs the lightweight unit tests,
rebuilds the workbook, and checks the GPT-2/BERT accounting formulas.

```bash
python3 scripts/reproduce_paper.py check
```

The rebuilt workbook is written to
`research_exploration/nonlinear_protocol_costs_current.xlsx`. It is compatible
with Google Sheets; helper functions for the manual audit sheet are in
`research_exploration/section4_google_sheets_cost_functions.gs`.

## Prepare GPT-2 Weights

The artifact does not track model weights. Prepare the GPT-2 checkpoint once on
each host that runs GPT-2 timing or accuracy cases:

```bash
python3 scripts/prepare_gpt2_model.py
```

This writes to `research_exploration/models/gpt2/`, which is ignored by git.

## Reproduce the Evaluation

Probe the configured hosts and external baseline installations:

```bash
python3 scripts/reproduce_paper.py probe
```

Run the full paper benchmark set:

```bash
python3 scripts/reproduce_paper.py all
```

Outputs are written under `reproduction_results/<UTC timestamp>/`. The driver
fails if a required case fails or is skipped unexpectedly. The only documented
skip is the SHAFT standalone LayerNorm microbenchmark, because the public SHAFT
artifact does not expose that entry point.

For a benchmark-only rerun after a successful check/probe:

```bash
python3 scripts/reproduce_paper.py run-benchmarks
```

## Result Map

Use these commands when reproducing one part of the evaluation rather than the
full suite.

| Paper result | Artifact command |
|---|---|
| Nonlinear and protocol accounting tables | `python3 -m real_mpc_code.paper_bench primitive-accounting --output-workbook research_exploration/nonlinear_protocol_costs_current.xlsx`, then `python3 -m real_mpc_code.paper_bench primitive-check --check workbook-alignment` and `python3 -m real_mpc_code.paper_bench primitive-check --check bert-accounting-alignment` |
| GPT-2 and BERT LAN timing tables | `python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run --groups transformer_main_gpt2,transformer_main_bert --profile latency_0p5ms_rate_3gbps` |
| GPT-2/BERT accuracy columns | `python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run --groups gpt2_accuracy_lambada,bert_accuracy_sst2 --profile latency_0p5ms_rate_3gbps` |
| GPT-2 local/exact variant table | `python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run --groups gpt2_variant_grid --profile latency_0p5ms_rate_3gbps` |
| WAN GPT-2-128 row | `python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run --groups transformer_wan_gpt2_128 --profile latency_4ms_rate_400mbps` |
| Multi-party scaling figure | `python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run --groups multiparty_scaling --profile latency_0p5ms_rate_3gbps` |

The LAN profile uses 0.5 ms delay and 3 Gbps throughput. The WAN profile uses
4 ms delay and 400 Mbps throughput. The benchmark runner applies the requested
profile with `tc` on the interface specified by each case.

## Benchmark Groups

List all available groups:

```bash
python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite list
```

The full local/WAN benchmark policy is documented in
`research_exploration/paper_benchmarks/EVALUATION_RUNBOOK.md`. Remote host and
baseline setup details are in
`research_exploration/paper_benchmarks/REMOTE_GPU_SUITE.md`.

