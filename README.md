# TAU Reproducibility Artifact

This repository contains the TAU code and data artifacts needed to reproduce the
paper evaluation. It excludes downloaded model weights, cached benchmark outputs,
and paper sources.

Run all commands from the repository root.

## Requirements

Use a fresh checkout and a fresh Python environment. The clean validation used
Python 3.9.25 on two NVIDIA L40S hosts; Python 3.9+ with the pinned
`requirements.txt` should work when the NVIDIA driver supports the PyTorch CUDA
wheel.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For full paper timing reproduction you also need two GPU hosts reachable by SSH,
passwordless SSH from the driver machine, and `sudo tc` access on those hosts so
the runner can apply the LAN/WAN network profiles.

## Local Artifact Check

This verifies the Python sources, lightweight unit tests, accounting workbook,
and BERT/GPT-2 accounting alignment:

```bash
python scripts/reproduce_paper.py check
```

For a fuller local unit-test pass, run:

```bash
python -m unittest discover -s research_exploration/paper_benchmarks/tests -v
PYTHONPATH=real_mpc_code/tests:. python -m unittest discover -s real_mpc_code/tests -v
```

Prepare GPT-2 weights on every host that will run GPT-2 timing or accuracy
cases:

```bash
HF_HUB_DISABLE_XET=1 python scripts/prepare_gpt2_model.py
```

This writes ignored files under `research_exploration/models/gpt2/`.

## Remote Setup

Clone this repository and install the same Python environment on both GPU hosts.
Use a location with enough free space for model files and preprocessing caches;
`/tmp` is often safer than a nearly-full home directory.

Example for each host:

```bash
ssh cuda1 'rm -rf /tmp/tau_artifact_clean && mkdir -p /tmp/tau_artifact_clean'
ssh cuda1 'git clone https://github.com/anonymoussubmitter17248/tau-artifact /tmp/tau_artifact_clean/tau-artifact'
ssh cuda1 'python3 -m venv /tmp/tau_artifact_clean/venv'
ssh cuda1 'cd /tmp/tau_artifact_clean/tau-artifact && /tmp/tau_artifact_clean/venv/bin/pip install -r requirements.txt'
ssh cuda1 'cd /tmp/tau_artifact_clean/tau-artifact && HF_HUB_DISABLE_XET=1 /tmp/tau_artifact_clean/venv/bin/python scripts/prepare_gpt2_model.py'
```

Set these variables in the driver shell before probing or running benchmarks:

```bash
export TAU_PRIMARY_SSH=cuda1
export TAU_SECONDARY_SSH=cuda2
export TAU_REMOTE_ROOT=/tmp/tau_artifact_clean/tau-artifact
export TAU_REMOTE_PYTHON=/tmp/tau_artifact_clean/venv/bin/python
export TAU_REMOTE_TMP=/tmp/tau_tmp
export TAU_HF_HOME=/tmp/tau_artifact_clean/hf_home
```

The full comparison run also expects the public baseline artifacts installed at
the paths used by the harness:

- SIGMA: `/home/ec2-user/EzPC/GPU-MPC/tests/fss` and
  `/home/ec2-user/EzPC/GPU-MPC/experiments/sigma`
- SHAFT: `/home/ec2-user/SHAFT/examples/unit-test`,
  `/home/ec2-user/SHAFT/examples/text-generation`,
  `/home/ec2-user/SHAFT/examples/text-classification`, with its Python
  environment at `/home/ec2-user/env/shaft`

## Reproduce the Paper Results

Probe first. This checks the two hosts, required paths, GPUs, and network
shaping support:

```bash
python scripts/reproduce_paper.py probe
```

Run the full reproduction:

```bash
python scripts/reproduce_paper.py all
```

Outputs go under `reproduction_results/<UTC timestamp>/`. The driver fails if a
required case fails or is unexpectedly skipped. The only expected skip is the
SHAFT standalone LayerNorm microbenchmark, because the public SHAFT artifact
does not expose that entry point.

To rerun only the benchmark portion after a successful check/probe:

```bash
python scripts/reproduce_paper.py run-benchmarks
```

The LAN profile is 0.5 ms delay and 3 Gbps throughput. The WAN profile is 4 ms
delay and 400 Mbps throughput. The runner applies these profiles with `tc` for
the relevant cases.

## Useful Partial Runs

List benchmark groups and cases:

```bash
python -m research_exploration.paper_benchmarks.run_paper_evaluation_suite list
```

Fast TAU two-host smoke test:

```bash
python -m research_exploration.paper_benchmarks.run_remote_gpu_suite run \
  --case-ids tau_gpt2_seq64_secret_shared_local \
  --profile latency_0p5ms_rate_3gbps
```

Headline LAN TAU/SIGMA/SHAFT timing and accuracy groups:

```bash
python -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run \
  --groups transformer_main_gpt2,transformer_main_bert,gpt2_accuracy_lambada,bert_accuracy_sst2 \
  --profile latency_0p5ms_rate_3gbps
```

WAN GPT-2-128 row:

```bash
python -m research_exploration.paper_benchmarks.run_paper_evaluation_suite run \
  --groups transformer_wan_gpt2_128 \
  --profile latency_4ms_rate_400mbps
```

## Included Data Artifacts

Selected nonlinearity/accounting data live under `research_exploration/`. The
code-exp radix-softmax candidate file,
`research_exploration/radix_codeexp_candidate_eval.json`, is required by the
code-exp softmax implementation and tests.
