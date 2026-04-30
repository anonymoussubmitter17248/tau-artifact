# Remote GPU Benchmark Suite

This suite drives the current TAU implementation together with the public Sigma and SHAFT artifacts on the two configured GPU hosts:

- `cuda1`
- `cuda2`

It keeps the execution policy explicit:

- `TAU`
  - runs as a real two-host two-party benchmark with party 0 on `cuda1` and party 1 on `cuda2`
  - applies `tc` on each host's default network interface
  - currently covers GPT-2 end-to-end next-token inference at `64` and `128` tokens for the strict secret-shared paper variants:
    - `secret_shared`, `local`
    - `secret_shared`, `exact`
- `Sigma`
  - runs as a real two-host two-party benchmark with party 0 on `cuda1` and party 1 on `cuda2`
  - applies `tc` on each host's default network interface
- `SHAFT`
  - runs as a one-host local two-party benchmark on each host separately
  - applies `tc` on `lo`
  - remains one-host because the public SHAFT artifact does not expose a split-party multi-host mode

Supported workloads:

- `softmax_micro`
- `gelu_micro`
- `layernorm_micro`
  - Sigma only
  - SHAFT is recorded as skipped because the public artifact has no standalone LayerNorm entrypoint
- `gpt2_small_next_token_64`
  - TAU, Sigma, and SHAFT
- `gpt2_small_next_token_128`
  - TAU, Sigma, and SHAFT

Default network profile:

- `latency_0p5ms_rate_3gbps`
  - delay: `0.5ms`
  - throughput: `3gbit`
Other configured profiles:

- `latency_4ms_rate_400mbps`
  - delay: `4ms`
  - throughput: `400mbit`
- `latency_40ms_rate_400mbps`
  - delay: `40ms`
  - throughput: `400mbit`

## CLI

List the remote systems, deployments, and benchmark cases:

```bash
python3 -m research_exploration.paper_benchmarks.run_remote_gpu_suite list
```

Probe `cuda1` and `cuda2` and show which cases are runnable:

```bash
python3 -m research_exploration.paper_benchmarks.run_remote_gpu_suite probe
```

Run the full TAU, Sigma, and SHAFT remote suite:

```bash
python3 -m research_exploration.paper_benchmarks.run_remote_gpu_suite run
```

Run only the TAU cases:

```bash
python3 -m research_exploration.paper_benchmarks.run_remote_gpu_suite run \
  --systems tau
```

The TAU paper-facing harness excludes owner-assisted fixed-weight modes.

Run only the Sigma cases:

```bash
python3 -m research_exploration.paper_benchmarks.run_remote_gpu_suite run \
  --systems sigma
```

Run only the SHAFT GPT-2 cases:

```bash
python3 -m research_exploration.paper_benchmarks.run_remote_gpu_suite run \
  --systems shaft \
  --workloads gpt2_small_next_token_128
```

## Results

The runner writes:

- normalized JSON to `research_exploration/paper_benchmarks/results/remote_gpu/remote_gpu_latest_results.json`
- per-case host stdout logs under a timestamped results directory
- fetched Sigma metric files such as `dealer.txt` and `evaluator.txt` when relevant

Every completed result includes:

- `wall_time_s`
- parsed per-host metrics when the public script prints them
- the applied `tc` profile metadata when shaping was enabled
- for TAU GPT-2 cases:
  - offline, online, and end-to-end times
  - correctness snapshots such as `argmax_match` and logit-difference summaries
  - communicator payload and rounds from the actual benchmark JSON

## Notes

- The suite assumes the remote repositories are already installed at the paths encoded in `remote_gpu_specs.py`.
- The TAU cases assume this repository is mirrored on both GPU hosts. By default the harness uses `/home/ec2-user/tau_artifact`; set `TAU_REMOTE_ROOT` to use a different path.
- Sigma is intended to run directly over `cuda1 <-> cuda2`. The microbenchmarks use port `42003`, while the GPT-2 path uses `sigma_offline_online` and opens sockets in the documented `42002-42100` range.
- The Sigma GPT-2 case reuses cached dealer material under `experiments/sigma/cache/` when present and only regenerates it on cache miss.
- GPT-2 256- and 512-token timing rows are not part of the paper-facing remote suite until their correctness path is resolved.
- On these L4 hosts, the working Sigma installation includes two compatibility adjustments outside pure parameter selection:
  - a missing `<mutex>` include in vendored SEAL
  - a configurable `SIGMA_MEMPOOL_GB` reservation to avoid a hardcoded `40 GB` CUDA mempool request on a `23 GB` GPU
- SHAFT’s GPT-2 public script uses the synthetic prompt `"test" * len_data`.
