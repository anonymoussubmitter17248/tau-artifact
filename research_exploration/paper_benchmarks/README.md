# Paper Benchmark Suite

This is the maintained benchmark harness for the paper. It groups the TAU,
Sigma, and SHAFT runs used in the evaluation tables and keeps the network
profiles centralized.

Main entry points:

- `run_paper_evaluation_suite.py`: paper-facing benchmark groups.
- `run_remote_gpu_suite.py`: lower-level remote execution.
- `remote_gpu_specs.py`: case definitions, systems, deployments, and network
  profiles.
- `evaluation_suite_specs.py`: paper-facing group definitions.

Useful commands:

```bash
python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite list

python3 -m research_exploration.paper_benchmarks.run_paper_evaluation_suite probe \
  --groups transformer_main_gpt2,transformer_main_bert,gpt2_accuracy_lambada,bert_accuracy_sst2 \
  --profile latency_0p5ms_rate_3gbps

python3 -m unittest \
  research_exploration.paper_benchmarks.tests.test_remote_gpu_runner \
  research_exploration.paper_benchmarks.tests.test_evaluation_suite
```

See `EVALUATION_RUNBOOK.md` for the benchmark tiers used during paper updates.
