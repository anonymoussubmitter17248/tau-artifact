# BERT Accounting Alignment Report

This report checks the paper-facing BERT encoder-body accounting before expensive reruns.

## Result

- BERT accounting checks: PASS

## Cases

| Case | Storage GB | Offline comm. GB | Online comm. GB | Rounds | Check |
|---|---:|---:|---:|---:|---|
| tau_bert-base_encoder_secret_shared_local | 4.461 | 0.878 | 0.420 | 636 | PASS |
| tau_bert-base_encoder_secret_shared_exact | 10.706 | 1.484 | 0.569 | 1404 | PASS |
| tau_bert-large_encoder_secret_shared_local | 13.013 | 2.907 | 1.119 | 1272 | PASS |
| tau_bert-large_encoder_secret_shared_exact | 29.513 | 4.448 | 1.517 | 2808 | PASS |

## Static Fixed-Weight Matmul

The strict secret-shared fixed-weight path is checked as: offline open `F = W-B`; cache `base = C + AF`; online open `E = X-A`; output `base + EB + EF = XW`.
The accounting used here is one online opening of the left operand, one offline opening of the right operand, and stored online material `A`, `B`, `F`, and `base`.

## Runtime Reporting

- Source-level runtime and benchmark reporting checks: PASS
- The fresh timing rerun must still compare `effective_communication_bytes_per_party`, `transport_communication_bytes_per_party`, and `theoretical_communication_bytes_per_party` from the produced JSON.

