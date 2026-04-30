# Paper Support Artifacts

This directory is restricted to files needed by the paper artifact:

- selected nonlinear parameters:
  - `selected_quantized_quadratic_gelu_targets.json`
  - `selected_quantized_quadratic_gelu_targets_layered_gpt2.json`
  - `selected_layernorm_rsqrt_targets.json`
- accounting:
  - `current_protocol_cost_workbook_model.py`
  - `build_current_protocol_cost_workbook.py`
  - `build_nonlinearity_cost_workbook.py`
  - `nonlinear_protocol_costs_current.xlsx`
  - `section4_google_sheets_cost_functions.gs`
  - the workbook contains GPT-2 and BERT sheets generated from the same
    protocol-cost model
- benchmark harness:
  - `paper_benchmarks/`
- small retained inputs:
  - `gpt2_prompt_token_ids.json`

Large model weights and generated preprocessing caches are intentionally not
tracked. Use `python3 scripts/prepare_gpt2_model.py` from the repository root to
prepare the local GPT-2 model directory expected by the benchmark code.
