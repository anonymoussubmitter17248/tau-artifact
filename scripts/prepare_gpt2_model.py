from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "research_exploration" / "models" / "gpt2"


def prepare_gpt2_model(output_dir: Path = DEFAULT_OUTPUT_DIR, model_id: str = "gpt2") -> Path:
    """Download GPT-2 into the local layout expected by the MPC benchmark."""

    output_dir = Path(output_dir)
    model_file = output_dir / "model.safetensors"
    config_file = output_dir / "config.json"
    if model_file.exists() and config_file.exists():
        return output_dir

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = GPT2TokenizerFast.from_pretrained(model_id)
    model = GPT2LMHeadModel.from_pretrained(model_id)
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir, safe_serialization=True)
    if not model_file.exists():
        raise RuntimeError(f"expected {model_file} after saving {model_id}")
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare local GPT-2 weights for the paper artifact.")
    parser.add_argument("--model-id", default="gpt2")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = prepare_gpt2_model(output_dir=args.output_dir, model_id=args.model_id)
    print(output_dir)


if __name__ == "__main__":
    main()
