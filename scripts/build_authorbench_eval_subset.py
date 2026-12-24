from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse.authorbench import build_eval_subset_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the deterministic AuthorBench eval subset from a full benchmark JSON."
    )
    parser.add_argument(
        "--input-full",
        type=Path,
        default=Path("benchmarks/split_prompts/authorbench_full.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/split_prompts/authorbench_eval.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = build_eval_subset_file(args.input_full, args.output)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
