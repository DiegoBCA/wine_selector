"""CLI entrypoint for the Wine Quality Selector pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running `python wine_selector.py` directly without installing the package
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from wine_selector.config import PipelineConfig  # noqa: E402
from wine_selector.pipeline import run_pipeline  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the Wine Quality pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Wine Quality Selector ML analysis, evaluation, and reporting pipeline."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory where metrics.json, model_comparison.csv, and figures/ are written.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=Path("data/raw/wine_quality.csv"),
        help="Local CSV cache path for the UCI Wine Quality dataset (ID 186).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG figures in reports/figures/.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible splits, clustering, and models.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline from CLI arguments and return process exit code."""
    args = parse_args(argv)
    config = PipelineConfig(
        random_state=args.random_state,
        cache_path=args.cache_path,
        reports_dir=args.reports_dir,
        figures_dir=args.reports_dir / "figures",
    )
    run_pipeline(config=config, generate_plots=not args.no_plots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
