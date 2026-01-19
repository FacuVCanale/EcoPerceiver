import argparse
from pathlib import Path

import pandas as pd

from ecoperceiver.metrics import collect_dataset_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Show dataset metrics for CarbonSense-like dataset.")
    parser.add_argument("--data_dir", default="data/fake_carbonsense", type=str)
    parser.add_argument("--sample_limit", type=int, default=None)
    args = parser.parse_args()

    metrics = collect_dataset_metrics(Path(args.data_dir), sample_limit=args.sample_limit)

    print("== Dataset Summary ==")
    print(f"Rows: {metrics['num_rows']}")
    print(f"Sites: {metrics['num_sites']}")
    print(f"Tables: {metrics['tables']}")
    print(f"Time range: {metrics['time_range'][0]} -> {metrics['time_range'][1]}")
    print("")

    print("== Rows per site (top 10) ==")
    print(metrics["rows_per_site"].head(10).to_string(index=False))
    print("")

    print("== Target missing ratios ==")
    print(metrics["target_missing_ratio"].to_string())
    print("")

    print("== Target stats ==")
    pd.set_option("display.max_columns", None)
    print(metrics["target_stats"].to_string())
    print("")

    print("== Modality coverage ==")
    print(f"MODIS rows: {metrics['modis_rows']} (coverage: {metrics['modis_coverage']:.2%})")
    print(
        f"Phenocam rows: {metrics['phenocam_rows']} (with files: {metrics['phenocam_with_files']}, "
        f"coverage: {metrics['phenocam_coverage']:.2%})"
    )


if __name__ == "__main__":
    main()
