#!/usr/bin/env python3
"""
calculate_passk.py — Compute pass@k metrics from *_metrics.json files.

Usage:
    python calculate_passk.py \
        --output_dir outputs/eval_qwen2.5_3b_sft_SOAR \
        --k 1 3 5 \
        --metric_override hotpotqa=em 2wiki=em \
        --output_file passk_results.json \
        --eval_model_name Qwen3-30B-A3B-Instruct-2507 
"""

import argparse
import collections
import glob
import json
import math
import os
import re
import sys
from datetime import datetime

import numpy as np


# ---------------------------------------------------------------------------
# Default correctness metric mapping
# ---------------------------------------------------------------------------
DEFAULT_METRIC_MAP = {
    # Exact-match datasets
    # "hotpotqa": "f1",
    # "2wiki": "f1",
    # "bamboogle": "f1",
    # "musique": "f1",
    # "gaia": "f1",

    # LLM-judge datasets
    # "aime24": "llm_equal",
    # "aime25": "llm_equal",
    # "math500": "llm_equal",
    # "gsm8k": "llm_equal",
    # "math": "llm_equal",

    "webwalker": "llm_equal",
    "gaia": "llm_equal",
    "frames": "llm_equal",
    "sealqa": "llm_equal",
}

# Fallback when a dataset is not in the map and no override is given
_DEFAULT_FALLBACK_METRIC = "llm_equal"


# ---------------------------------------------------------------------------
# Pass@k estimator
# ---------------------------------------------------------------------------
def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased pass@k estimator.

    Parameters
    ----------
    n : int
        Total number of runs for the problem.
    c : int
        Number of correct runs.
    k : int
        Number of samples to draw.

    Returns
    -------
    float
        Estimated pass@k probability.
    """
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------
def discover_datasets(output_dir: str, eval_model_name: str):
    """
    Walk *output_dir* and return a dict mapping dataset names to lists of
    metrics-JSON file paths.

    Expected layout::

        output_dir/<dataset_name>/<dataset_name>_output_N_metrics.json

    Files matching ``*_metrics_overall.json`` are excluded.
    """
    datasets: dict[str, list[str]] = {}

    if not os.path.isdir(output_dir):
        print(f"[ERROR] output_dir does not exist: {output_dir}", file=sys.stderr)
        sys.exit(1)

    for entry in sorted(os.listdir(output_dir)):
        subdir = os.path.join(output_dir, entry)
        if not os.path.isdir(subdir):
            continue

        # Glob for per-run metrics files
        if not eval_model_name:
            pattern = os.path.join(subdir, "*_output_*_metrics.json")
        else:
            pattern = os.path.join(subdir, f"*_output_*_{eval_model_name}_metrics.json")
            
        files = sorted(glob.glob(pattern))

        # Exclude *_metrics_overall.json (safety filter)
        files = [f for f in files if not f.endswith("_metrics_overall.json")]

        if files and len(files) > 1:
            dataset_name = entry  # subdirectory name is the dataset name
            datasets[dataset_name] = files

    return datasets


def load_metrics_file(path: str) -> list[dict]:
    """Load a single ``*_metrics.json`` file and return the list of sample dicts."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        print(f"[WARNING] Expected a JSON list in {path}, got {type(data).__name__}. Skipping.",
              file=sys.stderr)
        return []
    return data


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------
def compute_passk_for_dataset(
    files: list[str],
    metric_name: str,
    k_values: list[int],
) -> dict:
    """
    Given a list of per-run metrics files for one dataset, compute pass@k.

    Returns a dict with keys:
        num_problems, num_runs, metric_used, pass@1, pass@3, …
    """
    # Group samples across runs by their "input" field.
    # problem_results[input_text] = list of 0/1 correctness values
    problem_results: dict[str, list[int]] = collections.defaultdict(list)

    num_runs = len(files)

    # Also track per-run average accuracy for std calculation
    per_run_accuracies: list[float] = []

    for fpath in files:
        samples = load_metrics_file(fpath)
        run_correct = 0
        run_total = 0
        for sample in samples:
            input_text = sample.get("input", "")
            metrics = sample.get("metrics", {})
            correct = int(metrics.get(metric_name, 0))
            problem_results[input_text].append(correct)
            run_correct += correct
            run_total += 1
        if run_total > 0:
            per_run_accuracies.append(run_correct / run_total)

    if not problem_results:
        return {
            "num_problems": 0,
            "num_runs": num_runs,
            "metric_used": metric_name,
            "average@k": None,
            "average@k_std": None,
        }

    # Compute pass@k for each problem, then average
    result: dict = {
        "num_problems": len(problem_results),
        "num_runs": num_runs,
        "metric_used": metric_name,
    }

    # Compute average@k: mean correctness rate (c/n) across all problems
    avg_scores = []
    for input_text, correctness_list in problem_results.items():
        n = len(correctness_list)
        c = sum(correctness_list)
        avg_scores.append(c / n)
    result["average@k"] = round(sum(avg_scores) / len(avg_scores), 3)

    # Std of average performance across runs (each run gives one accuracy value)
    if len(per_run_accuracies) > 1:
        result["average@k_std"] = round(float(np.std(per_run_accuracies, ddof=1)), 3)
    else:
        result["average@k_std"] = 0.0

    for k in k_values:
        scores = []
        skipped = 0
        for input_text, correctness_list in problem_results.items():
            n = len(correctness_list)
            c = sum(correctness_list)
            if n < k:
                skipped += 1
                continue
            scores.append(pass_at_k(n, c, k))

        if skipped > 0:
            print(
                f"[WARNING] k={k}: skipped {skipped}/{len(problem_results)} problems "
                f"because n < k (n={num_runs}, k={k})",
                file=sys.stderr,
            )

        if scores:
            result[f"pass@{k}"] = round(sum(scores) / len(scores), 3)

            # Compute std across runs: for each run, compute the run-level
            # pass@k by sampling k from the remaining (num_runs-1) runs + this run.
            # Approximation: for pass@k, bootstrap over combinations of runs.
            # Practical approach: compute per-run accuracy and report its std.

            # For pass@k: bootstrap by computing pass@k for each
            # leave-one-out subset of runs, measuring variance across subsets
            per_run_passk: list[float] = []
            for run_idx in range(num_runs):
                run_scores = []
                for input_text, correctness_list in problem_results.items():
                    # Exclude the current run's contribution
                    remaining = correctness_list[:run_idx] + correctness_list[run_idx+1:]
                    n_remaining = len(remaining)
                    c_remaining = sum(remaining)
                    if n_remaining < k:
                        continue
                    run_scores.append(pass_at_k(n_remaining, c_remaining, k))
                if run_scores:
                    per_run_passk.append(sum(run_scores) / len(run_scores))

            result[f"pass@{k}_per_run"] = per_run_passk
            if len(per_run_passk) > 1:
                result[f"pass@{k}_std"] = round(float(np.std(per_run_passk, ddof=1)), 3)
            else:
                result[f"pass@{k}_std"] = 0.0
        else:
            result[f"pass@{k}"] = None  # all problems skipped
            result[f"pass@{k}_std"] = None

    return result


# ---------------------------------------------------------------------------
# Resolve metric for a dataset
# ---------------------------------------------------------------------------
def resolve_metric(dataset_name: str, overrides: dict[str, str]) -> str:
    """Return the correctness metric to use for *dataset_name*."""
    if dataset_name in overrides:
        return overrides[dataset_name]
    if dataset_name in DEFAULT_METRIC_MAP:
        return DEFAULT_METRIC_MAP[dataset_name]
    # # Fallback
    # print(
    #     f"[WARNING] Dataset '{dataset_name}' not in default metric map and no "
    #     f"override provided. Defaulting to '{_DEFAULT_FALLBACK_METRIC}'.",
    #     file=sys.stderr,
    # )
    # return _DEFAULT_FALLBACK_METRIC
    # Fallback
    print(
        f"[WARNING] Dataset '{dataset_name}' not in default metric map and no "
        f"override provided. Discarding this dataset",
        file=sys.stderr,
    )
    return None


# ---------------------------------------------------------------------------
# Pretty-print summary table
# ---------------------------------------------------------------------------
def print_summary_table(results: dict, k_values: list[int]):
    """Print a formatted table to stdout."""
    # Build column headers
    passk_headers = []
    for k in k_values:
        passk_headers.extend([f"pass@{k}", f"pass@{k}_std"])
    headers = ["Dataset", "Metric", "#Problems", "#Runs", "average@k", "average@k_std"] + passk_headers

    # Build rows
    rows = []
    for ds_name in sorted(results.keys()):
        info = results[ds_name]
        avg_val = info.get("average@k")
        avg_std = info.get("average@k_std")
        row = [
            ds_name,
            info["metric_used"],
            str(info["num_problems"]),
            str(info["num_runs"]),
            f"{avg_val:.4f}" if avg_val is not None else "N/A",
            f"{avg_std:.4f}" if avg_std is not None else "N/A",
        ]
        for k in k_values:
            val = info.get(f"pass@{k}")
            std_val = info.get(f"pass@{k}_std")
            if val is None:
                row.append("N/A")
            else:
                row.append(f"{val:.4f}")
            if std_val is None:
                row.append("N/A")
            else:
                row.append(f"{std_val:.4f}")
        rows.append(row)

    # Compute column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    # Format
    def fmt_row(cells):
        return " | ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(cells))

    sep = "-+-".join("-" * w for w in col_widths)

    print()
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute pass@k metrics from evaluation *_metrics.json files."
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Path to model output directory (e.g. outputs/eval_qwen2.5_3b_sft_ARPO).",
    )
    parser.add_argument(
        "--eval_model_name",
        type=str,
    )
    parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=[1],
        help="List of k values for pass@k (default: 1).",
    )
    parser.add_argument(
        "--metric_override",
        nargs="*",
        default=[],
        help="Override metric for specific datasets. Format: dataset=metric "
             "(e.g. aime24=math_equal hotpotqa=em).",
    )
    parser.add_argument(
        "--output_file",
        default=None,
        help="Where to save the JSON results (default: <output_dir>/passk_results.json).",
    )
    return parser.parse_args()


def parse_metric_overrides(raw: list[str]) -> dict[str, str]:
    """Parse ``['dataset=metric', ...]`` into a dict."""
    overrides: dict[str, str] = {}
    for item in raw:
        if "=" not in item:
            print(
                f"[WARNING] Ignoring malformed metric_override '{item}' "
                f"(expected format: dataset=metric).",
                file=sys.stderr,
            )
            continue
        ds, metric = item.split("=", 1)
        overrides[ds.strip()] = metric.strip()
    return overrides


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    output_dir = args.output_dir
    k_values = sorted(set(args.k))
    overrides = parse_metric_overrides(args.metric_override)
    output_file = args.output_file or os.path.join(output_dir, "passk_results.json")

    print(f"Output directory : {output_dir}")
    print(f"k values         : {k_values}")
    if overrides:
        print(f"Metric overrides : {overrides}")
    print(f"Results file     : {output_file}")

    # 1. Discover datasets
    datasets = discover_datasets(output_dir, args.eval_model_name)
    if not datasets:
        print("[ERROR] No dataset subdirectories with metrics files found.", file=sys.stderr)
        sys.exit(1)

    print(f"\nDiscovered {len(datasets)} dataset(s): {', '.join(sorted(datasets.keys()))}")

    # 2. Compute pass@k per dataset
    results: dict[str, dict] = {}
    for ds_name, files in sorted(datasets.items()):
        metric_name = resolve_metric(ds_name, overrides)
        if not metric_name:
            continue
        ds_result = compute_passk_for_dataset(files, metric_name, k_values)
        results[ds_name] = ds_result

    # 3. Print summary table
    print_summary_table(results, k_values)

    # 4. Save JSON
    model_dir = os.path.basename(os.path.normpath(output_dir))
    output_data = {
        "model_dir": model_dir,
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "k_values": k_values,
        "results": results,
    }

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as fh:
        json.dump(output_data, fh, indent=4, ensure_ascii=False)

    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
