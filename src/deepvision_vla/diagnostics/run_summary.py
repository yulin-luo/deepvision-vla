"""Summarize and plot a completed single-model BridgeV2 diagnostic run on CPU.

This lightweight reporter reads a single completed `diagnostics run` directory
(such as a 16-image pilot or a 1,500-image single-model run) without requiring
an internal three-model analysis permit. It verifies the terminal journal digest
recorded in `result.json`, preserves missing/incomplete accounting, computes
paired-source means and bootstrap intervals, and writes JSON, CSV, PNG and PDF
outputs to a new directory.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

COLORS = ("#0072B2", "#B74C00", "#008477", "#815399")
MODEL_TITLES = {
    "openvla": "OpenVLA-7B",
    "pi0": "Bridge Pi0",
    "qwen_h16": "QwenVLA-OFT H16",
}
METRIC_LABELS = {
    "gt_mse": "First-step action GT MSE",
    "native_prediction_drift": "Native full-chunk prediction drift",
    "normalized_prediction_drift": "Normalized full-chunk prediction drift",
    "first_step_native_drift": "Native first-step prediction drift",
    "first_step_normalized_drift": "Normalized first-step prediction drift",
    "source_bound_dataset_reference_mse": "Dataset-reference MSE",
}
COMPLETE_STATUSES = {"new_complete", "history_reused", "within_run_alias"}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_result_dir(run_path):
    run_path = Path(run_path).resolve(strict=True)
    if (run_path / "result.json").is_file():
        return run_path
    nested = run_path / "result"
    if (nested / "result.json").is_file():
        return nested
    raise FileNotFoundError(f"Could not find result.json under {run_path}")


def extract_metric(record, metric_name):
    metrics = record.get("metrics") or {}
    if metric_name == "gt_mse":
        value = metrics.get("gt_mse")
    elif metric_name == "native_prediction_drift":
        value = (metrics.get("native_prediction_drift") or {}).get("full_chunk_mse")
    elif metric_name == "normalized_prediction_drift":
        value = (metrics.get("normalized_prediction_drift") or {}).get("full_chunk_mse")
    elif metric_name == "first_step_native_drift":
        value = (metrics.get("native_prediction_drift") or {}).get("first_step_mse")
    elif metric_name == "first_step_normalized_drift":
        value = (metrics.get("normalized_prediction_drift") or {}).get("first_step_mse")
    elif metric_name == "source_bound_dataset_reference_mse":
        value = metrics.get("source_bound_dataset_reference_mse")
    else:
        raise ValueError(f"Unsupported metric: {metric_name}")
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Non-finite {metric_name} in {record.get('request_id')}")
    return numeric


def default_metric(model, rows):
    if model == "openvla":
        return "gt_mse"
    if model == "qwen_h16":
        return "normalized_prediction_drift"
    if model == "pi0":
        for row in rows:
            if row.get("region") == "primary_task_roi" and extract_metric(row, "source_bound_dataset_reference_mse") is not None:
                return "source_bound_dataset_reference_mse"
        return "native_prediction_drift"
    return "native_prediction_drift"


def bootstrap_mean_ci(values, rng, resamples):
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if len(array) < 2 or resamples <= 0:
        return mean, [mean, mean]
    indices = rng.integers(len(array), size=(resamples, len(array)))
    draws = array[indices].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return mean, [float(lo), float(hi)]


def load_verified_run(run_path, *, allow_partial=False):
    result_dir = resolve_result_dir(run_path)
    result = json.loads((result_dir / "result.json").read_bytes())
    model = result.get("model")
    if not model:
        raise ValueError("result.json is missing the model field")
    if not allow_partial:
        if not result.get("evaluation_inventory_complete") or result.get("missing_prediction_records", 0) != 0:
            raise ValueError(
                "Run is incomplete; pass --allow-partial to summarize completed records explicitly"
            )
    terminal_files = result.get("terminal_files") or ["results.jsonl"]
    expected_hashes = dict(result.get("terminal_file_sha256") or {})
    if "results.jsonl" in terminal_files and "results.jsonl" not in expected_hashes and result.get("terminal_jsonl_sha256"):
        expected_hashes["results.jsonl"] = result["terminal_jsonl_sha256"]

    rows = []
    verified_hashes = {}
    for name in terminal_files:
        path = result_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing terminal journal: {path}")
        actual = file_sha256(path)
        expected = expected_hashes.get(name)
        if expected and actual != expected:
            raise ValueError(f"Terminal journal digest mismatch for {name}")
        verified_hashes[name] = actual
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return result_dir, result, rows, verified_hashes


def summarize_run(run_path, *, metric="auto", region="primary_task_roi", resamples=2000, seed=20261114, allow_partial=False):
    result_dir, result, rows, verified_hashes = load_verified_run(run_path, allow_partial=allow_partial)
    model = result["model"]
    metric_name = default_metric(model, rows) if metric == "auto" else metric
    if metric_name not in METRIC_LABELS:
        raise ValueError(f"Unsupported metric: {metric_name}")

    status_counts = defaultdict(int)
    baseline_by_source = {}
    grid = defaultdict(dict)
    layers_seen = set()
    ratios_seen = set()
    all_sources = set()

    for row in rows:
        status = row.get("status", "unknown")
        status_counts[status] += 1
        sid = row.get("sample_id")
        if sid:
            all_sources.add(sid)
        if status not in COMPLETE_STATUSES:
            continue
        value = extract_metric(row, metric_name)
        if value is None:
            continue
        if row.get("region") == "baseline":
            baseline_by_source[sid] = value
        elif row.get("region") == region:
            layer = int(row["layer"])
            keep = float(row["keep_ratio"])
            layers_seen.add(layer)
            ratios_seen.add(keep)
            grid[(layer, keep)][sid] = value

    layers = sorted(layers_seen)
    keep_ratios = sorted(ratios_seen)
    if not layers or not keep_ratios:
        raise ValueError(f"No completed records found for region={region!r} and metric={metric_name!r}")

    required_cells = [(layer, keep) for layer in layers for keep in keep_ratios]
    paired_sources = sorted(set.intersection(*(set(grid[cell]) for cell in required_cells)))
    if not paired_sources:
        raise ValueError(f"No source has complete coverage across all {len(required_cells)} layer/ratio cells")

    rng = np.random.default_rng(seed)
    curves = {}
    csv_rows = []
    for layer in layers:
        layer_means = []
        layer_lo = []
        layer_hi = []
        for keep in keep_ratios:
            vals = [grid[(layer, keep)][sid] for sid in paired_sources]
            mean, (lo, hi) = bootstrap_mean_ci(vals, rng, resamples)
            layer_means.append(mean)
            layer_lo.append(lo)
            layer_hi.append(hi)
            csv_rows.append({
                "model": model,
                "metric": metric_name,
                "region": region,
                "layer": layer,
                "keep_ratio": keep,
                "sources": len(paired_sources),
                "mean": mean,
                "ci95_low": lo,
                "ci95_high": hi,
            })
        curves[str(layer)] = {"mean": layer_means, "ci95": [layer_lo, layer_hi]}

    baseline_values = [baseline_by_source[sid] for sid in paired_sources if sid in baseline_by_source]
    baseline_summary = None
    if baseline_values:
        b_mean, b_ci = bootstrap_mean_ci(baseline_values, rng, resamples)
        baseline_summary = {"sources": len(baseline_values), "mean": b_mean, "ci95": b_ci}

    lowest_keep = keep_ratios[0]
    first_layer, last_layer = layers[0], layers[-1]
    first_minus_last = [
        grid[(first_layer, lowest_keep)][sid] - grid[(last_layer, lowest_keep)][sid]
        for sid in paired_sources
    ]
    fml_mean, fml_ci = bootstrap_mean_ci(first_minus_last, rng, resamples)
    lmf_mean, lmf_ci = -fml_mean, [-fml_ci[1], -fml_ci[0]]

    summary = {
        "schema": "deepvision_single_run_summary_v1",
        "model": model,
        "metric": metric_name,
        "metric_label": METRIC_LABELS[metric_name],
        "region": region,
        "run_result_dir": str(result_dir),
        "terminal_file_sha256": verified_hashes,
        "evaluation_inventory_complete": bool(result.get("evaluation_inventory_complete")),
        "planned_requested": (result.get("planned") or {}).get("requested"),
        "terminal_records": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "total_sources_seen": len(all_sources),
        "paired_sources": len(paired_sources),
        "layers": layers,
        "keep_ratios": keep_ratios,
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "baseline": baseline_summary,
        "curves": curves,
        "lowest_keep_layer_contrast": {
            "keep_ratio": lowest_keep,
            "first_layer": first_layer,
            "last_layer": last_layer,
            "first_minus_last_mean": fml_mean,
            "first_minus_last_ci95": fml_ci,
            "last_minus_first_mean": lmf_mean,
            "last_minus_first_ci95": lmf_ci,
        },
    }
    return summary, csv_rows


def render_plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with matplotlib.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
        "pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 10,
        "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
    }):
        fig, axis = plt.subplots(figsize=(6.8, 4.1))
        fig.subplots_adjust(left=0.14, right=0.97, bottom=0.20, top=0.73)
        x = summary["keep_ratios"]
        for i, layer in enumerate(summary["layers"]):
            color = COLORS[i % len(COLORS)]
            curve = summary["curves"][str(layer)]
            lo, hi = curve["ci95"]
            axis.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0)
            axis.plot(x, curve["mean"], color=color, marker="o", markersize=3.8,
                      linewidth=1.7, label=f"Layer {layer}")
        if summary["baseline"] is not None:
            axis.axhline(summary["baseline"]["mean"], color="#64748B", linestyle="--",
                         linewidth=1.1, label="Unmasked baseline")
        axis.set_xlim(min(x) - 0.02, max(x) + 0.02)
        axis.set_xticks(x if len(x) <= 6 else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axis.set_xlabel("Nominal ROI retention")
        axis.set_ylabel(summary["metric_label"])
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.16)
        title = MODEL_TITLES.get(summary["model"], summary["model"])
        fig.text(0.14, 0.955, f"Layer-wise ROI masking: {title}", fontsize=15, weight="bold", va="top")
        fig.text(
            0.14, 0.855,
            f"{summary['paired_sources']} paired BridgeData V2 episodes ({summary['region']})",
            color="#475569",
        )
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        fig.legend(axis_handles, axis_labels, ncol=min(len(axis_labels), 5), loc="lower left",
                   bbox_to_anchor=(0.125, 0.745), columnspacing=1.1, fontsize=8.8)
        fig.text(
            0.14, 0.055,
            f"Shading shows pointwise 95% paired-source bootstrap intervals ({summary['bootstrap_resamples']} resamples).",
            fontsize=8.3, color="#475569",
        )
        fig.savefig(output / "curve.pdf", facecolor="white")
        fig.savefig(output / "curve.png", facecolor="white", dpi=240)
        plt.close(fig)


def write_summary(summary, csv_rows, output, *, no_plot=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    if not no_plot:
        render_plot(summary, output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed single-model run directory or its result/ subdirectory.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for summary.json, summary.csv, curve.png, and curve.pdf.")
    parser.add_argument("--metric", default="auto", choices=("auto", *METRIC_LABELS.keys()))
    parser.add_argument("--region", default="primary_task_roi")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--allow-partial", action="store_true", help="Summarize completed records even if the run inventory is incomplete.")
    parser.add_argument("--no-plot", action="store_true", help="Write summary.json and summary.csv without rendering matplotlib figures.")
    args = parser.parse_args(argv)
    if args.resamples < 0:
        parser.error("--resamples must be non-negative")
    summary, csv_rows = summarize_run(
        args.run,
        metric=args.metric,
        region=args.region,
        resamples=args.resamples,
        seed=args.seed,
        allow_partial=args.allow_partial,
    )
    write_summary(summary, csv_rows, args.output, no_plot=args.no_plot)
    print(json.dumps({
        "model": summary["model"],
        "metric": summary["metric"],
        "paired_sources": summary["paired_sources"],
        "layers": summary["layers"],
        "keep_ratios": summary["keep_ratios"],
        "lowest_keep_layer_contrast": summary["lowest_keep_layer_contrast"],
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
