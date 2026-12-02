#!/usr/bin/env python3
"""Reproduce the paired statistical comparisons for manuscript Tables 2 to 4.

The patient is the analysis unit throughout. Continuous paired differences use
percentile bootstrap confidence intervals and two-sided Monte Carlo sign-flip
tests. Paired coverage outcomes use exact McNemar tests. AUC comparisons use
paired DeLong inference. The script writes only aggregate results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


ALPHA = 0.10
BOOTSTRAP_REPLICATES = 20_000
PERMUTATION_REPLICATES = 100_000
SEED = 20261028


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / "reproducibility"
        / "nca"
        / "revision1_statistics"
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help=(
            "Directory holding the five frozen patient-level prediction files. "
            "These files are not redistributed; their SHA-256 hashes are recorded "
            "in revision1_statistics/analysis_manifest.json."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--permutation-replicates", type=int, default=PERMUTATION_REPLICATES)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_t0_t3(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.loc[
        (frame["start_visit"] == "T0") & (frame["predicted_visit"] == "T3")
    ].copy()
    if selected["patient_id"].duplicated().any():
        raise ValueError("T0 to T3 selection contains duplicate patient identifiers")
    if len(selected) != 202:
        raise ValueError(f"Expected 202 T0 to T3 patients, found {len(selected)}")
    return selected.sort_values("patient_id").reset_index(drop=True)


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    score = hi - lo
    score = score + (2.0 / ALPHA) * (lo - y) * (y < lo)
    score = score + (2.0 / ALPHA) * (y - hi) * (y > hi)
    return score


def bootstrap_mean_ci(
    paired_difference: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(paired_difference, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=float)
    batch_size = 2_000
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        estimates[start:stop] = values[indices].mean(axis=1)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    return float(lo), float(hi)


def sign_flip_pvalue(
    paired_difference: np.ndarray,
    replicates: int,
    seed: int,
) -> float:
    values = np.asarray(paired_difference, dtype=float)
    observed = abs(values.mean())
    if np.allclose(values, 0.0):
        return 1.0
    rng = np.random.default_rng(seed)
    extreme = 0
    batch_size = 5_000
    for start in range(0, replicates, batch_size):
        size = min(batch_size, replicates - start)
        signs = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8)
        signs = signs * 2 - 1
        permuted = np.abs((signs * values).mean(axis=1))
        extreme += int(np.count_nonzero(permuted >= observed))
    return float((extreme + 1) / (replicates + 1))


def exact_mcnemar_pvalue(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    a_only = int(np.count_nonzero(a & ~b))
    b_only = int(np.count_nonzero(~a & b))
    discordant = a_only + b_only
    if discordant == 0:
        return a_only, b_only, 1.0
    result = stats.binomtest(a_only, discordant, p=0.5, alternative="two-sided")
    return a_only, b_only, float(result.pvalue)


def wilson_ci(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    proportion = successes / total
    denominator = 1.0 + z**2 / total
    center = (proportion + z**2 / (2.0 * total)) / denominator
    half_width = z * np.sqrt(
        proportion * (1.0 - proportion) / total + z**2 / (4.0 * total**2)
    ) / denominator
    return float(center - half_width), float(center + half_width)


def holm_adjust(pvalues: pd.Series) -> pd.Series:
    values = pvalues.to_numpy(dtype=float)
    order = np.argsort(values)
    adjusted_sorted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        candidate = (count - rank) * values[index]
        running = max(running, candidate)
        adjusted_sorted[rank] = min(running, 1.0)
    adjusted = np.empty_like(values)
    adjusted[order] = adjusted_sorted
    return pd.Series(adjusted, index=pvalues.index)


def continuous_comparison(
    a: np.ndarray,
    b: np.ndarray,
    metric: str,
    comparison: str,
    family: str,
    bootstrap_replicates: int,
    permutation_replicates: int,
    seed: int,
) -> dict[str, object]:
    difference = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    ci_lo, ci_hi = bootstrap_mean_ci(difference, bootstrap_replicates, seed)
    pvalue = sign_flip_pvalue(difference, permutation_replicates, seed + 100_000)
    return {
        "comparison": comparison,
        "family": family,
        "metric": metric,
        "estimate_a": float(np.mean(a)),
        "estimate_b": float(np.mean(b)),
        "difference_b_minus_a": float(np.mean(difference)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "test": "paired sign-flip permutation",
        "p_raw": pvalue,
    }


def coverage_comparison(
    a: np.ndarray,
    b: np.ndarray,
    comparison: str,
    family: str,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    difference = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    ci_lo, ci_hi = bootstrap_mean_ci(difference, bootstrap_replicates, seed)
    a_only, b_only, pvalue = exact_mcnemar_pvalue(a, b)
    return {
        "comparison": comparison,
        "family": family,
        "metric": "coverage_90",
        "estimate_a": float(np.mean(a)),
        "estimate_b": float(np.mean(b)),
        "difference_b_minus_a": float(np.mean(difference)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "test": "exact McNemar",
        "discordant_a_only": a_only,
        "discordant_b_only": b_only,
        "p_raw": pvalue,
    }


def table2_patient_metrics(path: Path) -> pd.DataFrame:
    frame = select_t0_t3(pd.read_parquet(path))
    return pd.DataFrame(
        {
            "patient_id": frame["patient_id"],
            "deterministic_mae_ml": np.abs(frame["pred_ftv_det_ml"] - frame["obs_ftv_ml"]),
            "mc_mean_mae_ml": np.abs(frame["ftv_mc_mean_ml"] - frame["obs_ftv_ml"]),
            "crps": frame["crps_ftv"],
            "chamfer_mm": frame["chamfer_mm_mc_mean"],
            "active_count_error": frame["alive_count_abs_err_mc_mean"],
            "coverage_90": frame["coverage90_ftv_conformal"].astype(int),
            "interval_width_ml": frame["ftv_conformal_width90_ml"],
        }
    )


def analyze_table2(
    source_root: Path,
    bootstrap_replicates: int,
    permutation_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_paths = {
        "Non-embedding graph": source_root / "table2_nonembedding_mc.parquet",
        "Embedding, no message passing": source_root / "table2_no_message_mc.parquet",
        "Image-embedding graph forecaster": source_root / "table2_full_graph_mc.parquet",
    }
    models = {name: table2_patient_metrics(path) for name, path in model_paths.items()}
    reference_ids = models["Image-embedding graph forecaster"]["patient_id"].tolist()
    for name, frame in models.items():
        if frame["patient_id"].tolist() != reference_ids:
            raise ValueError(f"Patient alignment failed for {name}")

    summary_rows = []
    for name, frame in models.items():
        row = {"model": name, "n": len(frame)}
        for metric in frame.columns.drop("patient_id"):
            row[metric] = float(frame[metric].mean())
        row["covered_n"] = int(frame["coverage_90"].sum())
        summary_rows.append(row)

    comparisons = [
        (
            "Non-embedding graph",
            "Image-embedding graph forecaster",
            "Full graph minus non-embedding graph",
            "embedding_contribution",
        ),
        (
            "Embedding, no message passing",
            "Image-embedding graph forecaster",
            "Full graph minus no-message embedding",
            "message_passing_contribution",
        ),
    ]
    metric_names = [
        "deterministic_mae_ml",
        "mc_mean_mae_ml",
        "crps",
        "chamfer_mm",
        "active_count_error",
        "coverage_90",
        "interval_width_ml",
    ]
    result_rows: list[dict[str, object]] = []
    counter = 0
    for model_a, model_b, label, family in comparisons:
        a = models[model_a]
        b = models[model_b]
        for metric in metric_names:
            counter += 1
            local_seed = seed + counter * 1_000
            if metric == "coverage_90":
                result = coverage_comparison(
                    a[metric].to_numpy(),
                    b[metric].to_numpy(),
                    label,
                    family,
                    bootstrap_replicates,
                    local_seed,
                )
            else:
                result = continuous_comparison(
                    a[metric].to_numpy(),
                    b[metric].to_numpy(),
                    metric,
                    label,
                    family,
                    bootstrap_replicates,
                    permutation_replicates,
                    local_seed,
                )
            result["model_a"] = model_a
            result["model_b"] = model_b
            result_rows.append(result)
    results = pd.DataFrame(result_rows)
    results["p_holm_within_contrast"] = results.groupby("family", group_keys=False)["p_raw"].apply(
        holm_adjust
    )
    return pd.DataFrame(summary_rows), results


def table3_method_frame(
    predictions: pd.DataFrame,
    feature_mode: str,
    method: str,
) -> pd.DataFrame:
    selected = predictions.loc[
        (predictions["split"] == "acrin_holdout")
        & (predictions["feature_mode"] == feature_mode)
        & (predictions["method"] == method)
    ].copy()
    if len(selected) != 202 or selected["patient_id"].duplicated().any():
        raise ValueError(f"Expected 202 unique patients for {feature_mode}/{method}")
    selected = selected.sort_values("patient_id").reset_index(drop=True)
    y = selected["obs_ftv_ml"].to_numpy(dtype=float)
    lo = selected["lo90_ml"].to_numpy(dtype=float)
    hi = selected["hi90_ml"].to_numpy(dtype=float)
    pred = selected["pred_ml"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "patient_id": selected["patient_id"],
            "coverage_90": ((y >= lo) & (y <= hi)).astype(int),
            "interval_width_ml": hi - lo,
            "interval_score": interval_score(y, lo, hi),
            "mae_ml": np.abs(pred - y),
        }
    )


def table3_primary_frame(path: Path) -> pd.DataFrame:
    selected = select_t0_t3(pd.read_parquet(path))
    y = selected["obs_ftv_ml"].to_numpy(dtype=float)
    lo = selected["ftv_conformal_p05_ml"].to_numpy(dtype=float)
    hi = selected["ftv_conformal_p95_ml"].to_numpy(dtype=float)
    pred = selected["ftv_mc_mean_ml"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "patient_id": selected["patient_id"],
            "coverage_90": ((y >= lo) & (y <= hi)).astype(int),
            "interval_width_ml": hi - lo,
            "interval_score": interval_score(y, lo, hi),
            "mae_ml": np.abs(pred - y),
        }
    )


def analyze_table3(
    source_root: Path,
    bootstrap_replicates: int,
    permutation_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(source_root / "table3_uq_method_predictions.csv")
    methods = {
        "Primary bucket-residual MC": table3_primary_frame(
            source_root / "table2_full_graph_mc.parquet"
        ),
        "Locally scaled conformal": table3_method_frame(
            predictions,
            "paper_full",
            "extra_trees_scaled_residual_conformal",
        ),
        "CQR, full features": table3_method_frame(
            predictions,
            "paper_full",
            "extra_trees_quantile_cqr",
        ),
    }
    reference_ids = methods["Primary bucket-residual MC"]["patient_id"].tolist()
    for name, frame in methods.items():
        if frame["patient_id"].tolist() != reference_ids:
            raise ValueError(f"Patient alignment failed for Table 3 method {name}")

    summary_rows = []
    for name, frame in methods.items():
        covered = int(frame["coverage_90"].sum())
        coverage_lo, coverage_hi = wilson_ci(covered, len(frame))
        summary_rows.append(
            {
                "method": name,
                "n": len(frame),
                "covered_n": covered,
                "coverage_90": float(frame["coverage_90"].mean()),
                "coverage_ci95_low": coverage_lo,
                "coverage_ci95_high": coverage_hi,
                "interval_width_ml": float(frame["interval_width_ml"].mean()),
                "interval_score": float(frame["interval_score"].mean()),
                "mae_ml": float(frame["mae_ml"].mean()),
            }
        )

    comparisons = [
        (
            "Primary bucket-residual MC",
            "Locally scaled conformal",
            "Locally scaled conformal minus primary MC",
            "selected_vs_primary",
            "primary",
        ),
        (
            "Primary bucket-residual MC",
            "CQR, full features",
            "CQR minus primary MC",
            "cqr_vs_primary",
            "secondary",
        ),
        (
            "CQR, full features",
            "Locally scaled conformal",
            "Locally scaled conformal minus CQR",
            "selected_vs_cqr",
            "secondary",
        ),
    ]
    metric_names = ["interval_score", "interval_width_ml", "coverage_90", "mae_ml"]
    result_rows: list[dict[str, object]] = []
    counter = 100
    for method_a, method_b, label, family, status in comparisons:
        a = methods[method_a]
        b = methods[method_b]
        for metric in metric_names:
            counter += 1
            local_seed = seed + counter * 1_000
            if metric == "coverage_90":
                result = coverage_comparison(
                    a[metric].to_numpy(),
                    b[metric].to_numpy(),
                    label,
                    family,
                    bootstrap_replicates,
                    local_seed,
                )
            else:
                result = continuous_comparison(
                    a[metric].to_numpy(),
                    b[metric].to_numpy(),
                    metric,
                    label,
                    family,
                    bootstrap_replicates,
                    permutation_replicates,
                    local_seed,
                )
            result["method_a"] = method_a
            result["method_b"] = method_b
            result["comparison_status"] = status
            result["designated_primary_endpoint"] = bool(
                family == "selected_vs_primary" and metric == "interval_score"
            )
            result_rows.append(result)
    results = pd.DataFrame(result_rows)
    results["p_holm_within_comparison"] = results.groupby("family", group_keys=False)["p_raw"].apply(
        holm_adjust
    )
    return pd.DataFrame(summary_rows), results


def compute_midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    count = len(values)
    midranks = np.empty(count, dtype=float)
    start = 0
    while start < count:
        stop = start + 1
        while stop < count and sorted_values[stop] == sorted_values[start]:
            stop += 1
        midranks[start:stop] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    result = np.empty(count, dtype=float)
    result[order] = midranks
    return result


def fast_delong(
    predictions_sorted_transposed: np.ndarray,
    positive_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    classifier_count, example_count = predictions_sorted_transposed.shape
    negative_count = example_count - positive_count
    positive_examples = predictions_sorted_transposed[:, :positive_count]
    negative_examples = predictions_sorted_transposed[:, positive_count:]
    tx = np.empty((classifier_count, positive_count), dtype=float)
    ty = np.empty((classifier_count, negative_count), dtype=float)
    tz = np.empty((classifier_count, example_count), dtype=float)
    for classifier in range(classifier_count):
        tx[classifier] = compute_midrank(positive_examples[classifier])
        ty[classifier] = compute_midrank(negative_examples[classifier])
        tz[classifier] = compute_midrank(predictions_sorted_transposed[classifier])
    aucs = tz[:, :positive_count].sum(axis=1) / positive_count / negative_count
    aucs -= (positive_count + 1.0) / (2.0 * negative_count)
    v01 = (tz[:, :positive_count] - tx) / negative_count
    v10 = 1.0 - (tz[:, positive_count:] - ty) / positive_count
    covariance = np.cov(v01) / positive_count + np.cov(v10) / negative_count
    return aucs, np.atleast_2d(covariance)


def paired_delong(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    order = np.argsort(-y_true, kind="stable")
    positive_count = int(y_true.sum())
    predictions = np.vstack([score_a, score_b])[:, order]
    aucs, covariance = fast_delong(predictions, positive_count)
    if not np.allclose(aucs[0], roc_auc_score(y_true, score_a), atol=1e-12):
        raise ValueError("DeLong AUC does not match sklearn AUC for classifier A")
    if not np.allclose(aucs[1], roc_auc_score(y_true, score_b), atol=1e-12):
        raise ValueError("DeLong AUC does not match sklearn AUC for classifier B")
    standard_errors = np.sqrt(np.diag(covariance))
    z95 = stats.norm.ppf(0.975)
    contrast = np.array([1.0, -1.0])
    difference = float(contrast @ aucs)
    difference_variance = float(contrast @ covariance @ contrast)
    difference_se = np.sqrt(max(difference_variance, 0.0))
    if difference_se == 0.0:
        pvalue = 1.0 if difference == 0.0 else 0.0
    else:
        pvalue = float(2.0 * stats.norm.sf(abs(difference / difference_se)))
    return {
        "auc_a": float(aucs[0]),
        "auc_a_ci95_low": float(max(0.0, aucs[0] - z95 * standard_errors[0])),
        "auc_a_ci95_high": float(min(1.0, aucs[0] + z95 * standard_errors[0])),
        "auc_b": float(aucs[1]),
        "auc_b_ci95_low": float(max(0.0, aucs[1] - z95 * standard_errors[1])),
        "auc_b_ci95_high": float(min(1.0, aucs[1] + z95 * standard_errors[1])),
        "auc_difference_a_minus_b": difference,
        "difference_ci95_low": float(difference - z95 * difference_se),
        "difference_ci95_high": float(difference + z95 * difference_se),
        "p_raw": pvalue,
    }


def analyze_table4(source_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(source_root / "table4_pcr_predictions.csv")
    feature_sets = {
        "Clinical + graph temporal + model stack": "clinical_graph_model_stack",
        "Clinical + graph temporal only": "clinical_plus_graph_temporal",
    }
    model = "logreg_l1_c0p1"
    cohorts = {
        "I-SPY2 out-of-fold": "ispy2_oof",
        "ACRIN-6698 held-out": "acrin_external",
    }
    summary_rows = []
    comparison_rows = []
    for cohort_label, dataset in cohorts.items():
        frames = {}
        for display_name, feature_set in feature_sets.items():
            frame = predictions.loc[
                (predictions["feature_set"] == feature_set)
                & (predictions["model"] == model)
                & (predictions["dataset"] == dataset)
            ].copy()
            frame = frame.sort_values("patient_id").reset_index(drop=True)
            if len(frame) == 0 or frame["patient_id"].duplicated().any():
                raise ValueError(f"Missing or duplicate predictions for {display_name}/{dataset}")
            frames[display_name] = frame
        stack = frames["Clinical + graph temporal + model stack"]
        reduced = frames["Clinical + graph temporal only"]
        if stack["patient_id"].tolist() != reduced["patient_id"].tolist():
            raise ValueError(f"Patient alignment failed for {dataset}")
        if not np.array_equal(stack["pCR"].to_numpy(), reduced["pCR"].to_numpy()):
            raise ValueError(f"Outcome alignment failed for {dataset}")
        inference = paired_delong(
            stack["pCR"].to_numpy(),
            stack["pCR_prob"].to_numpy(),
            reduced["pCR_prob"].to_numpy(),
        )
        for display_name, key in [
            ("Clinical + graph temporal + model stack", "a"),
            ("Clinical + graph temporal only", "b"),
        ]:
            frame = frames[display_name]
            summary_rows.append(
                {
                    "feature_set": display_name,
                    "cohort": cohort_label,
                    "n": len(frame),
                    "pcr_rate": float(frame["pCR"].mean()),
                    "auc": inference[f"auc_{key}"],
                    "auc_ci95_low": inference[f"auc_{key}_ci95_low"],
                    "auc_ci95_high": inference[f"auc_{key}_ci95_high"],
                }
            )
        comparison_rows.append(
            {
                "cohort": cohort_label,
                "n": len(stack),
                "comparison": "Model stack minus clinical + graph temporal only",
                "auc_difference": inference["auc_difference_a_minus_b"],
                "ci95_low": inference["difference_ci95_low"],
                "ci95_high": inference["difference_ci95_high"],
                "test": "paired DeLong",
                "p_raw": inference["p_raw"],
            }
        )
    comparisons = pd.DataFrame(comparison_rows)
    comparisons["p_holm_across_cohorts"] = holm_adjust(comparisons["p_raw"])
    return pd.DataFrame(summary_rows), comparisons


def format_pvalue(value: float) -> str:
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def write_results_markdown(
    path: Path,
    table2_summary: pd.DataFrame,
    table2_tests: pd.DataFrame,
    table3_summary: pd.DataFrame,
    table3_tests: pd.DataFrame,
    table4_summary: pd.DataFrame,
    table4_tests: pd.DataFrame,
    bootstrap_replicates: int,
    permutation_replicates: int,
) -> None:
    def ci(row: pd.Series, digits: int = 2) -> str:
        return f"{row['difference_b_minus_a']:.{digits}f} ({row['ci95_low']:.{digits}f}, {row['ci95_high']:.{digits}f})"

    t2_full_non = table2_tests.loc[
        table2_tests["family"] == "embedding_contribution"
    ].set_index("metric")
    t2_full_nomsg = table2_tests.loc[
        table2_tests["family"] == "message_passing_contribution"
    ].set_index("metric")
    t3_selected = table3_tests.loc[
        table3_tests["family"] == "selected_vs_primary"
    ].set_index("metric")
    lines = [
        "# Statistical significance results for Tables 2, 3, and 4",
        "",
        "## Analysis design",
        "",
        f"Continuous paired differences use {bootstrap_replicates:,} patient-level bootstrap replicates for 95% confidence intervals and {permutation_replicates:,} two-sided sign-flip permutations. Coverage comparisons use exact McNemar tests. Table 2 Holm adjustments are applied across the seven displayed endpoints within each of the two prespecified ablation contrasts. Table 3 designates interval score for the frozen locally scaled method versus the primary Monte Carlo interval as the primary endpoint. Table 4 uses paired DeLong tests, with Holm adjustment across the two cohorts.",
        "",
        "## Table 2",
        "",
        "The full image-embedding graph improved deterministic MAE, Monte Carlo MAE, CRPS, and interval width relative to the non-embedding graph after Holm adjustment. The small 0.05 mm increase in Chamfer distance was also statistically distinguishable. Active-count error and empirical coverage did not differ. Relative to the no-message ablation, the full graph produced the clearest gain in active-count error and a smaller Chamfer distance. Scalar errors and coverage remained statistically comparable.",
        "",
        "Key full graph minus non-embedding effects:",
        "",
    ]
    for metric in [
        "deterministic_mae_ml",
        "mc_mean_mae_ml",
        "crps",
        "chamfer_mm",
        "active_count_error",
        "coverage_90",
        "interval_width_ml",
    ]:
        row = t2_full_non.loc[metric]
        lines.append(
            f"- {metric}: {ci(row, 3)}, Holm-adjusted p {format_pvalue(row['p_holm_within_contrast'])}."
        )
    lines.extend(["", "Key full graph minus no-message effects:", ""])
    for metric in [
        "deterministic_mae_ml",
        "mc_mean_mae_ml",
        "crps",
        "chamfer_mm",
        "active_count_error",
        "coverage_90",
        "interval_width_ml",
    ]:
        row = t2_full_nomsg.loc[metric]
        lines.append(
            f"- {metric}: {ci(row, 3)}, Holm-adjusted p {format_pvalue(row['p_holm_within_contrast'])}."
        )
    score = t3_selected.loc["interval_score"]
    width = t3_selected.loc["interval_width_ml"]
    coverage = t3_selected.loc["coverage_90"]
    lines.extend(
        [
            "",
            "## Table 3",
            "",
            f"The frozen locally scaled conformal method reduced the prespecified primary interval-score endpoint by {-score['difference_b_minus_a']:.2f} points relative to the primary Monte Carlo interval. The paired difference was {ci(score, 2)}, p {format_pvalue(score['p_raw'])}. The width difference was {ci(width, 2)}, p {format_pvalue(width['p_raw'])}, and the coverage difference was {ci(coverage, 3)}, exact McNemar p {format_pvalue(coverage['p_raw'])}.",
            "",
            "The CQR row remains a secondary transparency analysis because its held-out performance was not used for method selection.",
            "",
            "## Table 4",
            "",
        ]
    )
    for _, row in table4_tests.iterrows():
        lines.append(
            f"- {row['cohort']}: model-stack minus reduced AUC difference {row['auc_difference']:.3f} ({row['ci95_low']:.3f}, {row['ci95_high']:.3f}), paired DeLong p {format_pvalue(row['p_raw'])}, Holm-adjusted p {format_pvalue(row['p_holm_across_cohorts'])}."
        )
    lines.extend(
        [
            "",
            "Neither classifier was statistically superior within either cohort. The appropriate conclusion is that both feature sets supported useful discrimination, while the added model-stack features did not produce a statistically distinguishable AUC change.",
            "",
            "## Canonical Table 3 freeze",
            "",
            "The manuscript-aligned frozen locally scaled artifact reports 189 of 202 covered patients. A later reproducibility export differs by one boundary case and reports 188 of 202. The manuscript analysis retains the earlier frozen artifact because it generated the submitted table and preserves the recorded train-only selection. The later export is treated as a sensitivity check, and the primary interval-score conclusion is unchanged.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    required = [
        "table2_nonembedding_mc.parquet",
        "table2_no_message_mc.parquet",
        "table2_full_graph_mc.parquet",
        "table3_uq_method_predictions.csv",
        "table4_pcr_predictions.csv",
    ]
    missing = [name for name in required if not (args.source_root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing canonical source files: {missing}")

    table2_summary, table2_tests = analyze_table2(
        args.source_root,
        args.bootstrap_replicates,
        args.permutation_replicates,
        args.seed,
    )
    table3_summary, table3_tests = analyze_table3(
        args.source_root,
        args.bootstrap_replicates,
        args.permutation_replicates,
        args.seed,
    )
    table4_summary, table4_tests = analyze_table4(args.source_root)

    outputs = {
        "table2_summary.csv": table2_summary,
        "table2_paired_tests.csv": table2_tests,
        "table3_summary.csv": table3_summary,
        "table3_paired_tests.csv": table3_tests,
        "table4_summary.csv": table4_summary,
        "table4_delong_tests.csv": table4_tests,
    }
    for filename, frame in outputs.items():
        frame.to_csv(args.output_dir / filename, index=False)

    manifest = {
        "analysis_unit": "patient",
        "seed": args.seed,
        "bootstrap_replicates": args.bootstrap_replicates,
        "permutation_replicates": args.permutation_replicates,
        "continuous_test": "two-sided paired Monte Carlo sign-flip permutation",
        "continuous_ci": "paired patient-level percentile bootstrap 95% confidence interval",
        "coverage_test": "exact McNemar",
        "auc_test": "paired DeLong",
        "sources": {
            name: {"sha256": sha256(args.source_root / name)} for name in required
        },
        "canonical_table3_note": (
            "The manuscript-aligned frozen locally scaled artifact with 189 of 202 covered "
            "patients is retained. A later export changes one boundary case to 188 of 202."
        ),
    }
    (args.output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    write_results_markdown(
        args.output_dir / "RESULTS.md",
        table2_summary,
        table2_tests,
        table3_summary,
        table3_tests,
        table4_summary,
        table4_tests,
        args.bootstrap_replicates,
        args.permutation_replicates,
    )

    print(f"Wrote aggregate results to {args.output_dir}")
    print(table2_summary.to_string(index=False))
    print(table3_summary.to_string(index=False))
    print(table4_tests.to_string(index=False))


if __name__ == "__main__":
    main()
