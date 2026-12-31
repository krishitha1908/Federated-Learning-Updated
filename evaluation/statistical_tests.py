"""
evaluation/statistical_tests.py
==================================
Workstream 4, Task [2.4] — Statistical rigor.

Implements:
  • run_multi_seed()   — train a model N times with different seeds,
                         return mean ± std of each metric
  • wilcoxon_test()    — Wilcoxon signed-rank test between two models
                         across test scenarios
  • bootstrap_ci()     — Bootstrap 95% confidence interval for a metric

All functions return plain dicts that are JSON-serialisable.

Public API
----------
  run_multi_seed(model_factory, train_fn, eval_fn, train_samples,
                 test_samples, seeds, metric_keys)
      → {"mean": {m: float}, "std": {m: float}, "per_seed": [{...}]}

  wilcoxon_test(scores_a, scores_b, metric)
      → {"statistic": float, "p_value": float, "significant": bool,
         "mean_a": float, "mean_b": float}

  bootstrap_ci(scores, metric, n_boot, ci)
      → {"mean": float, "ci_low": float, "ci_high": float}
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-seed evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_multi_seed(
    model_factory:   Callable,
    train_fn:        Callable,
    eval_fn:         Callable,
    train_samples:   List[Dict],
    test_samples:    List[Dict],
    seeds:           List[int] = None,
    metric_keys:     List[str] = None,
) -> Dict:
    """
    Train and evaluate a model multiple times with different random seeds.

    Parameters
    ----------
    model_factory   : callable() → new untrained model
    train_fn        : callable(model, samples) → trains in-place
    eval_fn         : callable(model, samples) → returns metrics dict
    train_samples   : training snapshot list
    test_samples    : test snapshot list
    seeds           : list of integer seeds (default [42, 0, 1, 2, 3])
    metric_keys     : metrics to track (default ["accuracy","precision",
                      "recall","f1","fp_rate"])

    Returns
    -------
    {
      "mean":     {metric: float},
      "std":      {metric: float},
      "per_seed": [{seed: int, metrics: dict}],
      "n_seeds":  int,
    }
    """
    import torch

    if seeds is None:
        seeds = [42, 0, 1, 2, 3]
    if metric_keys is None:
        metric_keys = ["accuracy", "precision", "recall", "f1", "fp_rate"]

    per_seed: List[Dict] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = model_factory()
        try:
            train_fn(model, train_samples)
            m = eval_fn(model, test_samples)
        except Exception as exc:
            log.warning("Seed %d failed: %s", seed, exc)
            m = {k: 0.0 for k in metric_keys}

        per_seed.append({"seed": seed, "metrics": m})
        log.info(
            "  seed=%d  F1=%.4f  prec=%.4f  rec=%.4f",
            seed,
            m.get("f1", 0.0),
            m.get("precision", 0.0),
            m.get("recall", 0.0),
        )

    # Aggregate
    mean_d: Dict[str, float] = {}
    std_d:  Dict[str, float] = {}

    for key in metric_keys:
        vals = [
            float(r["metrics"].get(key, 0.0))
            for r in per_seed
            if isinstance(r["metrics"].get(key), (int, float))
        ]
        if vals:
            mean_d[key] = round(float(np.mean(vals)), 4)
            std_d[key]  = round(float(np.std(vals)),  4)
        else:
            mean_d[key] = 0.0
            std_d[key]  = 0.0

    return {
        "mean":     mean_d,
        "std":      std_d,
        "per_seed": per_seed,
        "n_seeds":  len(seeds),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Wilcoxon signed-rank test
# ─────────────────────────────────────────────────────────────────────────────

def wilcoxon_test(
    scores_a:   List[float],
    scores_b:   List[float],
    metric:     str = "f1",
    alpha:      float = 0.05,
) -> Dict:
    """
    Wilcoxon signed-rank test comparing two models across N test scenarios.

    scores_a[i] and scores_b[i] must be paired (same scenario / seed).
    H0: the median difference is zero.

    Parameters
    ----------
    scores_a : list of metric values for model A
    scores_b : list of metric values for model B
    metric   : name of the metric being compared (for labelling only)
    alpha    : significance level (default 0.05)

    Returns
    -------
    {
      "metric":      str,
      "statistic":   float,
      "p_value":     float,
      "significant": bool  (p_value < alpha),
      "mean_a":      float,
      "mean_b":      float,
      "n_pairs":     int,
    }
    """
    try:
        from scipy.stats import wilcoxon as scipy_wilcoxon
    except ImportError:
        log.warning("scipy not available — returning approximate Wilcoxon result")
        return _approx_wilcoxon(scores_a, scores_b, metric, alpha)

    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)

    if len(a) != len(b):
        raise ValueError(
            f"wilcoxon_test: len(scores_a)={len(a)} != len(scores_b)={len(b)}"
        )

    if len(a) < 2:
        log.warning("wilcoxon_test: fewer than 2 pairs — test not meaningful")
        return {
            "metric":      metric,
            "statistic":   float("nan"),
            "p_value":     1.0,
            "significant": False,
            "mean_a":      float(a.mean()) if len(a) else 0.0,
            "mean_b":      float(b.mean()) if len(b) else 0.0,
            "n_pairs":     len(a),
            "note":        "insufficient pairs",
        }

    # If all differences are zero, test is degenerate
    diffs = a - b
    if np.all(diffs == 0):
        return {
            "metric":      metric,
            "statistic":   0.0,
            "p_value":     1.0,
            "significant": False,
            "mean_a":      float(a.mean()),
            "mean_b":      float(b.mean()),
            "n_pairs":     len(a),
            "note":        "all differences are zero",
        }

    try:
        stat, p = scipy_wilcoxon(a, b, alternative="two-sided",
                                  zero_method="wilcox")
    except Exception as exc:
        log.warning("Wilcoxon test failed: %s", exc)
        stat, p = float("nan"), 1.0

    return {
        "metric":      metric,
        "statistic":   round(float(stat), 4),
        "p_value":     round(float(p),    6),
        "significant": bool(p < alpha),
        "mean_a":      round(float(a.mean()), 4),
        "mean_b":      round(float(b.mean()), 4),
        "n_pairs":     int(len(a)),
    }


def _approx_wilcoxon(scores_a, scores_b, metric, alpha) -> Dict:
    """Fallback when scipy is not available — returns sign test."""
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    n_better = int((a > b).sum())
    n_pairs  = len(a)
    # Approximate p-value via sign test binomial
    from math import comb
    p = sum(comb(n_pairs, k) * (0.5 ** n_pairs) for k in range(n_better, n_pairs + 1))
    p = min(2 * p, 1.0)
    return {
        "metric": metric, "statistic": float(n_better),
        "p_value": round(p, 6), "significant": bool(p < alpha),
        "mean_a": round(float(a.mean()), 4), "mean_b": round(float(b.mean()), 4),
        "n_pairs": n_pairs, "note": "sign test (scipy unavailable)",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap confidence interval
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(
    scores:  List[float],
    metric:  str   = "f1",
    n_boot:  int   = 2000,
    ci:      float = 0.95,
    seed:    int   = 42,
) -> Dict:
    """
    Non-parametric bootstrap 95% confidence interval for a list of scores.

    Parameters
    ----------
    scores : list of per-scenario / per-seed metric values
    metric : name of the metric (for labelling only)
    n_boot : number of bootstrap resamples (default 2000)
    ci     : confidence level (default 0.95)
    seed   : random seed

    Returns
    -------
    {
      "metric":   str,
      "mean":     float,
      "ci_low":   float,
      "ci_high":  float,
      "ci_level": float,
      "n_boot":   int,
      "n_samples": int,
    }
    """
    rng = np.random.default_rng(seed)
    arr = np.array(scores, dtype=float)

    if len(arr) == 0:
        return {"metric": metric, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "ci_level": ci, "n_boot": n_boot, "n_samples": 0}

    boot_means = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_boot)
    ])

    alpha    = (1 - ci) / 2
    ci_low   = float(np.percentile(boot_means, 100 * alpha))
    ci_high  = float(np.percentile(boot_means, 100 * (1 - alpha)))
    mean_val = float(arr.mean())

    return {
        "metric":    metric,
        "mean":      round(mean_val, 4),
        "ci_low":    round(ci_low,   4),
        "ci_high":   round(ci_high,  4),
        "ci_level":  ci,
        "n_boot":    n_boot,
        "n_samples": int(len(arr)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Format helpers for paper printing
# ─────────────────────────────────────────────────────────────────────────────

def format_mean_std(mean_std_dict: Dict, metric: str = "f1") -> str:
    """Format as 'mean ± std' string for paper tables."""
    m = mean_std_dict.get("mean", {}).get(metric, 0.0)
    s = mean_std_dict.get("std",  {}).get(metric, 0.0)
    return f"{m:.4f} ± {s:.4f}"


def format_ci(ci_dict: Dict) -> str:
    """Format bootstrap CI as '[low, high]' string."""
    return f"{ci_dict['mean']:.4f} [{ci_dict['ci_low']:.4f}, {ci_dict['ci_high']:.4f}]"
