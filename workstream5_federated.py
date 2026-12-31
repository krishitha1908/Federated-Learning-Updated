"""
workstream5_federated.py
==========================
Workstream 5 — Federated Learning and Privacy

Orchestrates all WS5 tasks:

  [5.1] One client per operator network, horizontal FL with HeteroGNN
  [5.2] Non-IID setup: local-only vs FedAvg comparison (shows FL helps)
  [5.3] FL algorithm grid: FedAvg / FedProx(0.01) / FedProx(0.1) / SCAFFOLD
        with 100 rounds, local_epochs=1 and 5; F1-vs-round curves
  [5.4] DP sweep: ε ∈ {1, 2, 4, 8, ∞} — F1 vs ε curve
  [5.5] Threat model documentation + communication cost per algorithm

Outputs
-------
  figures/ws5_fl_f1_vs_round.png       — F1 vs round for all algorithms
  figures/ws5_dp_privacy_utility.png   — F1 vs ε (privacy-utility curve)
  figures/ws5_local_vs_federated.png   — per-client local vs FL bar chart
  figures/ws5_comm_cost.png            — communication cost comparison
  results/ws5_federated_<ts>.json      — full results

Usage
-----
    python workstream5_federated.py
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOT_OK = True
except ImportError:
    PLOT_OK = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

ROOT_DIR    = Path(__file__).parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Data loading + splits (shared with WS3/4)
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    from graph.graph_pipeline import load_all_datasets
    from graph.topology import NODE_ORDER
    from evaluation.snapshot_split import build_scenario_splits

    _, per_dataset = load_all_datasets()
    splits = build_scenario_splits(
        per_dataset, node_order=NODE_ORDER,
        window_size="30s", window_len=5,
        train_frac=0.70, val_frac=0.15, random_state=42,
    )
    return per_dataset, splits, NODE_ORDER


# ══════════════════════════════════════════════════════════════════════════════
# [5.1] Build FL clients
# ══════════════════════════════════════════════════════════════════════════════

def build_clients(per_dataset: Dict, splits: Dict, node_order: List[str]) -> Dict:
    log.info("=" * 60)
    log.info("[5.1] Building FL clients (one per operator)")
    log.info("=" * 60)

    from federated.fl_clients import FLClientConfig, build_fl_clients

    feature_dim = splits["feature_dim"]
    cfg = FLClientConfig(
        local_epochs=5, local_lr=1e-3,
        model_type="hetero", hidden_dim=32, num_layers=2,
        apply_dp=False,
    )
    clients = build_fl_clients(per_dataset, feature_dim, node_order, cfg)

    log.info("  Built %d clients:", len(clients))
    for c in clients:
        log.info("    '%s': %d samples", c.client_id, len(c.gnn_samples))

    # Global test set = test split from WS3/4 splits
    test_samples = splits["gnn"]["test"] or splits["gnn"]["val"]

    return {
        "clients":      clients,
        "feature_dim":  feature_dim,
        "test_samples": test_samples,
        "client_summary": {
            c.client_id: {"n_samples": len(c.gnn_samples)} for c in clients
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# [5.2] Local vs federated comparison (non-IID)
# ══════════════════════════════════════════════════════════════════════════════

def run_noniid_comparison(clients: List, test_samples: List[Dict]) -> Dict:
    log.info("=" * 60)
    log.info("[5.2] Non-IID: local-only vs FedAvg comparison")
    log.info("=" * 60)

    from federated.noniid_setup import compare_local_vs_federated
    from federated.fl_algorithms import FLConfig, run_fl

    def _fl_runner(c, n_rounds):
        cfg = FLConfig(num_rounds=n_rounds, clients_per_round=min(3, len(c)),
                       local_epochs=5, local_lr=1e-3, apply_dp=False)
        return run_fl(c, "fedavg", cfg, test_samples=test_samples)

    result = compare_local_vs_federated(
        clients, test_samples, _fl_runner, n_fl_rounds=20
    )

    log.info("  Avg local F1:  %.4f", result["avg_local_f1"])
    log.info("  Avg fed   F1:  %.4f", result["avg_fed_f1"])
    log.info("  FL helps:      %s", result["fl_helps"])
    for cid, imp in result["improvement"].items():
        log.info("    '%s' improvement: %+.4f", cid, imp)

    return result


# ══════════════════════════════════════════════════════════════════════════════
# [5.3] FL algorithm grid
# ══════════════════════════════════════════════════════════════════════════════

def run_fl_grid(clients: List, test_samples: List[Dict]) -> Dict:
    log.info("=" * 60)
    log.info("[5.3] FL algorithm grid")
    log.info("=" * 60)

    import copy
    from federated.fl_algorithms import FLConfig, run_fl

    # Grid: algorithm × local_epochs
    grid = [
        ("fedavg",   1,    None),
        ("fedavg",   5,    None),
        ("fedprox",  5,    0.01),
        ("fedprox",  5,    0.1),
        ("scaffold", 5,    None),
    ]

    n_rounds = 50   # reduced for speed; 100 on full dataset
    n_clients = min(3, len(clients))

    grid_results: Dict[str, Dict] = {}

    for algo, epochs, mu in grid:
        label = f"{algo}_E{epochs}" + (f"_mu{mu}" if mu else "")
        log.info("  Running %s …", label)

        fresh = copy.deepcopy(clients)
        # Reset models
        for c in fresh:
            c.model = c._build_model()
            c.config.local_epochs = epochs

        cfg = FLConfig(
            num_rounds=n_rounds,
            clients_per_round=n_clients,
            local_epochs=epochs,
            local_lr=1e-3,
            apply_dp=False,
            eval_every=5,
            target_f1=0.85,
            mu=mu or 0.01,
        )
        result = run_fl(fresh, algo, cfg, test_samples=test_samples, mu=mu)
        grid_results[label] = {
            "algorithm":         result["algorithm"],
            "local_epochs":      epochs,
            "history":           result["history"],
            "comm_cost_bytes":   result["comm_cost_bytes"],
            "rounds_to_target":  result["rounds_to_target"],
        }
        # Final test F1
        final_f1 = 0.0
        for entry in reversed(result["history"]):
            if "test_f1" in entry:
                final_f1 = entry["test_f1"]
                break
        grid_results[label]["final_test_f1"] = round(final_f1, 4)
        log.info("  %s: final_test_F1=%.4f  bytes=%.1f KB  rounds_to_target=%s",
                 label, final_f1,
                 result["comm_cost_bytes"] / 1024,
                 result["rounds_to_target"])

    return grid_results


# ══════════════════════════════════════════════════════════════════════════════
# [5.4] DP sweep
# ══════════════════════════════════════════════════════════════════════════════

def run_dp_sweep(clients: List, test_samples: List[Dict]) -> Dict:
    log.info("=" * 60)
    log.info("[5.4] Differential privacy sweep")
    log.info("=" * 60)

    import copy
    from federated.fl_algorithms import FLConfig, run_dp_sweep as _sweep

    base_cfg = FLConfig(
        num_rounds=30,
        clients_per_round=min(3, len(clients)),
        local_epochs=5,
        local_lr=1e-3,
        eval_every=5,
        target_f1=0.85,
    )

    # Clients need to be deep-copied per sweep step inside run_dp_sweep
    # Pass them as fresh each time — run_dp_sweep does deepcopy internally
    fresh = copy.deepcopy(clients)
    for c in fresh:
        c.model = c._build_model()

    epsilon_values = [1.0, 2.0, 4.0, 8.0, float("inf")]
    result = _sweep(fresh, test_samples, epsilon_values, base_cfg, n_rounds=30)

    log.info("  DP sweep results:")
    for label, r in result.items():
        log.info("    ε=%-15s  F1=%.4f  noise_mult=%.4f",
                 label, r["f1"], r["noise_multiplier"])

    return result


# ══════════════════════════════════════════════════════════════════════════════
# [5.5] Threat model + communication cost
# ══════════════════════════════════════════════════════════════════════════════

def run_threat_and_comm(clients: List, test_samples: List[Dict]) -> Dict:
    log.info("=" * 60)
    log.info("[5.5] Threat model + communication cost")
    log.info("=" * 60)

    import copy
    from federated.threat_model import (
        get_threat_model, measure_comm_cost, compute_privacy_budget
    )
    from federated.fl_algorithms import FLConfig, run_fl

    threat_model = get_threat_model()

    # Measure comm cost for FedAvg (reference algorithm)
    def _fedavg_runner(c, test_s):
        fresh_c = copy.deepcopy(c)
        for cl in fresh_c:
            cl.model = cl._build_model()
        cfg = FLConfig(num_rounds=20, clients_per_round=min(3, len(fresh_c)),
                       local_epochs=5, apply_dp=False, eval_every=5)
        return run_fl(fresh_c, "fedavg", cfg, test_samples=test_s)

    comm_summary = measure_comm_cost(
        copy.deepcopy(clients),
        lambda c, t: _fedavg_runner(c, t),
        test_samples=test_samples,
        target_f1=0.85,
    )

    # Privacy budget for reference ε=4, 50 rounds
    privacy_budget = compute_privacy_budget(
        epsilon=4.0,
        delta=1e-5,
        n_rounds=50,
        n_clients=len(clients),
    )
    log.info("  Privacy budget (ε=4, 50 rounds): %s", privacy_budget)
    log.info("  Comm cost: %.2f MB total, %d rounds",
             comm_summary["total_mb"], comm_summary["rounds_trained"])

    return {
        "threat_model":    threat_model,
        "comm_summary":    comm_summary,
        "privacy_budget":  privacy_budget,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Figure generation
# ══════════════════════════════════════════════════════════════════════════════

def plot_fl_curves(grid_results: Dict) -> None:
    if not PLOT_OK or not grid_results:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(grid_results)))

    for (label, data), col in zip(grid_results.items(), colors):
        history = data.get("history", [])
        rounds  = [h["round"] for h in history if "test_f1" in h]
        f1s     = [h["test_f1"] for h in history if "test_f1" in h]
        if rounds:
            ax.plot(rounds, f1s, marker="o", markersize=4,
                    label=label, color=col, linewidth=1.8)

    ax.set_xlabel("Round", fontsize=11)
    ax.set_ylabel("F1 Score (global test)", fontsize=11)
    ax.set_title("WS5 [5.3] — FL Algorithm Comparison: F1 vs Round",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=2)
    ax.set_axisbelow(True); ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ws5_fl_f1_vs_round.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: ws5_fl_f1_vs_round.png")


def plot_dp_curve(dp_results: Dict) -> None:
    if not PLOT_OK or not dp_results:
        return

    # Sort by epsilon (inf last)
    sorted_items = sorted(dp_results.items(),
                          key=lambda x: (x[1]["epsilon"] == float("inf"),
                                         x[1]["epsilon"]))
    labels   = [k for k, _ in sorted_items]
    epsilons = [v["epsilon"] for _, v in sorted_items]
    f1s      = [v["f1"]     for _, v in sorted_items]
    # x-axis labels: replace inf with "No DP"
    x_labels = [f"ε={e:.0f}" if e != float("inf") else "No DP" for e in epsilons]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(len(x_labels)), f1s, marker="o", linewidth=2.5,
            color="#e74c3c", markersize=10)
    for i, (xl, f) in enumerate(zip(x_labels, f1s)):
        ax.annotate(f"{f:.3f}", (i, f), textcoords="offset points",
                    xytext=(5, 5), fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_xlabel("Privacy budget ε (larger = less private)", fontsize=11)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("WS5 [5.4] — Privacy-Utility Tradeoff: F1 vs ε",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_axisbelow(True); ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ws5_dp_privacy_utility.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: ws5_dp_privacy_utility.png")


def plot_local_vs_federated(noniid_result: Dict) -> None:
    if not PLOT_OK or not noniid_result:
        return
    local_d = noniid_result.get("local", {})
    fed_d   = noniid_result.get("federated", {})
    if not local_d:
        return

    client_ids = list(local_d.keys())
    local_f1s  = [local_d[c].get("f1", 0.0) for c in client_ids]
    fed_f1s    = [fed_d.get(c, {}).get("f1", 0.0) for c in client_ids]

    x = np.arange(len(client_ids))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.5))
    b1 = ax.bar(x - width/2, local_f1s, width, label="Local only",
                color="#e67e22", edgecolor="white")
    b2 = ax.bar(x + width/2, fed_f1s,   width, label="FedAvg (federated)",
                color="#2ecc71", edgecolor="white")
    for bar, v in zip(list(b1) + list(b2), local_f1s + fed_f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in client_ids], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("WS5 [5.2] — Local-only vs Federated F1 per Client\n(Non-IID: each client owns different fault types)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_axisbelow(True); ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ws5_local_vs_federated.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: ws5_local_vs_federated.png")


def plot_comm_cost(grid_results: Dict) -> None:
    if not PLOT_OK or not grid_results:
        return
    names = list(grid_results.keys())
    bytes_mb = [grid_results[n]["comm_cost_bytes"] / 1e6 for n in names]
    final_f1 = [grid_results[n]["final_test_f1"]   for n in names]

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(names)))
    bars = ax1.bar(names, bytes_mb, color=colors, edgecolor="white")
    for bar, v in zip(bars, bytes_mb):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f"{v:.2f}MB", ha="center", va="bottom", fontsize=8)
    ax1.set_ylabel("Total upload (MB)", fontsize=11, color="#2c3e50")
    ax1.set_title("WS5 [5.5] — Communication Cost per FL Algorithm",
                  fontsize=11, fontweight="bold")
    ax1.tick_params(axis="x", rotation=20)

    ax2 = ax1.twinx()
    ax2.plot(names, final_f1, marker="D", color="#e74c3c",
             linewidth=2, markersize=8, label="Final F1")
    ax2.set_ylabel("Final F1 Score", fontsize=11, color="#e74c3c")
    ax2.set_ylim(0, 1.1)
    ax2.legend(loc="upper right", fontsize=9)

    ax1.spines[["top"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ws5_comm_cost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: ws5_comm_cost.png")


# ══════════════════════════════════════════════════════════════════════════════
# Paper summary
# ══════════════════════════════════════════════════════════════════════════════

def print_ws5_summary(all_results: Dict) -> None:
    sep = "=" * 80
    print(f"\n{sep}")
    print("WORKSTREAM 5 — FEDERATED LEARNING AND PRIVACY")
    print(sep)

    # [5.2] Non-IID
    nii = all_results.get("noniid_comparison", {})
    if nii:
        print(f"\n[5.2] Non-IID local vs federated (HeteroGNN):")
        print(f"  Avg local F1:  {nii.get('avg_local_f1', 0):.4f}")
        print(f"  Avg fed   F1:  {nii.get('avg_fed_f1',   0):.4f}")
        print(f"  FL helps:      {nii.get('fl_helps', False)}")
        for cid, imp in nii.get("improvement", {}).items():
            arrow = "↑" if imp > 0 else ("↓" if imp < 0 else "→")
            print(f"  {cid:<22}  {arrow} {imp:+.4f}")

    # [5.3] Grid
    grid = all_results.get("fl_grid", {})
    if grid:
        print(f"\n[5.3] FL algorithm grid (final test F1 after {50} rounds):")
        print(f"  {'Algorithm':<28} {'F1':>7} {'MB':>8} {'Rds→F1≥0.85':>14}")
        print("  " + "-" * 60)
        for label, d in grid.items():
            rtt = d.get("rounds_to_target", -1)
            rtt_str = str(rtt) if rtt > 0 else "not reached"
            print(f"  {label:<28} "
                  f"{d.get('final_test_f1', 0):.4f}  "
                  f"{d.get('comm_cost_bytes', 0)/1e6:>7.2f}  "
                  f"{rtt_str:>14}")

    # [5.4] DP
    dp = all_results.get("dp_sweep", {})
    if dp:
        print(f"\n[5.4] Differential privacy sweep (FedAvg, 30 rounds):")
        for label, r in sorted(dp.items(),
                                key=lambda x: (x[1]["epsilon"] == float("inf"), x[1]["epsilon"])):
            eps_str = f"∞ (no DP)" if r["epsilon"] == float("inf") else f"{r['epsilon']:.0f}"
            print(f"  ε={eps_str:<12}  F1={r['f1']:.4f}  noise_σ={r['noise_multiplier']:.4f}")

    # [5.5] Comm
    tc = all_results.get("threat_comm", {})
    if tc:
        cs = tc.get("comm_summary", {})
        pb = tc.get("privacy_budget", {})
        print(f"\n[5.5] Communication cost (FedAvg, 20 rounds):")
        print(f"  Model size:        {cs.get('model_size_kb', 0):.1f} KB")
        print(f"  Total upload:      {cs.get('total_mb', 0):.3f} MB")
        print(f"  Avg per round:     {cs.get('avg_bytes_per_round', 0):.0f} bytes")
        print(f"  Rounds to F1≥0.85: {cs.get('rounds_to_target_f1', -1)}")
        print(f"\n  Privacy budget (ε=4, 50 rounds, basic composition):")
        print(f"  ε_total (basic):   {pb.get('epsilon_total_basic', '?')}")
        print(f"  δ_total:           {pb.get('delta_total', '?'):.2e}")

    print(f"\nFigures → figures/ws5_*.png")
    print(f"Results → results/ws5_federated_*.json")
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# Results save
# ══════════════════════════════════════════════════════════════════════════════

def save_results(results: Dict) -> Path:
    def _serial(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        if isinstance(obj, float) and (obj == float("inf") or obj != obj):
            return "inf"
        raise TypeError(f"Not serialisable: {type(obj)}")

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"ws5_federated_{ts}.json"
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2, default=_serial)
    log.info("Results saved → %s", path)
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def run_ws5() -> Dict:
    per_dataset, splits, node_order = load_data()

    # [5.1]
    client_data = build_clients(per_dataset, splits, node_order)
    clients      = client_data["clients"]
    test_samples = client_data["test_samples"]

    if not clients:
        log.error("No FL clients built — check telemetry data.")
        return {}

    all_results = {
        "workstream": "WS5",
        "timestamp":  datetime.now().isoformat(),
        "client_summary": client_data["client_summary"],
    }

    # [5.2]
    all_results["noniid_comparison"] = run_noniid_comparison(clients, test_samples)

    # [5.3]
    import copy
    fresh_clients = copy.deepcopy(clients)
    for c in fresh_clients:
        c.model = c._build_model()
    all_results["fl_grid"] = run_fl_grid(fresh_clients, test_samples)

    # [5.4]
    fresh2 = copy.deepcopy(clients)
    for c in fresh2:
        c.model = c._build_model()
    all_results["dp_sweep"] = run_dp_sweep(fresh2, test_samples)

    # [5.5]
    fresh3 = copy.deepcopy(clients)
    for c in fresh3:
        c.model = c._build_model()
    all_results["threat_comm"] = run_threat_and_comm(fresh3, test_samples)

    # Figures
    plot_fl_curves(all_results["fl_grid"])
    plot_dp_curve(all_results["dp_sweep"])
    plot_local_vs_federated(all_results["noniid_comparison"])
    plot_comm_cost(all_results["fl_grid"])

    # Summary + save
    print_ws5_summary(all_results)
    save_results(all_results)

    return all_results


if __name__ == "__main__":
    run_ws5()
