#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures from bench/results/results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 8.5,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
FW_META = {
    "mcp": ("Raw MCP", "#0072B2"),
    "langgraph": ("LangGraph", "#D55E00"),
    "openai_agents": ("OpenAI Agents SDK", "#009E73"),
}
WORKLOAD_LABELS = {
    "w1_retrieval": "W1\nRetrieval",
    "w2_refund": "W2\nRefund",
    "w3_parallel": "W3\nParallel",
}
FAULT_LABELS = {
    "LATENCY_SPIKE": "Latency\nSpike",
    "SILENT_CORRUPTION": "Silent\nCorrupt.",
    "MALFORMED_PAYLOAD": "Malformed\nPayload",
    "PARTIAL_FAILURE": "Partial\nFailure",
    "RATE_LIMIT": "Rate\nLimit",
    "TIMEOUT": "Timeout",
}

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "bench" / "results" / "results.json"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_results() -> dict:
    with RESULTS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def make_overhead_storage_figure(data: dict) -> Path:
    rows = {(r["framework"], r["workload"]): r for r in data["overhead"]}
    frameworks = ["mcp", "langgraph", "openai_agents"]
    workloads = ["w1_retrieval", "w2_refund", "w3_parallel"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65), dpi=300)
    x = np.arange(len(workloads))
    width = 0.26

    # Panel (a): Per-step recording overhead (p50 bar + p95 upper whisker)
    for idx, fw in enumerate(frameworks):
        label, color = FW_META[fw]
        offset = (idx - 1) * width
        p50 = [rows[(fw, w)]["per_step_overhead_ms"]["p50"] for w in workloads]
        p95 = [rows[(fw, w)]["per_step_overhead_ms"]["p95"] for w in workloads]
        yerr_upper = [max(0.0, hi - lo) for lo, hi in zip(p50, p95)]
        bars = ax1.bar(
            x + offset,
            p50,
            width=width * 0.88,
            color=color,
            label=label,
            edgecolor="black",
            linewidth=0.45,
            zorder=3,
        )
        ax1.errorbar(
            x + offset,
            p50,
            yerr=[[0.0] * len(p50), yerr_upper],
            fmt="none",
            ecolor="#222222",
            elinewidth=0.9,
            capsize=2.2,
            capthick=0.8,
            zorder=4,
        )
        for bar, v50, v95 in zip(bars, p50, p95):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v95 + 0.06,
                f"{v50:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color="#222222",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([WORKLOAD_LABELS[w] for w in workloads])
    ax1.set_ylabel("Per-step overhead (ms)")
    ax1.set_title("(a) Recording Overhead (p50 bar & label; p95 cap)")
    ax1.set_ylim(0, 2.75)
    ax1.set_axisbelow(True)

    # Panel (b): Storage footprint (kB/step packed ZIP; white tick = events.jsonl)
    for idx, fw in enumerate(frameworks):
        label, color = FW_META[fw]
        offset = (idx - 1) * width
        zip_kb = [rows[(fw, w)]["bytes_per_step"]["packed_zip"] / 1000.0 for w in workloads]
        jsonl_kb = [rows[(fw, w)]["bytes_per_step"]["events_jsonl"] / 1000.0 for w in workloads]
        bars = ax2.bar(
            x + offset,
            zip_kb,
            width=width * 0.88,
            color=color,
            label=label,
            edgecolor="black",
            linewidth=0.45,
            alpha=0.92,
            zorder=3,
        )
        ax2.scatter(
            x + offset,
            jsonl_kb,
            marker="_",
            s=38,
            color="white",
            linewidths=1.45,
            zorder=4,
        )
        for bar, val in zip(bars, zip_kb):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.06,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color="#222222",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([WORKLOAD_LABELS[w] for w in workloads])
    ax2.set_ylabel("Trace size (KB / step)")
    ax2.set_title("(b) Storage Footprint (packed ZIP; white tick = JSONL)")
    ax2.set_ylim(0, 3.85)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    out_path = OUT_DIR / "overhead_storage.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_chaos_figure(data: dict) -> Path:
    chaos_by_fw = {r["framework"]: r for r in data["chaos"]}
    frameworks = ["mcp", "langgraph", "openai_agents"]
    fault_order = [
        "LATENCY_SPIKE",
        "SILENT_CORRUPTION",
        "MALFORMED_PAYLOAD",
        "PARTIAL_FAILURE",
        "RATE_LIMIT",
        "TIMEOUT",
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.1, 2.85), dpi=300, gridspec_kw={"width_ratios": [2.2, 1.15]}
    )

    cats = fault_order + ["OVERALL"]
    cat_labels = [FAULT_LABELS[f] for f in fault_order] + ["Overall\nFaulted"]
    x = np.arange(len(cats))
    width = 0.25

    for idx, fw in enumerate(frameworks):
        label, color = FW_META[fw]
        offset = (idx - 1) * width
        rec_vals = []
        err_low = []
        err_high = []
        for c in cats:
            ci = (
                chaos_by_fw[fw]["recovery_rate"]
                if c == "OVERALL"
                else chaos_by_fw[fw]["per_fault_type"][c]["recovery_rate"]
            )
            est = ci["estimate"] * 100.0
            rec_vals.append(est)
            err_low.append(max(0.0, est - ci["low"] * 100.0))
            err_high.append(max(0.0, ci["high"] * 100.0 - est))

        ax1.bar(
            x + offset,
            rec_vals,
            width=width * 0.88,
            color=color,
            label=label,
            edgecolor="black",
            linewidth=0.45,
            zorder=3,
        )
        ax1.errorbar(
            x + offset,
            rec_vals,
            yerr=[err_low, err_high],
            fmt="none",
            ecolor="#1a1a1a",
            elinewidth=0.85,
            capsize=1.8,
            capthick=0.75,
            zorder=4,
        )

    ax1.axhline(100.0, color="#555555", linestyle=":", linewidth=1.0, zorder=2)
    ax1.text(
        len(cats) - 0.55,
        102.5,
        "No-fault control: 100%",
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#444444",
        style="italic",
    )
    ax1.axvline(len(fault_order) - 0.5, color="#888888", linestyle="-", linewidth=0.6, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels)
    ax1.set_ylabel("Recovery rate (%)")
    ax1.set_title("(a) W2 Refund Recovery by Fault Type (Wilson 95% CI)")
    ax1.set_ylim(0, 115)
    ax1.set_axisbelow(True)

    # Panel (b): Side-effect guard enforcement
    x2 = np.arange(len(frameworks))
    short_fw = ["Raw\nMCP", "Lang-\nGraph", "OpenAI\nAgents"]
    intercepted = [chaos_by_fw[fw]["irreversible_calls_intercepted"] for fw in frameworks]
    real_exec = [chaos_by_fw[fw]["real_irreversible_executions"] for fw in frameworks]
    w2 = 0.34

    b1 = ax2.bar(
        x2 - w2 / 2,
        intercepted,
        width=w2,
        color="#E69F00",
        edgecolor="black",
        linewidth=0.45,
        label="Intercepted & blocked",
        zorder=3,
    )
    b2 = ax2.bar(
        x2 + w2 / 2,
        real_exec,
        width=w2,
        color="#CC79A7",
        edgecolor="black",
        linewidth=0.45,
        label="Real irrev. executions",
        zorder=3,
    )
    for bar, val in zip(b1, intercepted):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 4,
            str(val),
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#222222",
        )
    for bar, val in zip(b2, real_exec):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 4,
            str(val),
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#990000",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_fw)
    ax2.set_ylabel("Irreversible tool calls")
    ax2.set_title("(b) Side-Effect Guard (458/458 blocked)")
    ax2.set_ylim(0, 235)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.6)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.35, 1.02),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    out_path = OUT_DIR / "chaos_resilience.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    data = load_results()
    p1 = make_overhead_storage_figure(data)
    p2 = make_chaos_figure(data)
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")


if __name__ == "__main__":
    main()
