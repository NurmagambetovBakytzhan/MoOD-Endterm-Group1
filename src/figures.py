"""Figures for the report and slides, drawn only from results/metrics.json.

    python src/figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

import config as C                # noqa: E402
from controller import multi_criteria_scores   # noqa: E402

# Fixed categorical order (validated palette): one colour per policy, never by rank
COL = {"static_baseline": "#257de0", "new_method_alone": "#f47230", "adaptive": "#00b894",
       "other": "#b5b5b5"}
LABEL = {"static_baseline": "Static baseline (RF)", "new_method_alone": "New NN alone",
         "adaptive": "Adaptive controller"}
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c8c8c8",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8})


def load():
    return json.loads((C.RESULTS / "metrics.json").read_text())


def fig_degradation(M):
    """Test macro F1 vs degradation rate, one panel per degradation kind."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    rates = [r * 100 for r in C.RATES]
    for ax, kind in zip(axes, C.KINDS):
        conds = [C.condition_name(kind, r) for r in C.RATES]
        # the other pool models, recessive grey (static = RF and the NN are drawn as policies)
        others = [m for m in C.POOL if m not in (M["static_model"], C.NEW_METHOD)]
        for m, ls in zip(others, ("--", ":")):
            ys = [M["test_sweep"][c][f"fixed_{m}"]["macro_f1"] for c in conds]
            ax.plot(rates, ys, color="#9a9a9a", lw=1.4, ls=ls, zorder=1, label=f"{m.upper()} fixed")
        for pol in ("static_baseline", "new_method_alone", "adaptive"):
            ys = [M["test_sweep"][c][pol]["macro_f1"] for c in conds]
            ax.plot(rates, ys, color=COL[pol], lw=2.2, marker="o", ms=7,
                    markeredgecolor="white", markeredgewidth=2, label=LABEL[pol], zorder=3)
        ax.set_title(f"{kind.capitalize()} feature values (test)", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("degraded cells (%)")
        ax.set_xticks(rates)
    axes[0].set_ylabel("macro F1")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=5, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(C.FIGURES / "test_f1_vs_degradation.png", dpi=180)
    plt.close(fig)


def fig_replay(M):
    """Acceptance replay: per-batch macro F1, degraded batches shaded, chosen model written above."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, kind in zip(axes, C.KINDS):
        rows = M["replay"][kind]["batches"]
        x = [r["batch"] for r in rows]
        ax.axvspan(3.5, 6.5, color="#f3f3f3", zorder=0)
        ax.text(5, 1.0, f"10% {kind}", ha="center", va="top", fontsize=8.5, color=INK2,
                transform=ax.get_xaxis_transform())
        for pol in ("static_baseline", "new_method_alone", "adaptive"):
            ax.plot(x, [r[pol]["macro_f1"] for r in rows], color=COL[pol], lw=2, marker="o", ms=7,
                    markeredgecolor="white", markeredgewidth=2, label=LABEL[pol], zorder=3)
        for r in rows:   # model chosen by the controller, written in a strip under the plot
            ax.text(r["batch"], 0.03, r["adaptive"]["model"].upper(), ha="center", fontsize=7.5,
                    color=INK2, transform=ax.get_xaxis_transform())
        ax.set_title(f"Replay clean → {kind} → clean ({M['replay'][kind]['adaptation_count']} switches)",
                     color=INK, fontsize=11, loc="left")
        ax.set_xlabel("test batch")
        ax.set_xticks(x)
    axes[0].set_ylabel("macro F1 per batch")
    lo = min(r[p]["macro_f1"] for k in C.KINDS for r in M["replay"][k]["batches"]
             for p in ("static_baseline", "new_method_alone", "adaptive"))
    axes[0].set_ylim(lo - 0.03, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, fontsize=9)
    fig.text(0.5, 0.085, "row under each panel: model used by the controller · labels are used only after each decision", ha="center",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(C.FIGURES / "replay_timeline.png", dpi=180)
    plt.close(fig)


def fig_scores(M):
    """S(m) per quality band with the chosen weights; the selected model is outlined."""
    w = (M["weights"]["a"], M["weights"]["b"], M["weights"]["c"])
    states = list(M["valA_table"].keys())
    S = np.array([[multi_criteria_scores(M["valA_table"][s], w)[m] for m in C.POOL] for s in states])
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.imshow(S, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i, s in enumerate(states):
        for j, m in enumerate(C.POOL):
            chosen = M["weights"]["selection_map"][s] == m
            ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if S[i, j] > 0.6 else INK, fontweight="bold" if chosen else "normal")
            if chosen:
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False,
                                           ec="#191919", lw=2))
    ax.set_xticks(range(len(C.POOL)), [m.upper() for m in C.POOL])
    ax.set_yticks(range(len(states)), states)
    ax.set_title(f"S(m) on val-A, a={w[0]}, b={w[1]}, c={w[2]} (box = selected)", fontsize=10,
                 loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "selection_scores.png", dpi=180)
    plt.close(fig)


def fig_latency(M):
    """Inference time per 1000 rows (clean test), fixed models and the controller."""
    sw = M["test_sweep"]["clean"]
    names = [m.upper() for m in C.POOL] + ["CONTROLLER"]
    vals = [sw[f"fixed_{m}"]["ms_per_1000"] for m in C.POOL] + [sw["adaptive"]["ms_per_1000"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bars = ax.barh(names, vals, color="#257de0", height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.0f} ms", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("ms per 1000 functions (clean test, CPU)")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Inference time", fontsize=11, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "inference_time.png", dpi=180)
    plt.close(fig)


def fig_grid(M):
    """Val-B objective for every weight triple (a, b); c = 1 - a - b."""
    g = M["weight_grid"]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    sc = ax.scatter([x["a"] for x in g], [x["b"] for x in g], c=[x["valB_mean_macro_f1"] for x in g],
                    cmap="Blues", s=120, edgecolors="white", linewidths=1.5)
    ax.scatter([M["weights"]["a"]], [M["weights"]["b"]], s=260, facecolors="none", edgecolors=INK, lw=2)
    fig.colorbar(sc, label="val-B mean macro F1")
    ax.set_xlabel("a (weight of F1)")
    ax.set_ylabel("b (weight of robustness R)")
    ax.set_title("Weight search on val-B (ring = chosen)", fontsize=10, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "weight_grid.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    M = load()
    for f in (fig_degradation, fig_replay, fig_scores, fig_latency, fig_grid):
        f(M)
        print("ok", f.__name__)
