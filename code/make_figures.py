#!/usr/bin/env python3
"""
make_figures.py -- the figures of the paper as PDF, from the result files in results/analysis.

  python code/make_figures.py            # -> results/figures/*.pdf

Run after make_tables.py (which writes errors_hard_run1.csv and usage_cost_run1.csv). Needs matplotlib and numpy only.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "results" / "analysis"
OUT = ROOT / "results" / "figures"
WIDTH = 6.30
MODELS = ["gpt-6.2-sol", "gemini-4-hydrogen", "claude-haiku-5-5", "deepseek-v4.1-flash", "llama-3.3-70b"]
SHORT = dict(zip(MODELS, ("GPT-6.2 Sol", "Gemini 4 H.", "Claude H. 5.5", "DeepSeek V4.1", "Llama 3.3 70B")))
WRAP = dict(zip(MODELS, ("GPT-6.2\nSol", "Gemini 4\nHydrogen", "Claude Haiku\n5.5", "DeepSeek V4.1\nFlash",
                         "Llama 3.3\n70B")))
PROTOCOLS = ["zero_shot", "few_shot", "few_shot_cc"]
PAIR = ["zero_shot", "few_shot_cc"]
LABEL = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "few_shot_cc": "Few-shot + CC"}
COLORS = {"zero_shot": "#0072B2", "few_shot": "#6B6B6B", "few_shot_cc": "#D55E00"}
MARKERS = {"zero_shot": "o", "few_shot": "^", "few_shot_cc": "s"}
STYLES = {"zero_shot": "--", "few_shot": ":", "few_shot_cc": "-"}
MODEL_COLORS = dict(zip(MODELS, ("#0072B2", "#009E73", "#D55E00", "#CC79A7", "#333333")))
EFFORT_ORDER = {"low": 0, "medium": 1, "high": 2, "xhigh": 3, "max": 3}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 9, "axes.titleweight": "semibold",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
        "grid.color": "#E5E5E5", "grid.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "lines.linewidth": 1.15, "lines.markersize": 4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "text.usetex": False,
        "axes.unicode_minus": False, "hatch.linewidth": 0.4,
        "svg.hashsalt": "finrule", "pdf.compression": 6,
    })


def rows(name):
    with open(AN / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def legend(fig, protocols=PAIR, y=0.99):
    handles = [Line2D([], [], color=COLORS[p], marker=MARKERS[p], linestyle=STYLES[p], label=LABEL[p]) for p in protocols]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), frameon=False, ncol=len(protocols),
               handlelength=2, columnspacing=1.5)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis)


def line(ax, x, y, protocol):
    ax.plot(x, y, color=COLORS[protocol], marker=MARKERS[protocol], linestyle=STYLES[protocol])


def point(ax, value, location, protocol, ci=None, color=None):
    err = None if ci is None else [[value - ci[0]], [ci[1] - value]]
    ax.errorbar(value, location, xerr=err, fmt=MARKERS[protocol], color=color or COLORS[protocol], markersize=4,
                capsize=2, elinewidth=1, linewidth=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def main_performance():
    est = {(r["model"], r["task"], r["protocol"], r["metric"]): r for r in rows("estimates_run1.csv")}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.15), sharey=True)
    fig.subplots_adjust(left=.205, right=.975, bottom=.17, top=.76, wspace=.18)
    panels = [("easy", "bacc", "(a) Easy", "Balanced accuracy", (.84, 1.012), [.85, .90, .95, 1], False),
              ("medium", "macro_f1", "(b) Medium", "Macro-F1", (.45, 1.025), [.5, .7, .9, 1], False),
              ("hard", "joint_exact", "(c) Hard", "Joint exact", (.12, 1.015), [.2, .4, .6, .8, 1], True)]
    for ax, (task, metric, title, xlabel, limits, ticks, show_ci) in zip(axes, panels):
        for mi, m in enumerate(MODELS):
            for pi, p in enumerate(PROTOCOLS):
                r = est[(m, task, p, metric)]
                v = float(r["value"])
                point(ax, v, mi + (pi - 1) * .21, p, (float(r["lo"]), float(r["hi"])) if show_ci else None)
        ax.set(title=title, xlabel=xlabel, xlim=limits, xticks=ticks)
        ax.set_yticks(range(len(MODELS)), [SHORT[m] for m in MODELS])
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(4.5, -.5)
    legend(fig, PROTOCOLS, y=.995)
    fig.text(.5, .85, "Task-specific horizontal scales", ha="center", fontsize=8, color="#555555")
    save(fig, "main_performance")


def by_violations():
    d = {(r["model"], r["protocol"], int(r["k"])): float(r["joint_exact"]) for r in rows("slices_by_k_run1.csv")}
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.65), sharey=True)
    fig.subplots_adjust(left=.095, right=.985, bottom=.23, top=.70, wspace=.22)
    for ax, m in zip(axes, MODELS):
        for p in PAIR:
            line(ax, range(4), [d[(m, p, k)] for k in range(4)], p)
        ax.set(title=WRAP[m], xticks=range(4), xlim=(-.2, 3.2), ylim=(0, 1.025), yticks=[0, .25, .5, .75, 1])
        grid(ax)
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("Hard joint exact")
    fig.supxlabel("Violations per table (k)", y=.035, fontsize=8)
    legend(fig, y=.995)
    save(fig, "by_violations")


def errors():
    d = {(r["model"], r["protocol"]): r for r in rows("errors_hard_run1.csv")}
    cats = ["correct", "false alarm", "extra rule", "missed rule", "mixed", "wrong rows", "invalid"]
    colors = ["#D9D9D9", "#56B4E9", "#E69F00", "#0072B2", "#CC79A7", "#009E73", "#333333"]
    hatches = ["", "//", "", "..", "\\\\", "", "xx"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    fig.subplots_adjust(left=.295, right=.98, bottom=.16, top=.75)
    labels, positions = [], []
    for mi, m in enumerate(MODELS):
        for pi, p in enumerate(PAIR):
            r = d[(m, p)]
            y = mi * 2.6 + pi
            left = 0.0
            for ci, c in enumerate(cats):
                v = round(100 * int(r[c]) / int(r["n"]), 1)
                ax.barh(y, v, left=left, height=.76, color=colors[ci], edgecolor="white", linewidth=.35, hatch=hatches[ci])
                if ci == 0:
                    ax.text(v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=8)
                left += v
            labels.append(f"{SHORT[m]}  {'ZS' if pi == 0 else 'CC'}")
            positions.append(y)
    ax.set(yticks=positions, yticklabels=labels, xlim=(0, 100.4), xticks=[0, 25, 50, 75, 100], xlabel="Hard tables (%)")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=3)
    grid(ax, "x")
    handles = [Patch(facecolor=c, edgecolor="#888888", linewidth=.3, hatch=h, label=lab.capitalize())
               for c, h, lab in zip(colors, hatches, cats)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=4, frameon=False,
               columnspacing=.9, handlelength=1.4)
    fig.text(.64, .785, "ZS = Zero-shot; CC = Few-shot + CC", ha="center", fontsize=8)
    save(fig, "errors")


def effort_levels():
    out = {}
    for r in rows("ablation_effort_run1.csv"):
        out.setdefault((r["base"], r["protocol"]), []).append(r)
    for k in out:
        out[k].sort(key=lambda r: EFFORT_ORDER[r["effort"]])
    return out


def ticklabels(levels):
    return [r["effort"] + ("*" if r["model"] == r["base"] else "") for r in levels]


def effort_main():
    lv = effort_levels()
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.30), sharey=True)
    fig.subplots_adjust(left=.095, right=.985, bottom=.30, top=.69, wspace=.27)
    for ax, m in zip(axes, MODELS[:4]):
        for p in PAIR:
            line(ax, range(len(lv[(m, p)])), [float(r["joint_exact"]) for r in lv[(m, p)]], p)
        n = len(lv[(m, PAIR[0])])
        ax.set(title=WRAP[m], xlim=(-.2, n - .8), ylim=(.70, .97), yticks=[.70, .80, .90])
        ax.set_xticks(range(n), ticklabels(lv[(m, PAIR[0])]))
        plt.setp(ax.get_xticklabels(), rotation=42, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="both", pad=2)
        grid(ax)
    axes[0].set_ylabel("Hard joint exact")
    legend(fig, y=1.0)
    fig.text(.5, .025, "* Main setting; effort levels are model-specific", ha="center", fontsize=8)
    save(fig, "effort_main")


def effort():
    lv = effort_levels()
    fig, axes = plt.subplots(4, 4, figsize=(WIDTH, 7.4))
    fig.subplots_adjust(left=.11, right=.985, bottom=.135, top=.86, hspace=.47, wspace=.54)
    ylab = ["Joint exact", "Median output\ntokens", "Joint exact\n(k=3)", "False-alarm\nrate"]
    keys = ["joint_exact", "med_output_tokens", "joint_k3", "clean_far"]
    for mi, m in enumerate(MODELS[:4]):
        n = len(lv[(m, PAIR[0])])
        for p in PAIR:
            for ai, k in enumerate(keys):
                line(axes[ai, mi], np.arange(n), [float(r[k]) for r in lv[(m, p)]], p)
        for ai in range(4):
            ax = axes[ai, mi]
            ax.set_xticks(range(n), ticklabels(lv[(m, PAIR[0])]) if ai == 3 else [])
            if ai == 3:
                plt.setp(ax.get_xticklabels(), rotation=42, ha="right", rotation_mode="anchor")
            ax.set_xlim(-.2, n - .8)
            grid(ax)
            ax.tick_params(axis="both", pad=2)
            if ai == 0:
                ax.set_title(WRAP[m], pad=8)
                ax.set(ylim=(.70, .97), yticks=[.7, .8, .9])
            elif ai == 1:
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
            elif ai == 2:
                ax.set(ylim=(.48, .91), yticks=[.5, .7, .9])
            else:
                ax.set(ylim=(0, .23), yticks=[0, .1, .2])
            if mi == 0:
                ax.set_ylabel(ylab[ai])
    legend(fig, y=.995)
    fig.text(.5, .925, "* Main setting; effort levels are model-specific", ha="center", fontsize=8)
    fig.supxlabel("Provider effort (ordinal)", y=.025, fontsize=8)
    save(fig, "effort")


def cc_controls():
    cmp = {(r["model"], r["task"]): r for r in rows("comparisons_run1.csv")
           if r["a"] == "few_shot_cc" and r["b"] == "few_shot_length_control"}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.65), sharey=True)
    fig.subplots_adjust(left=.205, right=.97, bottom=.23, top=.75, wspace=.24)
    panels = [("easy", "bacc", "Easy bAcc", (-.012, .030), [-.01, .01, .03]),
              ("medium", "macro_f1", "Medium macro-F1", (-.020, .245), [0, .1, .2]),
              ("hard", "joint_exact", "Hard joint exact", (-.005, .080), [0, .03, .06])]
    models = MODELS[2:]
    for ax, (task, metric, title, limits, ticks) in zip(axes, panels):
        for mi, m in enumerate(models):
            r = cmp[(m, task)]
            point(ax, float(r["d_" + metric]), mi, "few_shot_cc",
                  (float(r["d_" + metric + "_lo"]), float(r["d_" + metric + "_hi"])))
        ax.axvline(0, color="#777777", linewidth=.8, linestyle=":")
        ax.set(title=title, xlim=limits, xticks=ticks, yticks=range(3), yticklabels=[SHORT[m] for m in models])
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(2.5, -.5)
    fig.text(.59, .90, "CC minus length control (95% CI)", ha="center", fontsize=9)
    fig.supxlabel("Paired difference", y=.035, fontsize=8)
    save(fig, "cc_controls")


def contamination():
    rs = rows("extra_contamination_run1.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5))
    fig.subplots_adjust(left=.115, right=.98, bottom=.25, top=.73, wspace=.65)
    left, right = axes
    tasks = ["easy", "medium", "hard"]
    for r in rs:
        ci = (float(r["lo"]), float(r["hi"]))
        if r.get("n_before"):
            y = tasks.index(r["task"]) + (PROTOCOLS.index(r["protocol"]) - 1) * .18
            point(left, float(r["stratified_diff"]), y, r["protocol"], ci)
        elif r["protocol"] in PAIR:
            y = MODELS.index(r["model"]) + (-.13 if r["protocol"] == PAIR[0] else .13)
            point(right, float(r["stratified_diff"]), y, r["protocol"], ci)
    left.set(title="(a) Llama: cutoff contrast", yticks=range(3), yticklabels=["Easy", "Medium", "Hard"],
             ylim=(2.5, -.5), xlim=(-.12, .14), xticks=[-.1, 0, .1], xlabel="After minus before")
    right.set(title="(b) Hard: fiscal-year contrast", yticks=range(5), yticklabels=[SHORT[m] for m in MODELS],
              ylim=(4.5, -.5), xlim=(-.18, .15), xticks=[-.15, 0, .15], xlabel="2023+ minus 2021 or earlier")
    for ax in axes:
        ax.axvline(0, color="#777777", linewidth=.8, linestyle=":")
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    legend(fig, PROTOCOLS, y=.995)
    fig.text(.5, .06, "Stratified contrasts and 95% CIs; not raw year differences", ha="center", fontsize=8)
    save(fig, "contamination")


def cross_task():
    rs = rows("extra_cross_task_run1.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.05), sharey=True, sharex=True)
    fig.subplots_adjust(left=.205, right=.98, bottom=.19, top=.77, wspace=.18)
    for ax, task in zip(axes, ("easy", "medium")):
        for r in rs:
            if r["task"] == task:
                y = MODELS.index(r["model"]) + (-.14 if r["protocol"] == PAIR[0] else .14)
                point(ax, float(r["agreement"]), y, r["protocol"])
        ax.set(title=f"{task.capitalize()} vs. Hard", xlabel="Agreement", xlim=(0, 1.035), xticks=[0, .25, .5, .75, 1],
               yticks=range(5), yticklabels=[SHORT[m] for m in MODELS])
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(4.5, -.5)
    legend(fig, y=.995)
    save(fig, "cross_task")


def cost():
    est = {(r["model"], r["protocol"]): r for r in rows("estimates_run1.csv")
           if r["task"] == "hard" and r["metric"] == "joint_exact"}
    usage = {(r["model"], r["protocol"]): r for r in rows("usage_cost_run1.csv")}
    fig, ax = plt.subplots(figsize=(WIDTH, 3.8))
    fig.subplots_adjust(left=.11, right=.975, bottom=.26, top=.80)
    for m in MODELS:
        for p in PROTOCOLS:
            x = round(float(usage[(m, p)]["usd_per_1k_calls"]), 2)
            r = est[(m, p)]
            y, lo, hi = float(r["value"]), float(r["lo"]), float(r["hi"])
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=MARKERS[p], color=MODEL_COLORS[m], markersize=5, capsize=2,
                        linewidth=1, markeredgecolor="white", markeredgewidth=.35)
    ax.set(xscale="log", xlim=(.15, 16), ylim=(.10, 1), xticks=[.2, .5, 1, 2, 5, 10],
           xticklabels=["0.2", "0.5", "1", "2", "5", "10"], yticks=[.2, .4, .6, .8, 1], ylabel="Hard joint exact",
           xlabel="Pooled cost ($ / 1k calls; log scale)")
    grid(ax, "both")
    handles = [Line2D([], [], marker="o", color=MODEL_COLORS[m], linestyle="none", label=SHORT[m]) for m in MODELS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .995), ncol=3, frameon=False, handlelength=1,
               columnspacing=1.4)
    protos = [Line2D([], [], marker=MARKERS[p], color="#333333", linestyle="none", label=LABEL[p]) for p in PROTOCOLS]
    fig.legend(handles=protos, loc="lower center", bbox_to_anchor=(.5, .005), ncol=3, frameon=False, handlelength=1)
    fig.text(.5, .13, "Costs pooled across all three tasks, not Hard-specific", ha="center", fontsize=8)
    save(fig, "cost")


if __name__ == "__main__":
    style()
    for fn in (main_performance, by_violations, errors, effort_main, effort, cc_controls, contamination, cross_task, cost):
        fn()
