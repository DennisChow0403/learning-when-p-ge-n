"""Figures and summary tables from the experiment results.

    python make_figures.py      # reads results/, writes figures/*.pdf, figures/*.png and figures/tables/*.csv

  fig1_validation       schematic: feature search on all rows vs nested cross-validation
  fig2_double_descent   minimum-norm OLS vs ridge as p/n sweeps through 1, with the asymptotic theory
  fig3_method_heatmap   median test R^2 of seven learners over the core grid
  fig4_optimism         CV R^2 minus true test R^2: selecting on all rows vs nested CV
  fig5_stress           standard vs robust preprocessing under heavy tails, missing values and low SNR

The numbers behind each figure also go to figures/tables/. Style follows
github.com/ChenLiu-1996/figures4papers: Times New Roman, no top/right spines, no grid, frameless
legends, bold panel letters; blue marks the recommended choice and red the failure mode.
Figures are drawn at about twice print size.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from hdsim.theory import best_overparameterized_gamma, min_norm_test_r2

# ---------------------------------------------------------------- style
P = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA", "blue_light": "#B7CAE2",
    "red_strong": "#B64342", "red_2": "#E9A6A1", "red_1": "#F6CFCB",
    "green_3": "#8BCF8B", "neutral": "#CFCECE", "gray": "#767676", "dark": "#272727",
}
DIVERGING = LinearSegmentedColormap.from_list(
    "red_white_blue", [P["red_strong"], P["red_2"], P["red_1"], "#FFFFFF",
                       "#D6E2F0", P["blue_secondary"], P["blue_main"]])
LABELS = {
    "best_subset": "Best subset", "lasso": "Lasso", "elastic_net": "Elastic net",
    "ridge": "Ridge", "pls": "PLS", "kernel_ridge": "Kernel ridge",
    "random_forest": "Random forest", "min_norm_ols": "Min-norm OLS", "mean": "Mean only",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
        "axes.linewidth": 2, "axes.spines.right": False, "axes.spines.top": False,
        "xtick.major.width": 2, "ytick.major.width": 2, "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 3, "lines.markersize": 8, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.6,
        "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def panel(ax, letter: str, title: str = "", pad: float = 10, loc: str = "left"):
    """Bold panel letter, then a plain left-aligned title (Nature style)."""
    ax.set_title(rf"$\mathbf{{{letter}}}$" + ("   " + title if title else ""), loc=loc, pad=pad)


def num(v: float, fmt: str = ".1f") -> str:
    return format(v, fmt).replace("-", "−")


def short(v: float) -> str:
    """0.45 -> .45, -0.82 -> -.82 (table-style, fits a heatmap cell)."""
    s = f"{v:.1f}" if abs(v) >= 0.995 else f"{v:.2f}".replace("0.", ".", 1)
    return s.replace("-", "−")


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  {name}.pdf / .png")


def quantiles(s: pd.Series) -> pd.Series:
    return pd.Series({"q25": s.quantile(0.25), "median": s.median(), "q75": s.quantile(0.75),
                      "mean": s.mean(), "reps": s.size})


# ---------------------------------------------------------------- Fig. 2
def fig_double_descent(d: pd.DataFrame, out: Path, tables: Path):
    n, snr = int(d.n.iloc[0]), float(d.snr.iloc[0])
    s = d.groupby(["method", "p"]).true_r2.apply(quantiles).unstack().reset_index()
    s["gamma"] = s.p / n
    s.to_csv(tables / "double_descent_summary.csv", index=False)

    ylo, yhi = -1.1, 0.95
    oracle, gstar = snr / (1 + snr), best_overparameterized_gamma(snr)
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.axvline(1.0, color=P["neutral"], lw=2, zorder=0)
    ax.axhline(0.0, color=P["neutral"], lw=1.5, zorder=0)
    ax.axhline(oracle, color=P["gray"], lw=1.5, ls=(0, (6, 3)), zorder=0)
    ax.text(10.5, oracle + 0.025, "oracle", ha="right", va="bottom", fontsize=13, color=P["gray"])

    g = np.logspace(np.log10(0.09), np.log10(10.5), 800)
    th = min_norm_test_r2(g, snr).astype(float)
    th[~np.isfinite(th) | (th < ylo - 2)] = np.nan
    ax.plot(g, th, color="black", lw=2, ls=(0, (5, 3)), zorder=2)

    styles = (("min_norm_ols", P["red_strong"], "o", "Minimum-norm OLS"),
              ("ridge", P["blue_main"], "s", "Ridge, penalty tuned by CV"))
    for m, color, marker, _ in styles:
        r = s[s.method == m].sort_values("gamma")
        ax.fill_between(r.gamma, r.q25.clip(lower=ylo - 5), r.q75, color=color, alpha=0.13, lw=0, zorder=1)
        y = r["median"].where(r["median"] >= ylo)
        ax.plot(r.gamma, y, color=color, marker=marker, ms=5, mec="white", mew=0.8, zorder=3)
        for _, row in r[r["median"] < ylo].iterrows():       # off-scale medians: marker inside the axes,
            yy = ylo + 0.09                                   # label in the empty lower-left corner
            ax.plot(row.gamma, yy, "v", ms=9, color=color, mec="white", mew=1.2, zorder=4)
            ax.annotate(f"median {num(row['median'])}\nat $p$ = {int(row.p)}", xy=(row.gamma, yy),
                        xytext=(0.45, -0.72), textcoords="data", fontsize=12, color=P["dark"],
                        ha="right", va="center",
                        arrowprops=dict(arrowstyle="-|>", color=P["dark"], lw=1.3, shrinkA=3, shrinkB=6))

    ax.text(1.05, 0.76, "interpolation\nthreshold $p = n$", ha="left", va="top", fontsize=12, color=P["gray"])
    ax.annotate(f"second minimum\nγ* = {gstar:.2f} (theory)", xy=(gstar, float(min_norm_test_r2(gstar, snr))),
                xytext=(3.3, -0.45), fontsize=12, color=P["dark"], ha="left",
                arrowprops=dict(arrowstyle="-|>", color=P["dark"], lw=1.5, shrinkA=2, shrinkB=4))

    ax.set_xscale("log")
    ax.set_xlim(0.09, 10.5)
    ax.set_ylim(ylo, yhi)
    ticks = [0.1, 0.25, 0.5, 1, 2, 4, 10]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks([-1, -0.5, 0, 0.5])
    ax.set_xlabel(f"Features per observation, $p/n$   ($n$ = {n})")
    ax.set_ylabel("Test $R^2$")
    handles = [Line2D([], [], color=c, marker=mk, ms=5, mec="white", mew=0.8, label=lab) for _, c, mk, lab in styles]
    handles += [Line2D([], [], color="black", lw=2, ls=(0, (5, 3)), label="Min-norm OLS, asymptotic theory"),
                Patch(fc=P["gray"], alpha=0.25, lw=0, label="Interquartile range, 100 runs")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, columnspacing=2.0)
    fig.tight_layout(pad=1)
    save(fig, out, "fig2_double_descent")


# ---------------------------------------------------------------- Fig. 3
HEAT_METHODS = ("best_subset", "lasso", "elastic_net", "ridge", "pls", "kernel_ridge", "random_forest")
PANELS = (("sparse", "linear", "Sparse signal, linear"), ("dense", "linear", "Dense signal, linear"),
          ("sparse", "nonlinear", "Sparse signal, nonlinear"), ("dense", "nonlinear", "Dense signal, nonlinear"))


def fig_method_heatmap(d: pd.DataFrame, out: Path, tables: Path):
    med = d.groupby(["signal", "form", "n", "p", "method"]).true_r2.median()
    med.unstack("method").round(4).to_csv(tables / "methods_median_r2.csv")
    (d.groupby(["cell", "method"]).true_r2.median().groupby("cell").rank(ascending=False)
     .groupby("method").mean().sort_values().rename("mean_rank_over_144_cells").round(2)
     .to_csv(tables / "methods_mean_rank.csv"))

    ns, ps = sorted(d.n.unique()), sorted(d.p.unique())
    k = len(ps)
    lim = 0.6
    norm = Normalize(-lim, lim)

    fig = plt.figure(figsize=(14, 8.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.035], hspace=0.42, wspace=0.07)
    for idx, (sig, form, title) in enumerate(PANELS):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        M = np.array([[med[sig, form, n, p, m] for n in ns for p in ps] for m in HEAT_METHODS])
        ax.imshow(M, cmap=DIVERGING, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="both", length=0)
        for b in range(1, len(ns)):
            ax.axvline(b * k - 0.5, color="white", lw=7)
        best = M.argmax(axis=0)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, short(v), ha="center", va="center", fontsize=11.5,
                        fontweight="bold" if best[j] == i else "normal",
                        color="white" if abs(v) > 0.36 else P["dark"])
                if best[j] == i:
                    ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec="black", lw=2.2,
                                           zorder=5, clip_on=False))
        ax.set_xticks(range(M.shape[1]), [str(p) for _ in ns for p in ps], fontsize=12)
        ax.set_yticks(range(M.shape[0]), [LABELS[m] for m in HEAT_METHODS] if idx % 2 == 0 else [])
        for gi, n in enumerate(ns):
            ax.text(gi * k + (k - 1) / 2, -0.62, f"$n$ = {n}", ha="center", va="bottom", fontsize=13)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Number of features $p$", fontsize=13, labelpad=4)
        panel(ax, "abcd"[idx], title, pad=30, loc="center")

    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, DIVERGING), cax=cax, extend="both")
    cb.outline.set_visible(False)
    cb.set_ticks([-0.6, -0.3, 0, 0.3, 0.6])
    cb.ax.tick_params(width=1.5, length=4)
    cb.set_label("Median test $R^2$ (300 runs)", labelpad=8)
    save(fig, out, "fig3_method_heatmap")


# ---------------------------------------------------------------- Fig. 4
OPT_SERIES = (("best_subset", "naive", "Best subset, features chosen on all rows (current practice)", P["red_strong"]),
              ("best_subset", "nested", "Best subset, nested CV", P["blue_light"]),
              ("lasso", "nested", "Lasso, nested CV", P["blue_main"]))
SIGNALS = (("none", "No signal"), ("sparse", "Sparse signal"), ("dense", "Dense signal"))


def fig_optimism(d: pd.DataFrame, out: Path, tables: Path):
    s = (d.groupby(["signal", "n", "p", "method", "validation"])
         .agg(cv_r2_median=("cv_r2", "median"), true_r2_median=("true_r2", "median"),
              optimism_mean=("optimism", "mean"), optimism_q25=("optimism", lambda v: v.quantile(.25)),
              optimism_median=("optimism", "median"), optimism_q75=("optimism", lambda v: v.quantile(.75)),
              reps=("optimism", "size"))
         .reset_index())
    s.round(4).to_csv(tables / "optimism_summary.csv", index=False)
    key = s.set_index(["signal", "n", "p", "method", "validation"])

    ns, ps = sorted(d.n.unique()), sorted(d.p.unique())
    gap, width = 0.7, 0.26
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for a, (ax, (sig, title)) in enumerate(zip(axes, SIGNALS)):
        ax.axhline(0, color="black", lw=1.5, zorder=1)
        xt = []
        for gi, n in enumerate(ns):
            for pj, p in enumerate(ps):
                x = gi * (len(ps) + gap) + pj
                xt.append(x)
                for k, (m, v, _, color) in enumerate(OPT_SERIES):
                    r = key.loc[(sig, n, p, m, v)]
                    ax.bar(x + (k - 1) * width, r.optimism_median, width, color=color, edgecolor="black", lw=1.3,
                           zorder=2, yerr=[[r.optimism_median - r.optimism_q25], [r.optimism_q75 - r.optimism_median]],
                           error_kw=dict(lw=1.3, capsize=2.5, capthick=1.3, ecolor="black"))
            ax.text(gi * (len(ps) + gap) + (len(ps) - 1) / 2, -0.11, f"$n$ = {n}",
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=13)
        ax.set_xticks(xt, [str(p) for _ in ns for p in ps])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(xt[0] - 0.6, xt[-1] + 0.6)
        panel(ax, "abc"[a], title, pad=10, loc="center")
    axes[0].set_ylabel("Optimism: CV $R^2$ $-$ true $R^2$")
    axes[0].set_ylim(-1.7, 2.3)
    axes[0].set_yticks([-1, 0, 1, 2])
    axes[2].text(1.0, 0.97, "overstates", transform=axes[2].transAxes, ha="right", va="top", fontsize=12, color=P["gray"])
    axes[2].text(1.0, 0.03, "understates", transform=axes[2].transAxes, ha="right", va="bottom", fontsize=12, color=P["gray"])
    fig.text(0.5, 0.115, "Number of candidate features $p$ (top) and sample size $n$ (bottom)",
             ha="center", va="top", fontsize=14)
    handles = [Patch(fc=c, ec="black", lw=1.3, label=lab) for _, _, lab, c in OPT_SERIES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.06), ncols=3, columnspacing=1.8)
    fig.tight_layout(pad=1, rect=(0, 0.12, 1, 1))
    save(fig, out, "fig4_optimism")


# ---------------------------------------------------------------- Fig. 5
STRESS_METHODS = ("lasso", "elastic_net", "best_subset", "ridge", "pls")
CONDITIONS = (("baseline", "Gaussian features"), ("lognormal", "Log-normal features"),
              ("t3", "$t_3$ features"), ("missing15", "15% missing"), ("snr0.5", "Low SNR (0.5)"))


def condition(r) -> str:
    if r.tails != "gaussian":
        return r.tails
    if r.missing > 0:
        return "missing15"
    return "snr0.5" if r.snr != 2.0 else "baseline"


def fig_stress(d: pd.DataFrame, out: Path, tables: Path):
    d = d.assign(cond=d.apply(condition, axis=1))
    s = d.groupby(["n", "p", "cond", "method"]).true_r2.median().rename("median_true_r2")
    s.unstack("cond")[[c for c, _ in CONDITIONS]].round(4).to_csv(tables / "stress_median_r2.csv")

    bases = sorted({(int(n), int(p)) for n, p in zip(d.n, d.p)}, reverse=True)      # (50, 100) first
    ylo, yhi, width = -0.55, 0.5, 0.38
    series = (("", "Standard: median impute + scale", P["neutral"], P["dark"]),
              ("+robust", "Robust: signed log + 5/95 winsorize first", P["blue_main"], "white"))
    fig, axes = plt.subplots(len(bases), len(CONDITIONS), figsize=(15, 4.1 * len(bases) + 0.6), sharey=True)
    for bi, (n, p) in enumerate(bases):
        for ci, (c, title) in enumerate(CONDITIONS):
            ax = axes[bi, ci]
            ax.axhline(0, color="black", lw=1.5, zorder=1)
            for k, (suffix, _, color, txt) in enumerate(series):
                for xi, m in enumerate(STRESS_METHODS):
                    v = s[n, p, c, m + suffix]
                    x = xi + (k - 0.5) * width
                    ax.bar(x, max(v, ylo), width, color=color, edgecolor="black", lw=1.2, zorder=2)
                    if v < ylo:
                        ax.text(x, ylo + 0.02, num(v), rotation=90, ha="center", va="bottom", fontsize=10.5,
                                color=txt, zorder=3)
            ax.set_ylim(ylo, yhi)
            ax.set_xlim(-0.6, len(STRESS_METHODS) - 0.4)
            ax.set_xticks(range(len(STRESS_METHODS)), [LABELS[m] for m in STRESS_METHODS], rotation=45,
                          ha="right", rotation_mode="anchor", fontsize=12)
            ax.tick_params(axis="x", length=0)
            ax.set_title(title, fontsize=14, pad=8)
            if ci > 0:
                ax.tick_params(axis="y", length=0)
                ax.spines["left"].set_visible(False)
        axes[bi, 0].set_ylabel("Median test $R^2$")
        axes[bi, 0].set_yticks([-0.5, -0.25, 0, 0.25, 0.5], ["−0.5", "", "0", "", "0.5"])
    fig.tight_layout(pad=1, h_pad=3.2, rect=(0, 0.05, 1, 0.97))
    for bi, (n, p) in enumerate(bases):
        pos = axes[bi, 0].get_position()
        fig.text(0.005, pos.y1 + 0.055, "ab"[bi], fontsize=20, fontweight="bold", va="bottom")
        fig.text(0.03, pos.y1 + 0.057, f"$n$ = {n}, $p$ = {p}" + ("   (small-sample regime)" if n == 20 else ""),
                 fontsize=15, va="bottom")
    handles = [Patch(fc=c, ec="black", lw=1.2, label=lab) for _, lab, c, _ in series]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncols=2, columnspacing=2.5)
    save(fig, out, "fig5_stress")


# ---------------------------------------------------------------- Fig. 1 (schematic)
def fig_validation(out: Path):
    """Fig. 1: where the feature search sits. (a) The current practice searches on every firm and then
    cross-validates the winner; (b) nested CV repeats the whole search inside each training set."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
    n, k, w, h = 10, 5, 1.0, 0.62
    rows = [4.55 - i * 0.82 for i in range(k)]               # y of the outer-fold rows
    c_train, c_test, c_search, c_inner = P["blue_light"], P["gray"], P["red_2"], P["neutral"]

    def strip(ax, x0, y, colors, hh=h, edge="white"):
        for i, c in enumerate(colors):
            ax.add_patch(Rectangle((x0 + i * w, y), w, hh, facecolor=c, edgecolor=edge, lw=1.6))

    def folds(ax):
        for i, y in enumerate(rows):
            strip(ax, 0, y, [c_test if j // 2 == i else c_train for j in range(n)])
            ax.text(-0.25, y + h / 2, f"Fold {i + 1}", ha="right", va="center", fontsize=13, color=P["dark"])

    def step(ax, x, y, num_, text, **kw):
        ax.text(x, y, rf"$\mathbf{{{num_}}}$   {text}", ha="left", va="center", fontsize=14, **kw)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
    for ax in axes:
        ax.set_xlim(-2.0, 16.2)
        ax.set_ylim(0.35, 9.25)
        ax.axis("off")

    # (a) current practice
    ax = axes[0]
    step(ax, 0, 8.85, "1", "Search every 3-feature OLS model on all $n$ firms")
    strip(ax, 0, 7.75, [c_search] * n, edge="white")
    ax.add_patch(Rectangle((0, 7.75), n * w, h, fill=False, edgecolor=P["red_strong"], lw=2.2))
    ax.text(-0.25, 7.75 + h / 2, "All firms", ha="right", va="center", fontsize=13, color=P["dark"])
    ax.add_patch(FancyArrowPatch((5, 7.6), (5, 5.35), arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                 color=P["dark"]))
    ax.text(5.35, 6.5, "keep the 3 winning\nfeatures, fixed", ha="left", va="center", fontsize=13, color=P["dark"])
    folds(ax)
    step(ax, 0, 0.75, "2", "Cross-validate OLS on those 3 features")
    ax.text(10.6, 3.3, "Leak: every held-out\nfirm was already in\nthe step-1 search", ha="left", va="center",
            fontsize=13.5, color=P["red_strong"], fontweight="bold")
    ax.add_patch(FancyArrowPatch((10.5, 3.3), (6.05, rows[2] + h / 2), arrowstyle="-|>", mutation_scale=18,
                                 lw=1.8, color=P["red_strong"], connectionstyle="arc3,rad=0.0"))
    ax.add_patch(FancyArrowPatch((11.9, 3.95), (9.6, 7.68), arrowstyle="-|>", mutation_scale=18, lw=1.8,
                                 color=P["red_strong"], connectionstyle="arc3,rad=0.25"))
    panel(ax, "a", "Current practice: select on all firms, then cross-validate", pad=6, loc="center")

    # (b) nested cross-validation
    ax = axes[1]
    folds(ax)
    x0 = 2.0                                                  # zoom on fold 1's training firms
    inner_rows = [7.4 - i * 0.48 for i in range(4)]
    box = FancyBboxPatch((x0 - 0.18, inner_rows[-1] - 0.18), 8 * w + 0.36, inner_rows[0] + 0.40 - inner_rows[-1] + 0.36,
                         boxstyle="round,pad=0,rounding_size=0.18", facecolor="white", edgecolor=P["blue_main"], lw=2.2)
    ax.add_patch(box)
    for i, y in enumerate(inner_rows):
        strip(ax, x0, y, [c_inner if j // 2 == i else c_train for j in range(8)], hh=0.40)
    ax.add_patch(Polygon([(x0, rows[0] + h), (x0 + 8 * w, rows[0] + h),
                          (x0 + 8 * w + 0.18, inner_rows[-1] - 0.18), (x0 - 0.18, inner_rows[-1] - 0.18)],
                         closed=True, facecolor=P["blue_light"], alpha=0.25, edgecolor="none", zorder=0))
    step(ax, 0, 8.85, "1", "Inside each training set: preprocess, search")
    ax.text(0.55, 8.4, "features and tune by inner CV", ha="left", va="center", fontsize=14)
    ax.text(10.6, (inner_rows[0] + inner_rows[-1]) / 2 + 0.2, "Inner folds\n(fold 1 shown;\nthe same in every fold)",
            ha="left", va="center", fontsize=13, color=P["blue_main"])
    step(ax, 0, 0.75, "2", "Refit on the training firms, predict the held-out firms")
    ax.text(10.6, 3.3, "Held-out firms never\ntouch preprocessing,\nsearch or tuning", ha="left", va="center",
            fontsize=13.5, color=P["blue_main"], fontweight="bold")
    panel(ax, "b", "Nested cross-validation", pad=6, loc="center")

    handles = [Patch(facecolor=c_train, label="Training firms"), Patch(facecolor=c_test, label="Held-out firms"),
               Patch(facecolor=c_search, edgecolor=P["red_strong"], label="Firms in the feature search"),
               Patch(facecolor=c_inner, label="Inner validation firms")]
    fig.legend(handles=handles, loc="lower center", ncols=4, bbox_to_anchor=(0.5, -0.02), columnspacing=2.2,
               handlelength=1.4, handleheight=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.0)
    save(fig, out, "fig1_validation")


# ---------------------------------------------------------------- main
def load(results: Path, name: str) -> pd.DataFrame:
    """results/<name>.csv from a fresh run if there is one, else the shipped results/<name>.csv.gz."""
    for f in (results / f"{name}.csv", results / f"{name}.csv.gz"):
        if f.exists():
            return pd.read_csv(f)
    raise FileNotFoundError(f"no {name}.csv or {name}.csv.gz in {results}/; run: python run_simulation.py {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"), help="folder with the experiment results")
    ap.add_argument("--out", type=Path, default=Path("figures"), help="output folder")
    a = ap.parse_args()
    tables = a.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    apply_style()
    print(f"writing to {a.out}/")
    fig_validation(a.out)
    fig_double_descent(load(a.results, "double_descent"), a.out, tables)
    fig_method_heatmap(load(a.results, "methods"), a.out, tables)
    fig_optimism(load(a.results, "optimism"), a.out, tables)
    fig_stress(load(a.results, "stress"), a.out, tables)


if __name__ == "__main__":
    main()
