"""Redraws Figs. 3-8 of the manuscript from the result tables in this repository.

Usage (any working directory):  python figures/make_figures.py
Figs. 1 and 2 are Graphviz diagrams:  dot -Tpng -Gdpi=300 figures/fig1_framework.dot -o figures/fig1_framework.png
Needs pandas, numpy, scipy, matplotlib."""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ROOT = Path(__file__).resolve().parents[1]          # repository root

# ---------------------------------------------------------------- result tables (no numbers are typed in by hand)

A = str(ROOT / "analysis"); R = str(ROOT / "results" / "main")
main = pd.read_csv(f"{A}/tables/table_main.csv"); low = pd.read_csv(f"{A}/tables/table_lowres.csv")
cross = pd.read_csv(f"{A}/tables/table_crossdomain.csv"); faith = pd.read_csv(f"{A}/tables/table_faithfulness.csv")
head = pd.read_csv(f"{A}/significance/table_headline.csv"); ece = pd.read_csv(f"{A}/tables/ece_paired.csv")
runs = pd.read_csv(f"{A}/tables/runs.csv"); runs = runs[~runs.path.str.contains("smoke")]
cost = pd.read_csv(f"{A}/tables/table_cost.csv"); rule = pd.read_csv(f"{A}/tables/table_rule.csv")
NAMES = {"baseline": "Baseline", "baseline+hint": "Evidence only", "raw_gate+cons": "ESO", "raw_gate+cons+hint": "ESO + evidence"}

def fmt(s):  # "95.89 ± 0.26" -> "95.89±0.26"
    return s.replace(" ± ", "±") if isinstance(s, str) else "–"

def mrow(df, ds, v, frac=1.0, cf=5, ext="VADER"):
    r = df[(df.set_dataset == ds) & (df.variant == v) & (df.set_train_fraction == frac) & (df.set_crossfit_k == cf) & (df.set_external == ext)]
    return r.iloc[0] if len(r) else None

def hsig(setting, test, v):
    r = head[(head.setting == setting) & (head.test == test) & (head.variant == v)]
    return r.iloc[0] if len(r) else None

def ecep(ds, frac, v):
    r = ece[(ece.dataset == ds) & (ece.frac == frac) & (ece.variant == v) & (ece.cf == 5) & (ece.ext == "VADER")]
    return r.iloc[0] if len(r) else None


# ---- v6: full-data SST-2 ablations completed to five seeds (Kaggle notebook 04, 2026-12-10) ----
from scipy import stats as _st
NEW4 = str(ROOT / "results" / "ablation_sst2_5seeds" / "results")
_FOLD = {(5, "VADER"): "sst2", (0, "VADER"): "sst2_nocrossfit", (5, "none"): "sst2_novader"}

def _seed_metrics(cf, ext, v):
    out = {}
    for root in (R, NEW4):
        for f in glob.glob(f"{root}/{_FOLD[(cf, ext)]}/{v.replace('+', '_')}/seed_*/metrics.json"):
            s = int(f.split("seed_")[1].split("/")[0]); m = json.load(open(f))["metrics"]
            sl = m["slices"]["ontology_disagrees_with_gold"]; hr = m.get("hint_reliance") or {}
            out[s] = {"Accuracy": m["Accuracy"], "F1-Macro": m["F1-Macro"], "AUC": m["AUC"], "ECE": m["ECE"],
                      "dacc": sl["accuracy"], "dn": sl["n"], "hint_drop": hr.get("acc_drop", np.nan)}
    return pd.DataFrame(out).T.sort_index()

ms5 = lambda x: f"{100 * x.mean():.2f} ± {100 * x.std(ddof=1):.2f}"
ABL5 = {}
for (cf, ext, v) in [(5, "VADER", "baseline"), (5, "VADER", "baseline+rule"), (5, "VADER", "baseline+hint"), (5, "VADER", "raw_concat"),
                     (5, "VADER", "raw_gate"), (5, "VADER", "raw_gate+cons"), (5, "VADER", "raw_gate+cons+rule"),
                     (5, "VADER", "raw_gate+cons+hint"), (5, "VADER", "raw_gate+cons+hint+rule"),
                     (0, "VADER", "raw_gate+cons+hint"), (0, "VADER", "raw_gate+cons+hint+rule"),
                     (5, "none", "raw_gate+cons+hint"), (5, "none", "raw_gate+cons+hint+rule")]:
    df = _seed_metrics(cf, ext, v); assert len(df) == 5, (cf, ext, v, len(df)); ABL5[(cf, ext, v)] = df
    sel = (main.set_dataset == "sst2") & (main.set_train_fraction == 1.0) & (main.set_crossfit_k == cf) & (main.set_external == ext) & (main.variant == v)
    for k in ("Accuracy", "F1-Macro", "AUC", "ECE"):
        main.loc[sel, k] = ms5(df[k])
    main.loc[sel, "seeds"] = 5
    sel = (low.set_dataset == "sst2") & (low.set_train_fraction == 1.0) & (low.set_crossfit_k == cf) & (low.set_external == ext) & (low.variant == v)
    low.loc[sel, ["mean", "std", "count"]] = [df["F1-Macro"].mean(), df["F1-Macro"].std(ddof=1), 5]
    low.loc[sel, "F1-Macro"] = ms5(df["F1-Macro"]); low.loc[sel, "Accuracy"] = ms5(df["Accuracy"])
    sel = (ece.dataset == "sst2") & (ece.frac == 1.0) & (ece.cf == cf) & (ece.ext == ext) & (ece.variant == v)
    if sel.any() and v != "baseline":
        b = ABL5.get((5, "VADER", "baseline")); d = 100 * (df["ECE"] - b["ECE"])
        ece.loc[sel, ["n", "cand", "delta", "wins", "p"]] = [5, round(100 * df["ECE"].mean(), 2), round(d.mean(), 2), int((d < 0).sum()),
                                                            _st.ttest_rel(df["ECE"], b["ECE"]).pvalue if d.abs().sum() > 0 else np.nan]

def abl_paired(cand, ref, k):
    """five-seed paired comparison: (mean difference in points, seeds with a positive difference, paired t-test p)"""
    a, b = ABL5[cand][k], ABL5[ref][k]; d = 100 * (a - b)
    return d.mean(), int((d > 0).sum()), _st.ttest_rel(a, b).pvalue


# ---------------------------------------------------------------- Figs. 3 and 4
OUT = str(ROOT / "figures")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555", "axes.titlesize": 8})
SER = [("baseline", "Baseline", "#257de0", "o"), ("baseline+hint", "Evidence only", "#f47230", "s"),
       ("raw_gate+cons", "ESO", "#00b894", "^"), ("raw_gate+cons+hint", "ESO + evidence", "#f2a600", "D")]
# ---------- Fig. 3: low-resource learning curves (stacked panels, single column) ----------
d = low[(low.set_crossfit_k == 5) & (low.set_external == "VADER")]
fr = [0.01, 0.05, 0.10, 1.00]; xs = np.arange(4); dodge = np.linspace(-0.12, 0.12, 4)
fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.3), sharex=True)
for ax, (ds, title) in zip(axes, [("tweeteval", "(a) TweetEval (3 classes)"), ("sst2", "(b) SST-2 (2 classes)")]):
    for k, (v, lab, col, mk) in enumerate(SER):
        s = d[(d.set_dataset == ds) & (d.variant == v)].set_index("set_train_fraction")
        m = [s.loc[f, "mean"] * 100 if f in s.index else np.nan for f in fr]
        e = [s.loc[f, "std"] * 100 if f in s.index else np.nan for f in fr]
        ax.errorbar(xs + dodge[k], m, yerr=e, color=col, marker=mk, ms=4, lw=1.3, capsize=2, elinewidth=0.8,
                    label=lab, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_title(title, loc="left", color="#222222")
    ax.set_ylabel("Macro-F1 (%)"); ax.grid(axis="y", color="#e6e6e6", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[1].set_xticks(xs); axes[1].set_xticklabels(["1%", "5%", "10%", "100%"]); axes[1].set_xlabel("Training data used")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.0)
fig.savefig(f"{OUT}/fig3_lowres.png", dpi=300)
# ---------- Fig. 4: expected calibration error ----------
rr = runs[(runs.set_crossfit_k == 5) & (runs.set_external == "VADER")]
SER4 = [("baseline", "Baseline", "#257de0"), ("raw_gate+cons", "ESO", "#00b894"), ("raw_gate+cons+hint", "ESO + evidence", "#f2a600")]
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.9), sharex=True)
for ax, (ds, title) in zip(axes, [("sst2", "(a) SST-2"), ("tweeteval", "(b) TweetEval")]):
    w = 0.26
    for k, (v, lab, col) in enumerate(SER4):
        g = rr[(rr.set_dataset == ds) & (rr.variant == v)].groupby("set_train_fraction")["ECE"]
        m = [g.mean().get(f, np.nan) * 100 for f in fr]; e = [g.std().get(f, np.nan) * 100 for f in fr]
        ax.bar(xs + (k - 1) * w, m, w * 0.92, yerr=e, color=col, label=lab, error_kw=dict(elinewidth=0.7, capsize=1.5, ecolor="#555555"))
    ax.set_title(title, loc="left", color="#222222"); ax.set_ylabel("ECE (%)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[1].set_xticks(xs); axes[1].set_xticklabels(["1%", "5%", "10%", "100%"]); axes[1].set_xlabel("Training data used")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.0)
fig.savefig(f"{OUT}/fig4_ece.png", dpi=300)



# ---------------------------------------------------------------- Figs. 5-8
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555", "axes.titlesize": 8, "hatch.linewidth": 0.6})
SER = [("baseline", "Baseline", "#257de0", "o"), ("baseline+hint", "Evidence only", "#f47230", "s"),
       ("raw_gate+cons", "ESO", "#00b894", "^"), ("raw_gate+cons+hint", "ESO + evidence", "#f2a600", "D")]
COL = {v: c for v, _, c, _ in SER}
ms = lambda s: tuple(float(t) for t in s.replace("±", " ± ").split(" ± ")) if isinstance(s, str) else (np.nan, np.nan)


def tidy(ax, grid="y"):
    ax.grid(axis=grid, color="#e6e6e6", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

# ---------- Fig. 5: cross-domain transfer ----------
settings = [("sst2", 0.01, "extra_imdb_f1", "1%"), ("sst2", 0.05, "extra_imdb_f1", "5%"),
            ("sst2", 0.10, "extra_imdb_f1", "10%"), ("sst2", 1.0, "extra_imdb_f1", "100%"),
            ("imdb", 1.0, "extra_sst2_f1", "100%")]
fig, ax = plt.subplots(figsize=(3.45, 2.45))
xs = np.arange(len(settings)); dodge = np.linspace(-0.24, 0.24, 4)
for k, (v, lab, col, mk) in enumerate(SER):
    m, e = [], []
    for ds, fr, colname, _ in settings:
        r = cross[(cross.set_dataset == ds) & (cross.set_train_fraction == fr) & (cross.variant == v) & (cross.set_crossfit_k == 5) & (cross.set_external == "VADER")]
        a, b = ms(r.iloc[0][colname]) if len(r) else (np.nan, np.nan)
        m.append(a); e.append(b)
    ax.errorbar(xs + dodge[k], m, yerr=e, color=col, marker=mk, ms=4, lw=0, elinewidth=0.9, capsize=2, label=lab,
                markeredgecolor="white", markeredgewidth=0.6)
ax.axvline(3.5, color="#bdbdbd", lw=0.7, ls=(0, (3, 2)))
ax.set_xticks(xs); ax.set_xticklabels([s[3] for s in settings], fontsize=7)
for x, t in ((1.5, "SST-2 → IMDb"), (4, "IMDb → SST-2")):
    ax.annotate(t, xy=(x, 0), xycoords=("data", "axes fraction"), xytext=(0, -20), textcoords="offset points", ha="center", fontsize=6.8, color="#333333")
ax.set_ylabel("Target-domain macro-F1 (%)"); ax.set_ylim(70, 100); tidy(ax)
ax.legend(loc="upper center", ncol=4, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, 1.16), handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{OUT}/fig5_cross.png", dpi=300); plt.close(fig)

# ---------- Fig. 6: contribution of VADER on low-resource TweetEval ----------
S = pd.read_csv(ROOT / "results" / "ablation_novader_tweeteval" / "ablation_tables" / "summary_novader.csv")
tup = lambda x: tuple(float(v) for v in x.strip("()").split(","))
cfg = [("baseline+hint", "Evidence\nonly"), ("raw_gate+cons", "ESO"), ("raw_gate+cons+hint", "ESO +\nevidence")]
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.7), sharex=True)
groups = [(f, v, lab) for f in ("1%", "5%") for v, lab in cfg]
gx = np.array([0, 1, 2, 3.6, 4.6, 5.6]); w = 0.36
for ax, (metric, ylab, title) in zip(axes, [("dF1", "Δ macro-F1 (points)", "(a) Change in macro-F1 relative to the baseline"),
                                            ("dECE", "Δ ECE (points)", "(b) Change in ECE relative to the baseline")]):
    for j, (f, v, lab) in enumerate(groups):
        r = S[(S.frac == f) & (S.variant == v)].iloc[0]
        for k, (col_name, hatch, alpha) in enumerate(((f"{metric}_withVADER_vs_base", None, 1.0), (f"{metric}_noVADER_vs_base", "////", 0.35))):
            m, wins, p = tup(r[col_name]); x0 = gx[j] + (k - 0.5) * w
            ax.bar(x0, m, w * 0.92, color=COL[v], alpha=alpha if hatch else 1.0, hatch=hatch, edgecolor=COL[v], lw=0.6)
            if p < 0.05:
                ax.text(x0, m + (0.25 if m >= 0 else -0.25) * (1 if metric == "dF1" else 3), "*", ha="center",
                        va="bottom" if m >= 0 else "top", fontsize=8, color="#333333")
    ax.axhline(0, color="#777777", lw=0.7); ax.set_ylabel(ylab); ax.set_title(title, loc="left", color="#222222"); tidy(ax)
axes[0].set_ylim(-1, 7); axes[1].set_ylim(-17, 10)
axes[1].set_xticks(gx); axes[1].set_xticklabels([g[2] for g in groups], fontsize=6.6)
for x, t in ((1, "1% of the training data (456 tweets)"), (4.6, "5% (2,281 tweets)")):
    axes[1].annotate(t, xy=(x, 0), xycoords=("data", "axes fraction"), xytext=(0, -27), textcoords="offset points", ha="center", fontsize=6.8, color="#333333")
handles = [Patch(facecolor="#9a9a9a", edgecolor="#9a9a9a", label="with VADER"),
           Patch(facecolor="#9a9a9a", alpha=0.35, hatch="////", edgecolor="#9a9a9a", label="without VADER")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=0.8); fig.savefig(f"{OUT}/fig6_vader.png", dpi=300); plt.close(fig)

# ---------- Fig. 7: faithfulness ----------
dsl = [("sst2", "SST-2"), ("tweeteval", "TweetEval"), ("imdb", "IMDb")]
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.6), gridspec_kw=dict(height_ratios=[1.45, 1]))
xs = np.arange(3)
for k, (v, lab) in enumerate((("baseline", "Baseline"), ("raw_gate+cons+hint", "ESO + evidence"))):
    vals = {c: [] for c in ("on", "rnd", "suf")}
    for ds, _ in dsl:
        r = faith[(faith.set_dataset == ds) & (faith.variant == v) & (faith.set_train_fraction == 1.0) & (faith.set_crossfit_k == 5) & (faith.set_external == "VADER")].iloc[0]
        vals["on"].append(ms(r["faith_comprehensiveness_onto"])); vals["rnd"].append(ms(r["faith_comprehensiveness_random"]))
        vals["suf"].append(ms(r["faith_sufficiency_onto"]))
    c = COL[v]; w = 0.2
    for j, (key, hatch, a) in enumerate((("on", None, 1.0), ("rnd", "////", 0.35))):
        x0 = xs + (k * 2 + j - 1.5) * w
        axes[0].bar(x0, [t[0] for t in vals[key]], w * 0.92, yerr=[t[1] for t in vals[key]], color=c, alpha=a, hatch=hatch, edgecolor=c,
                    lw=0.6, error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor="#555555"))
    axes[1].bar(xs + (k - 0.5) * 0.3, [t[0] for t in vals["suf"]], 0.3 * 0.92, yerr=[t[1] for t in vals["suf"]], color=c, edgecolor=c,
                lw=0.6, error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor="#555555"))
axes[0].set_title("(a) Comprehensiveness (tokens deleted; higher is better)", loc="left", color="#222222", fontsize=7)
axes[1].set_title("(b) Sufficiency (only evidence kept; lower is better)", loc="left", color="#222222", fontsize=7)
for ax, top in zip(axes, (42, 22)):
    ax.set_xticks(xs); ax.set_xticklabels([d[1] for d in dsl], fontsize=7); tidy(ax); ax.set_ylim(0, top); ax.set_ylabel("Drop (points)")
handles = [Patch(facecolor=COL["baseline"], label="Baseline"), Patch(facecolor=COL["raw_gate+cons+hint"], label="ESO + evidence"),
           Patch(facecolor="#9a9a9a", label="evidence tokens"), Patch(facecolor="#9a9a9a", alpha=0.35, hatch="////", edgecolor="#9a9a9a", label="random tokens")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
           columnspacing=0.7, handletextpad=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.8); fig.savefig(f"{OUT}/fig7_faith.png", dpi=300); plt.close(fig)

# ---------- Fig. 8: ratings of the explanation traces ----------
R = json.load(open(ROOT / "human_evaluation" / "final_stats.json"))
asp = [("C3", "Support"), ("C1", "Correctness"), ("C5", "Understandability"), ("C2", "Completeness")]
HUM, LLM = "#6a3d9a", "#8a8a8a"
fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.45, 3.2), gridspec_kw=dict(height_ratios=[3.2, 1]))
ys = np.arange(len(asp))[::-1]
for k, (who, col, dy) in enumerate((("A", HUM, 0.13), ("B", LLM, -0.13))):
    m = [R[c][who]["mean"] for c, _ in asp]; sd = [R[c][who]["sd"] for c, _ in asp]; cm = [R[c][who]["ctrl"] for c, _ in asp]
    ax.errorbar(m, ys + dy, xerr=sd, fmt="o", color=col, ms=4.5, elinewidth=0.9, capsize=2, markeredgecolor="white", markeredgewidth=0.6)
    ax.plot(cm, ys + dy, ls="none", marker="o", ms=4.5, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.0)
for y, (c, _) in zip(ys, asp):
    ax.text(5.55, y, f"κ = {R[c]['agree']['qwk']:.2f}", va="center", ha="left", fontsize=6.6, color="#333333")
ax.set_yticks(ys); ax.set_yticklabels([a[1] for a in asp]); ax.set_xlim(0.8, 5.5); ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("Mean rating (1–5)"); tidy(ax, "x"); ax.set_title("(a) Rated aspects", loc="left", color="#222222")
handles = [Line2D([], [], marker="o", ls="none", color=HUM, label="Human"), Line2D([], [], marker="o", ls="none", color=LLM, label="LLM"),
           Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#555555", label="control items")]
fig.legend(handles=handles, loc="upper center", frameon=False, fontsize=6.6, ncol=3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=0.9)
for k, (who, col, lab) in enumerate((("A", HUM, "Human"), ("B", LLM, "LLM"))):
    d = R[f"C4_{who}"]
    bx.barh(1 - k, 100 * d["share"], 0.6, color=col)
    bx.text(100 * d["share"] + 1.5, 1 - k, f"{d['correct']} of {d['applicable']}", va="center", fontsize=6.6, color="#333333")
bx.set_yticks([1, 0]); bx.set_yticklabels(["Human", "LLM"]); bx.set_xlim(0, 100); tidy(bx, "x")
bx.set_xlabel("% of applicable items")
bx.set_title("(b) Negation and contrast correct", loc="left", color="#222222")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.9); fig.savefig(f"{OUT}/fig8_ratings.png", dpi=300); plt.close(fig)
print("figures 3-8 written to", OUT)
