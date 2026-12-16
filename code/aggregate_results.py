#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect every metrics.json written by train_eval_eso.py and build the paper tables.

Usage: python aggregate_results.py --roots /kaggle/input /kaggle/working/results --out paper_tables
Outputs (CSV + one Markdown file + an Excel workbook if openpyxl is available):
  runs.csv               one row per (setting, variant, seed)
  table_main.csv         Table III  mean +/- std per dataset / variant (full training data)
  table_slices.csv       Table V    ontology-defined linguistic subsets
  table_lowres.csv       Fig. 3     macro-F1 vs training fraction (+ lowres.png)
  table_crossdomain.csv  Table VI   extra test sets
  table_faithfulness.csv Table VII  comprehensiveness / sufficiency
  table_rule.csv         Table VIII rule interventions
  table_cost.csv         Table IX   added parameters, train time, latency
  paper_tables.md        all of the above, formatted as mean +/- std in %
Duplicate runs (same config hash found under several roots) are counted once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def collect(roots):
    rows, seen = [], set()
    for root in roots:
        for f in Path(root).rglob("metrics.json"):
            if any(part.startswith("smoke") for part in f.parts):      # smoke tests are not results
                continue
            try:
                d = json.load(open(f))
            except Exception:
                continue
            if "setting" not in d or "metrics" not in d:
                continue
            key = (d.get("config_hash"), d.get("variant"), d.get("seed"))
            if key in seen:
                continue
            seen.add(key)
            m, s = d["metrics"], d["setting"]
            r = dict(path=str(f.parent), variant=d["variant"], seed=d["seed"], **{f"set_{k}": v for k, v in s.items()})
            for k in ("Accuracy", "F1-Macro", "Recall-Macro", "F1-PN", "AUC", "ECE", "best_dev_f1", "n_added_params",
                      "n_params", "train_time_s", "inference_ms_per_sample", "non_finite_steps"):
                r[k] = m.get(k)
            r["epochs_run"] = len(m.get("history", []))
            for sl, v in (m.get("slices") or {}).items():
                r[f"slice_{sl}_acc"] = v["accuracy"]; r[f"slice_{sl}_n"] = v["n"]
            if m.get("rule"):
                ru = m["rule"]; t = ru.get("tuned_on_dev", {})
                r.update(rule_tau1=t.get("tau1"), rule_tau2=t.get("tau2"), rule_dev_gain=t.get("dev_gain"),
                         rule_fired=ru["test_fired"], rule_rate=ru["test_activation_rate"],
                         rule_fixed=ru["test_fixed"], rule_broken=ru["test_broken"])
            if m.get("ontology_reliance"):
                r.update({f"reliance_{k}": v for k, v in m["ontology_reliance"].items()})
            if m.get("hint_reliance"):
                r.update({f"hint_reliance_{k}": v for k, v in m["hint_reliance"].items()})
            if m.get("faithfulness"):
                r.update({f"faith_{k}": v for k, v in m["faithfulness"].items()})
            for name, mx in (m.get("extra_tests") or {}).items():
                r[f"extra_{name}_acc"] = mx.get("Accuracy"); r[f"extra_{name}_f1"] = mx.get("F1-Macro")
            cov = d.get("coverage", {}).get("test", {})
            r["onto_test_coverage"] = cov.get("evidence_coverage")
            rows.append(r)
    return pd.DataFrame(rows)


def ms(x, pct=True):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return ""
    f = 100.0 if pct else 1.0
    return f"{x.mean() * f:.2f} ± {x.std(ddof=1) * f:.2f}" if len(x) > 1 else f"{x.mean() * f:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--out", default="paper_tables")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = collect(a.roots)
    if df.empty:
        print("No metrics.json found under", a.roots); return
    if "set_external" not in df:
        df["set_external"] = "none"
    df["set_external"] = df["set_external"].fillna("none")
    df.to_csv(out / "runs.csv", index=False)
    keys = ["set_dataset", "set_train_fraction", "set_crossfit_k", "set_external", "variant"]
    md = ["# Paper tables (auto-generated; values in %, mean ± std over seeds)\n"]
    tables = {}

    full = df[df.set_train_fraction >= 1.0]
    g = full.groupby(keys, dropna=False)
    main_t = g.agg(seeds=("seed", "nunique")).reset_index()
    for col in ("Accuracy", "F1-Macro", "Recall-Macro", "AUC", "ECE"):
        if col in full and full[col].notna().any():
            main_t[col] = g[col].apply(ms).values
    tables["table_main"] = main_t

    sl_cols = sorted({c[len("slice_"):-len("_acc")] for c in df.columns if c.startswith("slice_") and c.endswith("_acc")})
    if sl_cols:
        st = g.agg(seeds=("seed", "nunique")).reset_index()
        for sl in sl_cols:
            st[f"{sl} (n={int(full[f'slice_{sl}_n'].dropna().iloc[0]) if full[f'slice_{sl}_n'].notna().any() else 0})"] = g[f"slice_{sl}_acc"].apply(ms).values
        tables["table_slices"] = st

    low = df.groupby(keys, dropna=False)["F1-Macro"].agg(["mean", "std", "count"]).reset_index()
    if (df.set_train_fraction < 1.0).any():
        lt = low.copy()
        lt["F1-Macro"] = df.groupby(keys, dropna=False)["F1-Macro"].apply(ms).values
        lt["Accuracy"] = df.groupby(keys, dropna=False)["Accuracy"].apply(ms).values
        if "Recall-Macro" in df:
            lt["Recall-Macro"] = df.groupby(keys, dropna=False)["Recall-Macro"].apply(ms).values
        tables["table_lowres"] = lt.sort_values(["set_dataset", "set_train_fraction", "set_external", "variant"])
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            for ds, part in low.groupby("set_dataset"):
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                multi_ext = part.set_external.nunique() > 1
                for (v, ex), pv in part[part.set_crossfit_k > 1].groupby(["variant", "set_external"]):
                    pv = pv.sort_values("set_train_fraction")
                    ax.errorbar(pv.set_train_fraction * 100, pv["mean"] * 100, yerr=pv["std"].fillna(0) * 100, marker="o",
                                capsize=3, label=v + (f" [{ex}]" if multi_ext else ""))
                ax.set_xscale("log"); ax.set_xlabel("training data used (%)"); ax.set_ylabel("macro-F1 (%)")
                ax.set_title(f"{ds}: macro-F1 vs. training data"); ax.legend(fontsize=8); ax.grid(alpha=.3)
                fig.tight_layout(); fig.savefig(out / f"lowres_{ds}.png", dpi=200); plt.close(fig)
        except Exception as e:
            print("plot skipped:", e)

    xcols = [c for c in df.columns if c.startswith("extra_")]
    if xcols:                                  # cross-domain: full-data AND low-resource models
        gx = df[df[xcols].notna().any(axis=1)].groupby(keys, dropna=False)
        xt = gx.agg(seeds=("seed", "nunique")).reset_index()
        for c in xcols:
            xt[c] = gx[c].apply(ms).values
        tables["table_crossdomain"] = xt

    fcols = [c for c in ("faith_comprehensiveness_onto", "faith_comprehensiveness_random", "faith_comp_onto_minus_random",
                         "faith_sufficiency_onto", "reliance_acc_drop", "reliance_pred_change_rate", "reliance_mean_gate",
                         "hint_reliance_acc_drop", "hint_reliance_pred_change_rate") if c in df]
    if fcols:
        ft = g.agg(seeds=("seed", "nunique")).reset_index()
        for c in fcols:
            ft[c] = g[c].apply(lambda x: ms(x, pct=False) if "gate" in c else ms(x)).values
        tables["table_faithfulness"] = ft

    if "rule_fired" in df:
        rt = df[df.rule_fired.notna()].groupby(keys, dropna=False).agg(
            tau1=("rule_tau1", "median"), tau2=("rule_tau2", "median"), fired=("rule_fired", "mean"),
            activation_rate=("rule_rate", "mean"), fixed=("rule_fixed", "mean"), broken=("rule_broken", "mean")).reset_index()
        tables["table_rule"] = rt.round(4)

    ct = g.agg(added_params=("n_added_params", "median"), train_min=("train_time_s", lambda x: np.nanmean(x) / 60),
               ms_per_sample=("inference_ms_per_sample", "mean"), epochs=("epochs_run", "mean"),
               non_finite=("non_finite_steps", "sum")).reset_index()
    tables["table_cost"] = ct.round(3)

    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
        try:
            body = t.to_markdown(index=False)
        except Exception:          # tabulate not installed
            body = "```\n" + t.to_string(index=False) + "\n```"
        md.append(f"\n## {name}\n\n{body}")
    try:
        (out / "paper_tables.md").write_text("\n".join(md), encoding="utf-8")
    except Exception:
        pass
    try:
        with pd.ExcelWriter(out / "paper_tables.xlsx") as xw:
            df.to_excel(xw, sheet_name="runs", index=False)
            for name, t in tables.items():
                t.to_excel(xw, sheet_name=name[:31], index=False)
    except Exception as e:
        print("xlsx skipped:", e)
    print(f"{len(df)} runs aggregated -> {out}")
    print(tables["table_main"].to_string(index=False))


if __name__ == "__main__":
    main()
