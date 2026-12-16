"""Analyse the human evaluation of ESO explanation traces.

Usage (after both raters have finished; download the Sheet as .xlsx):
    python analyze_heval.py --form Phieu_cham_giai_thich_ESO.xlsx --key Khoa_phieu_cham_ESO.csv --out heval_results
With the two separate forms returned by the raters (Phieu_cham_ESO_Nguoi_cham_A/B.xlsx):
    python analyze_heval.py --form_a Phieu_cham_ESO_Nguoi_cham_A.xlsx --form_b Phieu_cham_ESO_Nguoi_cham_B.xlsx --key Khoa_phieu_cham_ESO.csv
Needs pandas, numpy, openpyxl; scipy is optional (Mann-Whitney test for the control items).
"""
import argparse, json, os
import numpy as np
import pandas as pd

SCORES = ["C1", "C2", "C3", "C5"]
NAMES = {"C1": "Polarity correctness", "C2": "Completeness", "C3": "Support for the prediction", "C5": "Understandability"}


def load_rater(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet, dtype=str)
    df = df[df["ID"].notna() & df["ID"].str.match(r"E\d{3}")].set_index("ID")
    col = lambda prefix: next(c for c in df.columns if str(c).startswith(prefix))   # headers differ slightly between form versions
    out = pd.DataFrame(index=df.index)
    for k in SCORES:
        out[k] = pd.to_numeric(df[col(k + " ")].str.strip(), errors="coerce")       # dropdown values may arrive as text
    out["C4"] = df[col("C4")].str.strip()
    out["label"] = df[col("Nhãn")].str.strip()
    return out


def kripp_alpha(a, b, metric="interval"):
    """Krippendorff's alpha for two coders; units with one missing value are dropped (pairable values only)."""
    m = ~(np.isnan(a) | np.isnan(b))
    x = np.concatenate([a[m], b[m]])
    if len(x) < 4 or np.all(x == x[0]):
        return np.nan
    vals = np.unique(x)
    if metric == "interval":
        d = lambda c, k: (c - k) ** 2
    else:                                   # ordinal: squared cumulative frequency between ranks
        n_c = {v: np.sum(x == v) for v in vals}
        def d(c, k):
            lo, hi = sorted((c, k))
            s = sum(n_c[v] for v in vals if lo <= v <= hi) - (n_c[lo] + n_c[hi]) / 2
            return s ** 2
    D_o = np.mean([d(p, q) for p, q in zip(a[m], b[m])])
    n = len(x)
    D_e = sum(d(p, q) for i, p in enumerate(x) for j, q in enumerate(x) if i != j) / (n * (n - 1))
    return 1 - D_o / D_e


def qwk(a, b):
    m = ~(np.isnan(a) | np.isnan(b)); a, b = a[m], b[m]
    den = a.var() + b.var() + (a.mean() - b.mean()) ** 2
    return np.nan if den == 0 else 1 - np.mean((a - b) ** 2) / den


def cohen(a, b):
    m = pd.notna(a) & pd.notna(b); a, b = np.asarray(a[m]), np.asarray(b[m])
    if len(a) == 0:
        return np.nan
    po = np.mean(a == b); cats = np.union1d(a, b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def boot_ci(v, n_boot=5000, seed=0):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    r = np.random.default_rng(seed)
    bs = r.choice(v, (n_boot, len(v))).mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--form"); ap.add_argument("--form_a"); ap.add_argument("--form_b")
    ap.add_argument("--sheet_a", default="Người chấm A"); ap.add_argument("--sheet_b", default="Người chấm B")
    ap.add_argument("--key", required=True); ap.add_argument("--out", default="heval_results")
    a_ = ap.parse_args()
    A = load_rater(a_.form_a or a_.form, a_.sheet_a); B = load_rater(a_.form_b or a_.form, a_.sheet_b)
    key = pd.read_csv(a_.key, encoding="utf-8-sig").set_index("id")
    key["control"] = key["control"].astype(str).str.lower().eq("true")
    key["prediction_correct"] = key["prediction_correct"].astype(str).str.lower().eq("true")
    os.makedirs(a_.out, exist_ok=True)
    ids = key.index
    A, B = A.reindex(ids), B.reindex(ids)
    real = ~key["control"]
    rep, rows = {}, []
    rep["n_items"] = int(len(ids)); rep["n_rated"] = {"A": int(A["C1"].notna().sum()), "B": int(B["C1"].notna().sum())}

    # 1) explanation quality on the real items (mean of the two raters per item)
    for k in SCORES:
        mean_item = pd.concat([A[k], B[k]], axis=1).mean(axis=1)
        r = dict(criterion=f"{k} {NAMES[k]}")
        v = mean_item[real]
        r["mean"], r["sd"] = v.mean(), v.std()
        r["ci_low"], r["ci_high"] = boot_ci(v)
        for ds in ("SST-2", "TweetEval"):
            r[f"mean_{ds}"] = mean_item[real & (key["dataset"] == ds)].mean()
        r["mean_correct_pred"] = mean_item[real & key["prediction_correct"]].mean()
        r["mean_wrong_pred"] = mean_item[real & ~key["prediction_correct"]].mean()
        a, b = A.loc[real, k].to_numpy(float), B.loc[real, k].to_numpy(float)
        m = ~(np.isnan(a) | np.isnan(b))
        r["n_pairs"] = int(m.sum()); r["exact_agree"] = np.mean(a[m] == b[m]); r["within1"] = np.mean(np.abs(a[m] - b[m]) <= 1)
        r["qwk"] = qwk(a, b); r["alpha_interval"] = kripp_alpha(a, b, "interval"); r["alpha_ordinal"] = kripp_alpha(a, b, "ordinal")
        # control items: degraded explanations should score lower
        r["mean_controls"] = mean_item[key["control"]].mean()
        try:
            from scipy.stats import mannwhitneyu
            r["p_controls_lower"] = mannwhitneyu(mean_item[key["control"]].dropna(), v.dropna(), alternative="less").pvalue
        except Exception:
            r["p_controls_lower"] = np.nan
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{a_.out}/table_quality.csv", index=False)

    # 2) negation / contrast handling (C4) on real items
    c4 = {}
    for who, R in (("A", A), ("B", B)):
        s = R.loc[real, "C4"]; app = s.isin(["Đúng", "Sai"])
        c4[f"share_correct_{who}"] = (s[app] == "Đúng").mean(); c4[f"n_applicable_{who}"] = int(app.sum())
    both = pd.concat([A.loc[real, "C4"], B.loc[real, "C4"]])
    both_app = both[both.isin(["Đúng", "Sai"])]
    c4["share_correct_pooled"] = (both_app == "Đúng").mean()
    rules = key.loc[real, "rules_fired"].fillna("")
    with_rule = rules.str.contains("R1|R4|R5|R6")
    for name, mask in (("items_with_R1_R4_R5_R6", with_rule), ("items_without", ~with_rule)):
        s = pd.concat([A.loc[real & mask.reindex(ids, fill_value=False), "C4"], B.loc[real & mask.reindex(ids, fill_value=False), "C4"]])
        s = s[s.isin(["Đúng", "Sai"])]; c4[f"share_correct_{name}"] = (s == "Đúng").mean() if len(s) else np.nan
    c4["kappa"] = cohen(A.loc[real, "C4"], B.loc[real, "C4"])
    rep["C4"] = c4

    # 3) raters' own labels: against gold and against the model
    lab = {}
    for who, R in (("A", A), ("B", B)):
        l = R.loc[real, "label"]; ok = l.notna()
        lab[f"acc_vs_gold_{who}"] = (l[ok] == key.loc[real, "gold"][ok]).mean()
        lab[f"agree_with_model_{who}"] = (l[ok] == key.loc[real, "prediction"][ok]).mean()
    lab["kappa_AB"] = cohen(A.loc[real, "label"], B.loc[real, "label"])
    rep["labels"] = lab
    rep["controls_flagged"] = int(key["control"].sum())
    json.dump(rep, open(f"{a_.out}/summary.json", "w"), indent=2, ensure_ascii=False, default=float)

    # 4) paper-ready text table
    lines = ["| Criterion | Mean (95% CI) | SST-2 | TweetEval | Correct / wrong pred. | Controls | QWK | α (interval) | Within ±1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append(f"| {r['criterion']} | {r['mean']:.2f} ({r['ci_low']:.2f}–{r['ci_high']:.2f}) | {r['mean_SST-2']:.2f} | "
                     f"{r['mean_TweetEval']:.2f} | {r['mean_correct_pred']:.2f} / {r['mean_wrong_pred']:.2f} | {r['mean_controls']:.2f} | "
                     f"{r['qwk']:.2f} | {r['alpha_interval']:.2f} | {100 * r['within1']:.0f}% |")
    lines.append("")
    lines.append(f"C4 negation/contrast handled correctly: {100 * c4['share_correct_pooled']:.1f}% of applicable judgements "
                 f"(κ = {c4['kappa']:.2f}).")
    lines.append(f"Rater labels vs gold: A {100 * lab['acc_vs_gold_A']:.1f}%, B {100 * lab['acc_vs_gold_B']:.1f}%; κ(A,B) = {lab['kappa_AB']:.2f}.")
    open(f"{a_.out}/table_quality.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
