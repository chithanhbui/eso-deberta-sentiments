"""Recomputes every significance test and analysis/significance/table_headline.csv from results/main.

Usage (from the repository root):  python analysis/run_significance.py
Same procedure as the significance cell of notebooks/02_analysis.ipynb (10,000 bootstrap resamples)."""
import glob, json, os, subprocess, sys
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # repository root
ALL = str(ROOT / "results" / "main"); OUT = str(ROOT / "analysis" / "significance"); CODE = str(ROOT / "code")

def sig(runs, ref, cands, tag, extra=()):
    out = f"{OUT}/significance_{tag}.json"
    r = subprocess.run([sys.executable, f"{CODE}/significance.py", "--runs", runs, "--ref", ref, "--cand", *cands,
                        "--out", out, "--n_boot", "10000", *extra], capture_output=True, text=True)
    open(f"{OUT}/significance_{tag}.txt", "w").write(r.stdout + r.stderr)
    return out if os.path.exists(out) else None

SIG = []
for d in sorted(glob.glob(f"{ALL}/*")):
    name = os.path.basename(d)
    if not os.path.isdir(f"{d}/baseline") or name.startswith("smoke"):
        continue
    cands = sorted(os.path.basename(x) for x in glob.glob(f"{d}/*") if os.path.isdir(x) and os.path.basename(x) not in ("baseline", "_resume"))
    SIG.append((name, "in-domain", sig(d, "baseline", cands, name)))
    for xf in sorted({os.path.basename(x) for x in glob.glob(f"{d}/baseline/seed_*/predictions_extra_*.csv")}):
        xn = xf[len("predictions_extra_"):-4]
        SIG.append((name, f"cross-domain -> {xn}", sig(d, "baseline", cands, f"{name}_cross_{xn}", ["--pred_file", xf])))
for abl, label in [(d, "VADER") for d in sorted(glob.glob(f"{ALL}/*_novader"))] + [(d, "cross-fitting") for d in sorted(glob.glob(f"{ALL}/*_nocrossfit"))]:
    full = abl.rsplit("_", 1)[0]
    for v in sorted(os.path.basename(x) for x in glob.glob(f"{abl}/*") if os.path.isdir(x) and not x.endswith("_resume")):
        if os.path.isdir(f"{full}/{v}"):
            tag = f"ablation_{label.replace('-', '')}_{os.path.basename(full)}_{v}"
            SIG.append((os.path.basename(full), f"+{label} ({v})", sig(abl, v, [v], tag, ["--cand_runs", full])))
            for xf in sorted({os.path.basename(x) for x in glob.glob(f"{abl}/{v}/seed_*/predictions_extra_*.csv")}):
                xn = xf[len("predictions_extra_"):-4]
                SIG.append((os.path.basename(full), f"+{label} ({v}) cross-domain -> {xn}",
                            sig(abl, v, [v], f"{tag}_cross_{xn}", ["--cand_runs", full, "--pred_file", xf])))
rows = []
for setting, test, f in SIG:
    if not f:
        continue
    for cand, r in json.load(open(f)).items():
        e = r["ensemble"]
        rows.append(dict(setting=setting, test=test, variant=cand, seeds=len(r["seeds"]),
                         dF1_mean=round(100 * r["mean_delta_f1"], 2), dF1_sd=round(100 * r["std_delta_f1"], 2),
                         wins=r["wins"], t_test_p=r.get("paired_t_p"), wilcoxon_p=r.get("wilcoxon_p"),
                         ens_dF1=round(100 * e["delta"], 2), ens_lo=round(100 * e["ci95"][0], 2), ens_hi=round(100 * e["ci95"][1], 2),
                         mcnemar_p=e["mcnemar_p"], mcnemar_p_holm=e.get("mcnemar_p_holm", e["mcnemar_p"])))
H = pd.DataFrame(rows); H.to_csv(f"{OUT}/table_headline.csv", index=False)
print(len(H), "comparisons")
