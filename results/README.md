# Results

| Folder | Experiments |
|---|---|
| `main/` | Main Kaggle runs: full data (`sst2`, `tweeteval`, `imdb`), low resource (`lowres_<dataset>_<01,05,10>pct`), and the first SST-2 ablations (`*_novader`, `*_nocrossfit`) |
| `main_logs/` | Queue logs of the two GPUs |
| `ablation_novader_tweeteval/` | Notebook 03: TweetEval 1% and 5% without VADER, with tables and paired tests in `ablation_tables/` |
| `ablation_sst2_5seeds/` | Notebook 04: seeds 100 and 2025 that complete the full-data SST-2 ablations to five seeds, with tables in `ablation_tables/` |

Each run is stored as `<setting>/<variant>/seed_<s>/`:

| File | Content |
|---|---|
| `metrics.json` | accuracy, macro-F1, AUC, ECE, classification report, confusion matrix, slices, ontology and evidence reliance, faithfulness (comprehensiveness, sufficiency, random-deletion control), cross-domain tests, training history, timing and parameter counts |
| `predictions.csv` | test text, gold label, final prediction, model prediction before R7, R7 flag, class probabilities, ontology margin, number of evidence spans, reliability, gate value and verbalised evidence |
| `predictions_extra_<target>.csv` | predictions on the cross-domain target (SST-2 → IMDb, IMDb → SST-2) |
| `explanations.jsonl` | explanation trace for each test item: prediction, confidence, R7 revision, ontology polarity, positive and negative evidence, reliability, and each evidence span with its polarity, modifiers and fired rules |

Files in a setting folder (`all_runs_*.csv`, `summary_mean_std_*.csv`, `significance*.json`) summarise its runs.
Variant names are explained in the main README. The folders `repro_*` hold the reproduction checks that notebooks 03 and 04
run before their new seeds.

Model checkpoints are not stored.
