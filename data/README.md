# Data

## `sst2/`

| File | Rows | Origin |
|---|---|---|
| `train.csv` | 60,614 | GLUE SST-2 training set without the development split below |
| `dev.csv` | 6,735 | 10% of the GLUE SST-2 training set, stratified, used for model selection and `q_min` |
| `test.csv` | 872 | official GLUE SST-2 development set (the GLUE test labels are not public) |

Columns: `sentence`, `label` (0 = negative, 1 = positive). The files are the exact splits used in the paper
(SHA-256 of `train.csv` starts with `a3de14f30a2ea6b0`, as recorded in `results/ablation_sst2_5seeds/ablation_tables/setup_info.json`).

## `external/vader_lexicon.txt`

The VADER lexicon (C. J. Hutto and E. Gilbert, ICWSM 2014; MIT License), downloaded unchanged from
<https://github.com/cjhutto/vaderSentiment>. SHA-256 starts with `ec636f884f36b5de`. Polarity-shifting entries
(no, not, but, very, …) are not merged into ESO because rules R1–R5 handle them.

## IMDb and TweetEval

Not stored here. `notebooks/00_prepare_data.ipynb` downloads them (Hugging Face `stanfordnlp/imdb` and
`cardiffnlp/tweet_eval`, configuration `sentiment`; if Hugging Face fails, the original Stanford archive and the TweetEval GitHub files) and creates the
development split of IMDb (10% of the training set, stratified). TweetEval uses its official splits.
