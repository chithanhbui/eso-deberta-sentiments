# Rating study of the explanation traces (Section V-G, Fig. 8)

| File | Content |
|---|---|
| `rating_form_blank.xlsx` | The form given to the raters (instructions sheet and 110 items; in Vietnamese) |
| `rating_key.csv` | Item key: dataset, source run and row, gold label, prediction, confidence, control flag, fired rules, ontology polarity |
| `ratings_rater_A_human.xlsx` | Ratings of rater A, a lecturer in information technology who is not an author |
| `ratings_rater_B_llm.xlsx` | Ratings of rater B, a general-purpose large language model (December 2026) given the same instructions and items; its comments are marked `[AI]` |
| `analyze_heval.py` | Loading of the forms, quadratic-weighted κ, Krippendorff's α, Cohen's κ, bootstrap intervals |
| `final_stats.py` | All statistics reported in the paper; writes `final_stats.json` |
| `note_codes.json` | Manual coding of the comments of rater A on the analysed items (51 of the 67 test items carry a comment): `N` named entities or context-neutral words listed as evidence (26), `G` negation missed, out of scope or spurious (16), `P` pragmatics such as sarcasm, news or advertising (9); `T`, `M` and `W` are minor categories not reported in the paper |

Design: 100 test items (50 SST-2, 50 TweetEval; correctly and incorrectly classified) and 10 control items whose evidence
spans were replaced by random words of the same text with random polarities, presented in random order. Each item asks
for the rater's own label, four ratings on a 1–5 scale (C1 correctness, C2 completeness, C3 support for the prediction,
C5 understandability) and a judgement of negation and contrast handling (C4).

Known issue: in the form returned by rater A, the ratings of items E075–E110 are shifted by one or two rows relative to
their items (a transcription error), and the ratings of E063 duplicate those of E066. `final_stats.py` therefore uses
rater A only for E001–E074 without E063 (67 test items and 6 controls); rater B is used on all items, and agreement is
computed on the common 67 test items.
