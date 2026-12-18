# MoSE – News Headline Relevance Classification

Team **garbage in gold out**. Predicts whether an Azerbaijani/Russian headline was selected as relevant to science and education (1) or not (0). Metric: macro-F1.

The competition data is **not** in this repository (the rules forbid publishing it). Put `train.csv` and `test.csv` in `data/`.

## Solution
Average of the logits of several fine-tuned encoders (total weight 0.75) and a TF-IDF logistic regression (weight 0.25), followed by a fixed threshold.

| Member | Base model | Licence | Parameters |
|---|---|---|---|
| xl0 | FacebookAI/xlm-roberta-large | MIT | 334.7M |
| xl1 | xlm-roberta-large, first adapted by masked-LM on train headlines | MIT | 334.7M |
| xl2 | same as xl1, different seed | MIT | 334.7M |
| mm0 | jhu-clsp/mmBERT-base | MIT | 131.1M |
| mm1 | mmBERT-base, first adapted by masked-LM on train headlines | MIT | 131.1M |
| md0 | microsoft/mdeberta-v3-base | MIT | 111.7M |
| linear | word 1–2-gram + character 2–5-gram TF-IDF, logistic regression | scikit-learn, BSD | 0.4M |

Multilingual encoders are mostly vocabulary embeddings, so each one is pruned to the tokens that occur in `train.csv`. `predict.py` adds up the parameters of every member and stops if they reach 1 billion.

## Submissions
| File | Members | Threshold | Public score |
|---|---|---|---|
| **ens5x2_t28.csv** (final pick 1) | xl1, xl2, mm1, md0, linear (913M) | 0.28 | **0.84200** |
| ens5_t28.csv (final pick 2) | xl0, xl1, mm0, mm1, linear (932M) | 0.28 | 0.83978 |
| ens4_t27.csv | xl0, mm0, mm1, linear (597M) | 0.27 | 0.83969 |
| ens5md_t28.csv | xl0, xl1, mm1, md0, linear (913M) | 0.28 | 0.83908 |

## Reproduce
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements.txt
python src/dl.py            # downloads the base models into models/
python src/prepare.py 0.5   # de-duplicates train headlines, builds story-grouped folds

# masked-LM adaptation (uses only the non-holdout part of train.csv)
python src/mlm.py --model mmBERT-base --epochs 3
python src/mlm.py --model xlm-roberta-large --epochs 2 --lr 3e-5 --bs 64

# final members, trained on all of train.csv
python src/train.py --split full --tag xl0 --model xlm-roberta-large --epochs 2 --lr 1.5e-5
python src/train.py --split full --tag xl1 --model xlm-roberta-large --epochs 2 --lr 1.5e-5 --seed 1 --init mlm_hold_xlm-roberta-large_l0.pt
python src/train.py --split full --tag xl2 --model xlm-roberta-large --epochs 2 --lr 1.5e-5 --seed 2 --init mlm_hold_xlm-roberta-large_l0.pt
python src/train.py --split full --tag mm0 --model mmBERT-base --epochs 2 --lr 3e-5
python src/train.py --split full --tag mm1 --model mmBERT-base --epochs 2 --lr 3e-5 --seed 1 --init mlm_hold_mmBERT-base_l0.pt
python src/train.py --split full --tag md0 --model mdeberta-v3-base --epochs 2 --lr 3e-5
python src/linear_fit.py
```

Inference (CPU):
```bash
python src/predict.py --members xl1,xl2,mm1,md0 --linear 0.25 --thr 0.28 --out ens5x2_t28.csv --dev cpu --nocache   # final pick 1
python src/predict.py --members xl0,xl1,mm0,mm1 --linear 0.25 --thr 0.28 --out ens5_t28.csv --dev cpu --nocache     # final pick 2
```

## Validation
- 356,779 rows contain 198,820 distinct headlines, and outlets repeat the same story. Headlines are grouped into stories by near-duplicate similarity; folds 2 and 5 are the holdout.
- Training headlines with stemmed TF-IDF cosine > 0.5 to any holdout headline are removed, so the holdout only contains unseen stories.
- Ensemble members, weights and the threshold are chosen on this holdout (`src/ens_hold.py`). The final picks use the 0.28 threshold it gives for a 2x XLM-R + 2 base encoders + linear blend. The two-seed XLM-R variant in ens5x2 was not itself scored on the holdout.
- Some earlier submissions used thresholds probed on the public leaderboard or matched to the predicted positive rate; those files are not final picks.
- `--split hold` trains and scores any single configuration on it.

Holdout macro-F1 (mean of row-weighted and unweighted):

| Model | Score |
|---|---|
| TF-IDF + logistic regression | 0.8213 |
| mDeBERTa-v3-base | 0.8396 |
| mmBERT-base / with masked-LM | 0.8404 / 0.8427 |
| XLM-R-large / with masked-LM | 0.8416 / 0.8444 |
| Qwen3-0.6B, LoRA (not used) | 0.8251 |
| xl + xl-MLM + mm + mm-MLM + linear | 0.8502 |
| xl + xl-MLM + mm-MLM + mDeBERTa + linear | 0.8509 |

Tried and rejected: neighbour-smoothed labels, lower-casing.

## Rules checklist
- Nothing is fitted on `test.csv`; vocabularies, TF-IDF, models, weights and the final threshold come from `train.csv`. Each test row is scored from its own headline only.
- No external datasets, no LLM-generated labels, no manual labelling or corrections.
- Generative AI (Claude) was used to write code and run experiments.
- Fixed seeds. GPU kernels are not bit-exact, so retraining gives statistically equivalent, not identical, weights.

## Environment and runtime
Windows 11, Python 3.12, RTX 5060 8 GB, i5-14400F. Training: 15–22 min per encoder normally (xl1 and xl2 took 40-50 min with GPU memory nearly full).

CPU inference, measured on the i5-14400F with nothing else running, first 2,000 test rows, ens5_t28 (932M; ens5x2_t28 is slightly smaller, at 913M):
- peak RAM 4.7 GB (limit 10 GB); members are loaded one at a time;
- 606 s without de-duplication, about 3.3 rows/s;
- labels match the GPU run on 1,999 of 2,000 rows (floating-point differences at the threshold).

Final pick 1, ens5x2_t28 (913M), first 600 test rows on CPU: 202 s including model loading, peak RAM 4.75 GB, 0 of 600 labels differ from the submitted file.

Only 28,759 of the 45,808 test headlines are distinct, so `predict.py` computes each distinct headline once. This does not change any prediction (checked: 0 of 45,808 labels differ). Estimated full CPU run: about 2.5 hours, extrapolated from the figures above, not measured end to end. On the GPU it takes under 2 minutes. int8 quantisation doubled the speed but flipped 4-11% of labels, so it is not used.
