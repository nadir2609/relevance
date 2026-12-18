# MoSE News Headline Relevance — team "garbage in gold out"

Binary classifier: is an Azerbaijani/Russian news headline relevant to science & education (1) or not (0). Metric: macro-F1.

## Best public submission
`subs/ens4_t26.csv` — public 0.83952.
`python src/predict.py --members xl0,mm0,mm1 --linear 0.25 --thr 0.26 --out ens4_t26.csv --dev cpu`
Mean of logits of the three encoders (weight 0.75 in total) plus the linear model (0.25):

| member | base model (licence) | params after vocab pruning |
|---|---|---|
| xl0 | FacebookAI/xlm-roberta-large (MIT) | 334.7M |
| mm0 | jhu-clsp/mmBERT-base (MIT) | 131.1M |
| mm1 | jhu-clsp/mmBERT-base, masked-LM adapted on train headlines (`mlm.py`), seed 1 | 131.1M |
| linear | TF-IDF word 1-2gram + char_wb 2-5gram, logistic regression (scikit-learn, BSD) | ~1.2M |

Total ≈ 598M parameters (< 1B limit). Threshold 0.26 on the blended probability (≈31.5% predicted positive).

## Pipeline (all scripts in `src/`)
1. `prepare.py` — normalisation, de-duplication of train headlines (one row per normalised title with mean label and row count), story-grouped folds (TF-IDF near-duplicate graph). Train only; nothing is fitted on test.
2. `train.py --split full` — fine-tunes an encoder. Vocabulary pruned to tokens that occur in train.csv (test tokens not seen in train map to `<unk>`), bf16 autocast, layer-wise LR decay, soft labels, sqrt(row count) sample weights, fixed seeds.
   - `xl0`: `--model xlm-roberta-large --epochs 2 --lr 1.5e-5`
   - `mm0`: `--model mmBERT-base --epochs 2 --lr 3e-5`
   - `mm1`: `python src/mlm.py --model mmBERT-base --epochs 3` then `--model mmBERT-base --epochs 2 --lr 3e-5 --seed 1 --init mlm_hold_mmBERT-base_l0.pt`
3. `linear_sub.py` — fits the linear member on train and writes `runs/test_linear.npy`.
4. `predict.py --members xl0,mm0 --linear 0.333 --thr 0.27 --out x.csv --dev cpu` — scores each test row independently from its own headline. Runs on CPU (RAM well under 10 GB).
5. `mlm.py` — optional masked-LM adaptation on train headlines (used by later experiments).

Validation: `--split hold` trains on folds ≠ {2,5} after removing every training headline whose stemmed TF-IDF cosine to a holdout headline is > 0.5. Holdout unweighted macro-F1 has tracked the public LB within ~0.003.

## Environment
Python 3.12, torch 2.11 (cu128), transformers 5.27, scikit-learn, pandas, peft (Qwen experiment only). `uv venv --python 3.12 .venv` then
`uv pip install torch --index-url https://download.pytorch.org/whl/cu128` and `uv pip install transformers pandas scikit-learn sentencepiece protobuf tiktoken peft`.
Training: RTX 5060 8 GB — xl0 ≈ 22 min, mm0 ≈ 15 min. Set `USE_HUB_KERNELS=NO` (done in prepare.py).

No external labelled data, no LLM labels, no test-set fitting.
