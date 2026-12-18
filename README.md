# Ranking search results

I started with a simple question. If the same listing appears twice in a day, what can the second appearance tell us about the first one?

The tricky part is that the entire result page can change. A listing may get a lower predicted click probability (pCTR) just because it now appears next to stronger alternatives. When two searches share several listings, I can compare the change for one listing with the change for its neighbors. That comparison is the main idea behind the last stage of this model.

The final run scored **0.33105623 NDCG@10** on the external evaluation. The test file contains 979,632 candidates across 29,368 searches. The labels for that evaluation aren't part of this repository.

## Rebuild the original submission

If you want to check the result, start here. You'll need the original `sample_submission.csv` in a local `data/` directory. The two ID columns are enough. Keep them as strings.

I used Python 3.13.7 on Windows. From the repository root in PowerShell, run

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-replay.txt
python run.py replay
```

This writes `runs/replay/submission.csv` in the same row order as the template. No GPU or training data is needed.

For the compact top ten, put the original `test.csv.gz` and the trusted `pack_submission.py` from the dataset next to the template. The following command runs that script locally.

```powershell
python run.py replay --pack
Get-FileHash runs/replay/submission-top10.txt
```

The SHA-256 of my original packed file on Windows is `7016fff494eddb4032667bcc143d7f0d86896f58ea65ce33380447935c728e10`. Line endings can change the file hash on other systems.

Replay reads `model/reference.npz`. It contains the base score, two adjustments, two eligibility masks and a fingerprint of the ordered candidate keys. The code checks the keys, recomputes the blend and restores the template order. The snapshot is specific to these candidates. It contains no query text, listing IDs or target labels.

## Train from scratch

Add `train.csv` and `test.csv` to `data/`. Gzipped inputs also work. If both versions exist, the loader reads the plain CSV first. You can point every command at another folder with `--data`.

```powershell
python -m pip install -r requirements.txt
python -m preprocessing.eda
python run.py train --device gpu --pack
```

The EDA command is optional. It prints daily counts, missing values, the share of repeated impressions and the NDCG@10 of raw pCTR on the labeled rows. The metric uses linear gains and skips searches with no positive target.

I trained CatBoost and XGBoost on an NVIDIA GPU. LightGBM runs on the CPU. Use `--device cpu` if you don't have CUDA. Omit `--pack` if you only need the CSV. Training never reads the reference snapshot.

A new run writes to `runs/train/`. To try another blend without fitting the trees again, edit [blend.py](model/blend.py) and run

```powershell
python run.py replay --snapshot runs/train/predictions.npz --output runs/reblended
```

Seeds, model parameters and the order of the 117 input features live in [config.py](model/config.py). A fresh fit can move a few listings around, especially on GPU. Use the reference snapshot for a byte-for-byte comparison with the original submission.

## How the ranking works

**Start with the search.** The model compares price, pCTR, recency and browsing history with the other candidates in the same search. For text I use word and character TF-IDF, BM25 and Ridge. I also connect queries that bring up the same listings. I keep up to five neighboring queries after checking overlap and numbers in the query. This helps avoid expanding a query for one model number into a different one.

**Match the frequency of repeats.** In the training data, roughly 26–29% of rows belong to listings seen more than once that day. In the test data it's 13–15%. I split training searches into three buckets and compute intraday features inside each bucket. I repeat this with three different assignments and average the predictions. Test searches stay together.

**Combine six scores.** [The base ensemble](model/ensemble.py) uses a custom LightGBM objective, XE-NDCG, QuerySoftMax, YetiRank, XGBoost ranking and an expected-gain estimate from two binary classifiers. Each score is standardized within its search before averaging, so a model with a wider output range doesn't dominate the order.

**Adjust a subset of rows.** [The specialist models](model/specialists.py) compare two fits, one with the extra signals and one with just the shared context. Their difference in log odds estimates how much the extra information changes the prediction. Repeats cover 14.47% of test rows. Matched pairs cover 7.03% and can overlap with repeats. In those cases I reduce the repeat weight to avoid counting the same signal twice.

This is a batch ranking setup. Some features use later appearances in the same unlabeled day. An online system would need to replace those features. The history adjustments also assume the original day numbering, with training on days 0–4 and inference on days 8–12.

## Where to look

[The feature pipeline](preprocessing/pipeline.py) shows the order of operations. The underlying [feature modules](preprocessing/features/) separate search context, text, time gaps, sessions, relevance, target encoding and search pairs. [The entry point](run.py) handles key alignment, training, replay and export.

To run the checks for ranking, partitioning and submission alignment, install `pytest` and run `python -m pytest -q`.
