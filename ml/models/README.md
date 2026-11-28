# Pre-trained model

These files are a trained copy of the fraud model. Use them to run Athena without downloading the dataset or retraining.

| File | What it is | Used by |
| --- | --- | --- |
| `model.joblib` | LightGBM model, category encodings and feature list | model-server |
| `reference_stats.json` | Training-data distributions for drift checks | monitor-worker |
| `metrics.json` | Validation metrics and training parameters | The report and the README |

Athena's services read from `ml/artifacts/`, so copy the files there:

```bash
mkdir -p ml/artifacts && cp ml/models/model.joblib ml/models/reference_stats.json ml/models/metrics.json ml/artifacts/
```

**How it was trained:** `python ml/train.py --data ml/data --sample 0`, which uses the full IEEE-CIS training set with seed 42. Running the same command produces the same model.

**After you retrain:** copy the three new files from `ml/artifacts/` back into this folder and commit them, so the team gets the new version. `live_stream.csv` is **not** included: it contains raw Kaggle rows, which can't be redistributed. To get it, download the dataset and run `train.py`.
