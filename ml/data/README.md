# Dataset (not committed to Git)

We use the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset. The competition rules don't allow redistributing it, so **every teammate downloads their own copy** with their own Kaggle account. Don't share the CSVs, and don't commit them.

You only need the dataset to train, to run the notebooks, or to replay orders with `scripts/stream_transactions.py`. To run the app, the pre-trained model in [`ml/models/`](../models/) is enough.

## One-time setup

1. **Accept the rules:** sign in to Kaggle, open the [competition page](https://www.kaggle.com/competitions/ieee-fraud-detection), go to the **Rules** tab and accept them. If you skip this, the download fails with a 403 error.
2. **Create an API token:** on Kaggle, go to **Settings → API → Create New Token**. This downloads a file called `kaggle.json`.
3. **Put the token in place** and make it private to you:

   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   # On WSL, the Windows Downloads folder is /mnt/c/Users/<your-windows-user>/Downloads/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```

   The token works like a password. Never commit it or share it.

4. **Install the Kaggle CLI** inside the project's virtual environment:

   ```bash
   pip install kaggle
   ```

## Download

From the repo root:

```bash
kaggle competitions download -c ieee-fraud-detection -p ml/data
unzip ml/data/ieee-fraud-detection.zip -d ml/data
```

You should now have these files:

- `ml/data/train_transaction.csv` (about 650 MB: 590,540 orders, 394 columns, label `isFraud`)
- `ml/data/train_identity.csv` (device and network details, joined on `TransactionID`)

The `test_*.csv` files have no labels, and we don't use them.

All of these files are listed in `.gitignore`. Run `git status` to confirm none of them show up.
