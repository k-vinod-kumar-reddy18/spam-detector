# 🛡️ SpamGuard AI

A Streamlit web app that detects spam in SMS / email messages. Three models (Multinomial Naive Bayes,
Logistic Regression, Linear SVM) are trained on `data/spam.csv`, compared, and the best one (by F1-score)
is saved and used by the app. No pre-existing `.pkl` file is used.

## Features
| Page | What it does |
|---|---|
| Dashboard | Dataset totals, spam/ham counts, spam %, model summary, interactive charts |
| Spam Detection | Enter a message, click Predict, see Spam/Ham (+ confidence if the model supports it) |
| Batch Prediction | Upload a CSV, predict all rows, view a table, download results as CSV |
| Data Analytics | Class distribution, common spam/ham words, message-length distribution |
| Model Performance | Accuracy / precision / recall / F1 for all 3 models, confusion matrices, best model highlighted |
| About Project | Overview, dataset, algorithms, technologies, workflow |

## Folder structure
```
SpamGuard_AI/
├── app.py                  # Streamlit entry point + sidebar navigation
├── requirements.txt
├── README.md
├── .streamlit/config.toml  # theme
├── data/
│   ├── spam.csv            # original dataset
│   └── sample_batch.csv    # tiny CSV for trying Batch Prediction
├── models/                 # created by training
│   ├── best_spam_classifier.joblib
│   └── metrics.json        # real test-set results shown in the app
├── src/
│   ├── config.py           # paths, colours, constants
│   ├── preprocessing.py    # loading, cleaning, text preprocessing
│   ├── train_model.py      # TF-IDF, train/compare 3 models, save best
│   ├── predict.py          # single + batch prediction, input validation
│   ├── analytics.py        # chart / table helpers
│   └── ui.py               # CSS theme and card components
└── views/                  # one file per page
```

## Setup and run (Windows PowerShell)
```powershell
cd path\to\SpamGuard_AI

python -m venv venv
.\venv\Scripts\Activate.ps1
# If activation is blocked, run once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip
pip install -r requirements.txt

# (Optional) retrain - a trained model is already included
python -m src.train_model

streamlit run app.py
```
Open http://localhost:8501 if it does not open automatically.

If `models/` is empty or deleted, the app shows a **Train model** button that trains from `data/spam.csv`.

## Notes
* Batch CSV: any column name works; you choose the message column after upload (`message`, `text`, `v2`… are auto-selected).
* Linear SVM has no probability output, so when it is the best model the app shows a *decision margin*
  instead of a confidence percentage (and says so). Naive Bayes / Logistic Regression would show a probability.
* All metrics in the app come from `models/metrics.json`, written by the training script on a held-out 20% test set.
* If you change `data/spam.csv`, re-run `python -m src.train_model`.
