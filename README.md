# SpamGuard AI – Spam Message Detection System

SpamGuard AI is a machine learning-based web application that detects whether an SMS or email message is **Spam** or **Ham (Not Spam)**. Built using Python and Streamlit, the application trains and compares three machine learning algorithms and automatically selects the best-performing model based on F1-score.

The selected model is saved and used for predictions through an interactive web interface.

## Features

| Page                  | Description                                                                                                                         |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Dashboard**         | Displays dataset statistics, spam and ham counts, spam percentage, model summary, and interactive charts.                           |
| **Spam Detection**    | Enter an SMS or email message and predict whether it is Spam or Ham. Displays confidence when supported by the selected model.      |
| **Batch Prediction**  | Upload a CSV file, select the message column, predict multiple messages, view results, and download predictions as a CSV file.      |
| **Data Analytics**    | Visualizes class distribution, common spam and ham words, and message-length distribution.                                          |
| **Model Performance** | Compares Accuracy, Precision, Recall, and F1-score for all three models, including confusion matrices and the best-model highlight. |
| **About Project**     | Explains the project, dataset, algorithms, technologies, and workflow.                                                              |

## Machine Learning Models

SpamGuard AI trains and compares the following algorithms:

1. **Multinomial Naive Bayes**
2. **Logistic Regression**
3. **Linear Support Vector Machine (SVM)**

The training process uses TF-IDF for text feature extraction. The best-performing model is selected based on its F1-score and saved for future predictions.

No pre-existing model file is required for training.

## Project Workflow

1. Load the SMS spam dataset from `data/spam.csv`.
2. Clean and preprocess the message text.
3. Convert text into numerical features using TF-IDF.
4. Split the dataset into training and testing sets.
5. Train the three machine learning algorithms.
6. Evaluate and compare their performance.
7. Select the best model based on F1-score.
8. Save the selected model and evaluation metrics.
9. Use the trained model for single-message and batch predictions.

## Technologies Used

- **Programming Language:** Python
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-learn
- **Text Feature Extraction:** TF-IDF
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Plotly
- **Model Serialization:** Joblib

## Project Structure

```text
SpamGuard_AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── spam.csv
│   └── sample_batch.csv
│
├── models/
│   ├── best_spam_classifier.joblib
│   └── metrics.json
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   ├── analytics.py
│   └── ui.py
│
└── views/
    ├── __init__.py
    ├── dashboard.py
    ├── detection.py
    ├── batch.py
    ├── data_analytics.py
    ├── performance.py
    └── about.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/k-vinod-kumar-reddy18/spam-detector.git
```

### 2. Navigate to the project directory

```bash
cd spam-detector
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the application in your browser:

[**http://localhost:8501**](http://localhost:8501)

## Training the Model

A trained model is included in the project. Therefore, retraining is optional.

To train and compare all three models again, run:

```bash
python -m src.train_model
```

The training script saves the best-performing classifier and its evaluation metrics in the `models/` directory.

If the `models/` directory is empty or the saved model is missing, the application also provides a **Train Model** button.

## Dataset

The project uses the SMS spam dataset stored in:

```text
data/spam.csv
```

A sample CSV file is also provided for testing batch predictions:

```text
data/sample_batch.csv
```

## Model Evaluation

The application evaluates all three models using the following metrics:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of predicted spam messages that are actually spam.
- **Recall:** Proportion of actual spam messages correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Displays correct and incorrect predictions for each class.

Evaluation metrics are generated using a held-out 20% test set and stored in `models/metrics.json`.

## Important Notes

- In batch prediction, users can select the message column from the uploaded CSV. Common column names such as `message`, `text`, and `v2` are automatically considered.
- Linear SVM does not provide probability estimates by default. When it is selected as the best model, the application displays a decision margin instead of a confidence percentage.
- Naive Bayes and Logistic Regression can provide probability-based confidence scores.
- If the dataset is modified, retrain the models to update the saved classifier and evaluation metrics.

## Future Improvements

- Deploy the application to a cloud platform.
- Support additional text datasets and languages.
- Improve prediction performance with additional feature engineering.
- Add more machine learning and deep learning models.

---

*SpamGuard AI – Machine Learning Based Spam Message Detection.*







