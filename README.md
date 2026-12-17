# 🎓 Student Success Predictor

A beginner machine learning project that predicts whether a student will **pass or fail** using logistic regression.

## Features

- Loads and explores the dataset (shape, info, summary statistics, missing values)
- Encodes categorical columns with `LabelEncoder`
- Scales numeric features with `StandardScaler`
- Trains a `LogisticRegression` model on an 80/20 train-test split
- Shows a classification report and confusion matrix heatmap
- Saves the model and scaler with `joblib`
- Predicts a result from your own input in the terminal

## Model Inputs

| Column | Description |
|---|---|
| `StudyHours` | Study hours |
| `Attendance` | Attendance score |
| `PastScore` | Previous score |
| `SleepHours` | Sleep hours |

**Target:** `Passed` (Yes/No). The dataset also has an `Internet` column, which the model doesn't use.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib

## Project Structure

```
student-success-predictor/
├── data/
│   └── student_data.csv
├── main.py
├── requirements.txt
└── README.md
```

## Getting Started

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install pandas numpy scikit-learn matplotlib seaborn joblib
python main.py
```

Close the confusion matrix window to continue to the prediction prompts.

## Limitations

The dataset has only 20 rows, so the test set is just 4 students. Treat the scores as a demonstration, not a measure of real-world accuracy.
