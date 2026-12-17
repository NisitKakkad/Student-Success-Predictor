import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix



## Load and understand data

df = pd.read_csv('/Users/nisht/Tutorials/Machine-Learning/Student-Success-Predictor/data/student_data.csv')

print("Sample Data")
print(df.head())

print("Dataset Shape")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("Dataset Info")
print(df.info())

print("Summary Statistics")
print(df.describe(include='all'))

print("Missing Values")
print(df.isnull().sum())

## Pre-Processing data

# Encoding

le = LabelEncoder()

df["Internet"] = le.fit_transform(df["Internet"]) # yes = 1, no = 0
df["Passed"] = le.fit_transform(df["Passed"]) 

print("After Encoding")
print(df.head())

print("Data Types after encoding")
print(df.dtypes)


## Feature Scaling and Splitting data

features = ['StudyHours', 'Attendance', 'PastScore', 'SleepHours']
scaler = StandardScaler()

df_scaled = df.copy()

df_scaled[features] = scaler.fit_transform(df[features])

X = df_scaled[features] # Features
y = df_scaled["Passed"] # Outcome

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

## Training Model and making predictions

model = LogisticRegression()

model.fit(X_train, y_train)

joblib.dump({
    "model": model,
    "scaler": scaler
}, "student_success_predictor.joblib")

print("Model saved successfully!")

y_pred = model.predict(X_test)

## Model Evaluation and User Input

print("Classification Report")
print(classification_report(y_test, y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

print("---Predict Your Result---")

try:
    study_hours = float(input("Enter Your Study Hours: "))
    attendance = float(input("Enter Your Attendance: "))
    past_scores = float(input("Enter Your Past Scores: "))
    sleep_hours = float(input("Enter Your Sleep Hours: "))

    user_input_df = pd.DataFrame([{
        'StudyHours' : study_hours,
        'Attendance' : attendance,
        'PastScore' : past_scores,
        'SleepHours' : sleep_hours
    }])

    user_input_scaled = scaler.transform(user_input_df)

    prediction = model.predict(user_input_scaled)[0]

    result = "Pass" if prediction == 1 else "Fail"

    print(f"Prediction based on input: {result}")

except Exception as e:
    print("An Error Occurred", e)

