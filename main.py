import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

y_pred = model.predict(X_test)

