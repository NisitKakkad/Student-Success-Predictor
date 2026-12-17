import pandas as pd
from sklearn.preprocessing import LabelEncoder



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
