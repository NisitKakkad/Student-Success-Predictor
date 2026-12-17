import pandas as pd



# Load and understand data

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