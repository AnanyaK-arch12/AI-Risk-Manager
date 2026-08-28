import pandas as pd

df=pd.read_csv("data/ieee_cis/creditcard.csv")

print(df.head())

print("Number of transactions:",len(df))

print("Fraud transactions:",df["Class"].sum())

fraud_percentage=(df["Class"].sum() / len(df)) * 100

print("Fraud  percentage:",fraud_percentage)

print(df.columns)

print("Missing values:",df.isnull().sum().sum())

print(df.dtypes)

print(df.describe())