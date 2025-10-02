import pandas as pd
import numpy as np

from pathlib import Path

df_path = Path("data", "car_fuel_efficiency.csv")

df = pd.read_csv(df_path)

print(f"> Pandas version  {pd.__version__}")
print(f"> Amount of records in the dataset:  {df.shape[0]}")
print(f"> Amount of fuel types in the dataset:  {df['fuel_type'].nunique()}")


missing_values_sum = df.isnull().sum()
print(f"> Amount of columns with missing values:  {missing_values_sum.index[missing_values_sum > 0].shape[0]}")

print(f"> Maximum fuel efficiency of cars from Asia:  {df.loc[df['origin']=='Asia', 'fuel_efficiency_mpg'].max().round(2)}")

print("________________")
print("Median value of horsepower")
print(f"> Median value of the horsepower: {df.horsepower.median()}")
print(f"> most frequent horsepower: {df.horsepower.mode().values[0]}")
print(f"na values {df.horsepower.isnull().mean().round(2)}")
print(f"> Median horsepower (na filled with most frequent): {df.horsepower.fillna(df.horsepower.mode().values[0]).median()}")
print(f"Most frequent increased after fill: {float(df.horsepower.fillna(df.horsepower.mode().values[0]).median()) > float(df.horsepower.median())}")

print("________________")
print("Sum of weights")
X = df.loc[
        df['origin']=='Asia', ['vehicle_weight', 'model_year']
    ].iloc[:7].values.tolist()
X = np.array(X)
XTX = np.dot(X.T, X)
XTX_inv = np.linalg.inv(XTX)
y = np.array([1100, 1300, 800, 900, 1000, 1100, 1200])

w = np.dot(XTX_inv, X.T)
w = np.dot(w, y)

print(f"sum of the values of w: {np.sum(w).round(2)}")
