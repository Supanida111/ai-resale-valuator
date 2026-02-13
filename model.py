from turtle import shape
import pandas as pd

# โหลด dataset
df = pd.read_csv("data.csv")

print("Columns:", df.columns)

# Clean data
data = pd.DataFrame({
    "purchase_price": df.iloc[:, 2],
    "age_months": df.iloc[:, 3],
    "condition": df.iloc[:, 4],
    "brand_level": df.iloc[:, 5],
    "resale_price": df.iloc[:, 6],
})


print(data.describe())

Q1 = data["resale_price"].quantile(0.25)
Q3 = data["resale_price"].quantile(0.75)
IQR = Q3 - Q1

data = data[
    (data["resale_price"] >= Q1 - 1.5*IQR) &
    (data["resale_price"] <= Q3 + 1.5*IQR)
]


data = data.apply(pd.to_numeric, errors="coerce")
data = data.dropna().reset_index(drop=True)

data["ratio"] = data["resale_price"] / data["purchase_price"]
print(data["ratio"].describe())

data = data[(data["ratio"] >= 0.1) & (data["ratio"] <= 0.7)]



print(data.head())
print("Shape:", data.shape)
print('--------------------------------------------')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

X = data[["age_months", "condition", "brand_level"]]
y = data["ratio"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

ratio_pred = model.predict(X_test)

purchase_test = data.loc[X_test.index, "purchase_price"]

price_pred = ratio_pred * purchase_test
price_actual = data.loc[X_test.index, "resale_price"]

print("MAE:", mean_absolute_error(price_actual, price_pred))
print("R2:", r2_score(price_actual, price_pred))

import matplotlib.pyplot as plt

plt.scatter(price_actual, price_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Ratio Model Prediction")
plt.show()

import joblib

# ---------------- SAVE MODEL ----------------
joblib.dump(model, "resale_model.pkl")

print("Model saved successfully as resale_model.pkl")