import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


data = {
    "Area(sqft)": [850, 900, 1000, 1200, 1500, 1800, 2000, 2200, 2500, 3000],
    "Bedrooms": [2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
    "Location": [1, 2, 1, 3, 2, 1, 3, 2, 3, 1],
    "Price(USD)": [50000, 60000, 65000, 70000, 85000, 90000, 95000, 110000, 120000, 150000]
}

df = pd.DataFrame(data)

print(df.head())
print(df.describe())


X = df[["Area(sqft)", "Bedrooms", "Location"]]  
y = df["Price(USD)"]                           

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

plt.scatter(df["Area(sqft)"], df["Price(USD)"], color="blue", label="Actual Price")
plt.plot(df["Area(sqft)"], model.predict(df[["Area(sqft)", "Bedrooms", "Location"]]), color="red", label="Predicted Price")
plt.xlabel("Area (sqft)")
plt.ylabel("Price (USD)")
plt.title("House Price Prediction")
plt.legend()
plt.show()


new_house = np.array([[1600, 3, 2]])  # Area, Bedrooms, Location
predicted_price = model.predict(new_house)
print(f"Predicted Price for the new house: ${predicted_price[0]:.2f}")
