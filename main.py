import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load and preprocess
df = pd.read_csv("housing.csv")
df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True, dtype=int)
X, y = df.drop(columns="median_house_value"), df["median_house_value"]

# 2. Split, then fill missing values using the training median only
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
median = X_train.median()
X_train, X_test = X_train.fillna(median), X_test.fillna(median)

# 3-4. Fit and evaluate
def run(name, cols):
    m = LinearRegression().fit(X_train[cols], y_train)
    p = m.predict(X_test[cols])
    print(f"{name}: MAE={mean_absolute_error(y_test,p):.0f}  "
          f"MSE={mean_squared_error(y_test,p):.0f}  R2={r2_score(y_test,p):.3f}")
    return m

simple = run("Simple (median_income)", ["median_income"])
multi = run("Multiple (all features)", list(X.columns))

# 5. Plot and coefficients
plt.scatter(X_test["median_income"], y_test, s=5, alpha=0.3, label="Actual")
line = X_test[["median_income"]].sort_values("median_income")
plt.plot(line, simple.predict(line), color="red", label="Regression line")
plt.xlabel("Median income (tens of thousands $)"); plt.ylabel("Median house value ($)")
plt.legend(); plt.tight_layout(); plt.savefig("regression_line.png", dpi=150)
print(f"Simple: slope={simple.coef_[0]:.0f}, intercept={simple.intercept_:.0f}")
print(pd.Series(multi.coef_, index=X.columns).round(1).to_string())
