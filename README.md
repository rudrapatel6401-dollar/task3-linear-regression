# Task 3: Linear Regression
Predicts house values with the California Housing dataset (housing.csv).

## Steps
One-hot encoded `ocean_proximity`, did an 80/20 split, filled missing values with the training median, then fitted simple and multiple linear regression.

## Results (test set)
| Model | MAE | MSE | R² |
|---|---|---|---|
| Simple (median_income) | 62,991 | 7.09e9 | 0.459 |
| Multiple (all features) | 50,670 | 4.91e9 | 0.625 |

![Regression line](regression_line.png)

## Coefficients
- Simple model: each extra $10,000 of median income goes with about $41,934 higher house value.
- Multiple model: each coefficient is the change in value per unit of that feature, holding the others fixed. Inland districts are about $39,787 lower than the baseline (<1H OCEAN).
- Raw coefficient sizes are not comparable across features because units differ. Correlated features (rooms, bedrooms, households) can make individual signs unreliable.
- The ISLAND category has very few rows, so its large coefficient is unreliable.

## Run
`pip install pandas scikit-learn matplotlib`, then `python main.py`
