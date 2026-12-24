# Predicting-Retail-Profitability-From-Statistical-Analysis-to-Machine-Learning

Predicts order-line profit on the Superstore retail dataset (9,994 orders, 2014-2017) and compares three regression models against a mean-only baseline.

## Dataset
Superstore (Orders sheet), distributed by Tableau: [Kaggle link]. Not included in this repo; download it from the link and upload it when the notebook asks.

## Method
- Features known at order time: Discount, Sales, Quantity, Category, Sub-Category, Region, Segment, month/quarter/year
- 80/20 train-test split, grouped by Order ID to avoid leakage between orders
- 5-fold grouped cross-validation on the training set
- Models: Linear Regression, Random Forest, XGBoost, plus a mean baseline
- Metrics: R², RMSE, MAE on the held-out test set

## Results (test set)
| Model | R² | RMSE | MAE |
|---|---|---|---|
| Baseline (mean) | -0.001 | 232.27 | 66.33 |
| Linear Regression | 0.445 | 172.95 | 59.99 |
| Random Forest | 0.898 | 74.09 | 17.41 |
| XGBoost | 0.910 | 69.76 | 18.67 |

XGBoost performed best on R² and RMSE; Random Forest had a slightly lower MAE. Both tree models were far ahead of Linear Regression.

Top predictors (XGBoost): Sub-Category (Copiers, Binders), Discount, Sub-Category (Supplies), Sales.

## Limitations
- One retailer, 2014-2017, so results may not generalise.
- Shows association, not causation.
- Profit is heavily skewed, so RMSE is much larger than MAE.

## Run it
Open `retail-profit-prediction-ml.ipynb` in Google Colab and run all cells.
