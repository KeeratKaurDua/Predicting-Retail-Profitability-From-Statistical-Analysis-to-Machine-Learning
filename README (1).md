# Retail Profit Prediction: Linear Regression vs Random Forest vs XGBoost

Predicts the profit of a retail order line from details known at order time, and compares three regression models against a mean-only baseline. The project grew out of a research study on how discount strategies relate to sales and profit.

**Tech:** Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn, Google Colab

## Problem

Discounts can raise sales but may turn an order loss-making. This project asks: given an order's discount, sales value, quantity, product and region, how well can we predict its profit, and which inputs matter most?

## Dataset

- **Superstore** sample retail dataset (Orders sheet): 9,994 order lines, 2014-2017, United States
- Source: [add the Kaggle / Tableau link you downloaded it from]
- The data file is not included in this repo. Download it from the source above.
- It is a widely used sample dataset distributed by Tableau; the underlying retailer is not disclosed, so results should be read as a methods demonstration rather than evidence about a specific company.

## Method

| Step | What was done |
|---|---|
| Target | `Profit` of each order line |
| Features (10) | Numeric: Discount, Sales, Quantity, Month, Quarter, Year. Categorical: Category, Sub-Category, Region, Segment |
| Preprocessing | Scaling for numeric columns, one-hot encoding for categorical columns, inside a scikit-learn `Pipeline` |
| Split | 80/20 train-test split **grouped by Order ID**, seed 42 |
| Validation | 5-fold `GroupKFold` cross-validation on the training set |
| Models | Mean baseline, Linear Regression, Random Forest (200 trees), XGBoost (300 trees, learning rate 0.05, max depth 4) |
| Metrics | R², RMSE, MAE on the held-out test set |

**Why grouped by Order ID:** many order lines share one order. A random split could put lines from the same order in both train and test, letting the model partly see the test orders. Grouping prevents this leakage.

**Why a baseline:** a model that always predicts the average profit sets the minimum bar. Any real model must beat it.

## Results (held-out test set)

| Model | R² | RMSE ($) | MAE ($) |
|---|---|---|---|
| Baseline (mean) | -0.001 | 232.27 | 66.33 |
| Linear Regression | 0.445 | 172.95 | 59.99 |
| Random Forest | 0.898 | 74.09 | 17.41 |
| XGBoost | **0.910** | **69.76** | 18.67 |

- **XGBoost performed best** on R² and RMSE; Random Forest had a slightly lower MAE, so the two ensembles are comparable.
- Both tree models were far ahead of Linear Regression, which suggests the profit relationships are non-linear.
- XGBoost cut MAE by about 72% versus the baseline ($66.33 to $18.67).

![Model comparison](images/model_comparison.png)

### Top predictors (XGBoost feature importance)

Sub-Category (Copiers), Sub-Category (Binders) and Discount were the three most important features, followed by Sub-Category (Supplies) and Sales. Feature importance shows what the model relied on, not the direction or cause of an effect.

![Feature importance](images/feature_importance.png)

![Predicted vs actual](images/predicted_vs_actual.png)

## Background: statistical analysis

Before modelling, a preliminary statistical analysis on the same dataset (a separate Semester 1 research exercise, not included in this repo) found a statistically significant negative correlation between discount and profit (Pearson r = -0.219) and a significant interaction between discount level and product category on profit (two-way ANOVA). These were preliminary results.

## Limitations

- One retailer's sample data, 2014-2017, so results may not generalise.
- The models show association, not causation.
- Profit is heavily skewed with large gains and losses, so RMSE is much larger than MAE. Large profits and losses are harder to predict than typical orders.
- Order lines within the same order are not independent; this is handled with grouped splits but remains a modelling assumption.

## Possible next steps

- Log-transform or winsorise profit and check residuals
- Hyperparameter tuning and additional models
- Add more features, and test on newer data if available

## Run it

1. Open `Superstore_Profit_Prediction_Colab.ipynb` in [Google Colab](https://colab.research.google.com).
2. Run the cells in order. When the load cell asks, upload the Superstore file (Orders sheet).
3. To run locally: `pip install -r requirements.txt`, then open the notebook in Jupyter.

## Repository structure

```
.
├── Superstore_Profit_Prediction_Colab.ipynb
├── images/
│   ├── model_comparison.png
│   ├── feature_importance.png
│   └── predicted_vs_actual.png
├── requirements.txt
└── README.md
```

## Author

Kitu, MSc Data Science, NMIMS
