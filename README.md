# TP2 - House Price Prediction

Machine learning lab work (TP 2, "Prédiction des Prix de l'Immobilier") that predicts house prices with a multiple linear regression model in scikit-learn. The notebook covers data exploration, feature engineering, standardization, training and evaluation.

## Contents

| File | Description |
| --- | --- |
| `tp2.ipynb` | Jupyter notebook with the solution |
| `housePrice.csv` | Dataset of 1,000 houses |
| `TP_2(suite).pdf` | Lab assignment (in French) |
| `README_AR.md` | Detailed walkthrough of the project in Arabic |

### Dataset columns

| Column | Description |
| --- | --- |
| `Square_Footage` | Living area in square feet |
| `Num_Bedrooms` | Number of bedrooms |
| `Num_Bathrooms` | Number of bathrooms |
| `Year_Built` | Year of construction |
| `Lot_Size` | Lot size |
| `Garage_Size` | Garage capacity |
| `Neighborhood_Quality` | Neighborhood quality score |
| `House_Price` | Sale price (target) |

## What the Notebook Does

### Part 1 - Exploration and preparation

- Loads `housePrice.csv` with pandas.
- Creates a `House_Age` feature (current year minus `Year_Built`) and drops `Year_Built` to avoid multicollinearity.
- Plots a correlation heatmap of all variables with seaborn.
- Plots histograms with KDE curves for `House_Price`, `Square_Footage` and `House_Age`.

### Part 2 - Model building

- Splits features (`X`) and target (`House_Price`).
- Splits the data into 80% training and 20% test sets (`random_state=42`).
- Standardizes the features with `StandardScaler` (fitted on the training set only).
- Trains a `LinearRegression` model.

### Part 3 - Evaluation

- Predicts prices for the test set.
- Prints the intercept and the coefficients.
- Plots actual vs. predicted prices with a reference line for perfect predictions.
- Reports R², MAE (Mean Absolute Error) and RMSE (Root Mean Squared Error).

## Tech Stack

- Python 3
- Jupyter Notebook
- pandas, NumPy
- scikit-learn
- matplotlib, seaborn

## Getting Started

```bash
pip install pandas numpy scikit-learn matplotlib seaborn notebook
jupyter notebook tp2.ipynb
```

Keep `housePrice.csv` in the same folder as the notebook and run the three cells in order.

## Interpreting the Results

- **R²**: share of the price variance explained by the model (closer to 1 is better).
- **MAE**: average absolute prediction error, in the same unit as the price.
- **RMSE**: like MAE but penalizes large errors more; it is always greater than or equal to MAE.
- In the actual vs. predicted plot, a good model has its points close to the red diagonal line.
