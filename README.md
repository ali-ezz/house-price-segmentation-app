# House Price Prediction and Customer Segmentation

A team machine learning project that estimates house prices, clusters houses and customers, and shows the price models in a Streamlit app.

![Streamlit price form with a predicted price for a three-bedroom house](docs/images/predict.png)

## What it does

The repository has two parts: a Streamlit app with regression models trained on 4,600 house sale records, and three notebooks for regression, house clustering and customer clustering.

**Read this first:** the model saved in `models/best_pipeline.pkl`, which the app uses for predictions, is the "fast" XGBoost run with an R² of about 0.02. The 0.70 R² shown in the app's tables comes from a different training run on filtered data, and that model is not the one saved here. Do not rely on the predicted prices.

## Features

- Price form with city, size and condition inputs, and a mortgage payment calculator
- Batch prediction from an uploaded CSV, with a downloadable template and results
- Model comparison, stacked model and training benchmark pages built from the saved result files
- Data analysis page: correlations, distributions and feature plots
- Notebooks with K-Means, DBSCAN and hierarchical clustering of houses, and K-Means clustering of customers

## How it works

```mermaid
flowchart LR
    H[data/house_prices.csv] --> T[train_model*.py<br>train_stacked.py]
    T --> M[models/<br>pipeline, processed data, result CSVs]
    M --> A[app.py<br>Streamlit]
    M --> N2[House clustering notebook]
    H --> N1[Regression notebook]
    C[data/customers.csv] --> N3[Customer clustering notebook]
```

The training scripts drop address columns, add `house_age`, `years_since_renovation` and `total_sqft`, and train on the logarithm of the price. City is one-hot encoded; numeric columns are imputed and scaled.

## Setup and run

Tested on macOS with Python 3.13. XGBoost and LightGBM need the OpenMP runtime on macOS (`brew install libomp`).

```bash
git clone https://github.com/ali-ezz/house-price-segmentation-app.git
cd house-price-segmentation-app
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501 and uses the files already in `models/`. Run all commands from the repository root. Notebooks need Jupyter, which is not in `requirements.txt`.

Run the tests (they check that the two datasets exist and can be read):

```bash
python -m pytest
```

### Retraining (optional)

| Script | What it does | Overwrites |
| --- | --- | --- |
| `train_model_fast.py` | Trains XGBoost, gradient boosting and LightGBM | best pipeline, processed data, feature names, `model_comparison.csv` |
| `train_model_full.py` | Removes price outliers and trains one XGBoost model | best pipeline, processed data, feature names, `model_comparison.csv` |
| `train_stacked.py` | Trains a stacked ensemble into `models/stacked_pipeline.pkl` | both comparison CSVs |
| `train_model.py` | Randomized search over XGBoost and LightGBM | best pipeline, processed data, feature names |
| `merge_results.py` | Merges `full_results.csv` and `fast_results.csv` | both comparison CSVs |

## Results

From `models/final_comparison.csv` (the same rows are in `models/model_comparison.csv`). R² is measured on prices, MAE and RMSE are in the dataset's currency units.

| Model | Run | R² | MAE | RMSE |
| --- | --- | --- | --- | --- |
| XGBoost | Full | 0.702 | 81,527 | 118,245 |
| Stacked ensemble | Ensemble | 0.695 | 83,543 | 119,652 |
| XGBoost | Fast | 0.023 | 188,675 | 998,339 |
| Gradient boosting | Fast | 0.016 | 194,173 | 1,001,639 |
| LightGBM | Fast | -0.029 | 237,206 | 1,024,180 |

The full and stacked scripts remove price outliers before splitting the data; the fast script does not. The two groups are therefore tested on different rows and are not directly comparable.

![Training benchmark page comparing the full, stacked and fast runs](docs/images/benchmark.png)

From the saved notebook outputs:

| Notebook | Result |
| --- | --- |
| `01_Regression_House_Prices.ipynb` | Best of four models: gradient boosting, R² 0.589. The notebook adds artificial missing values and duplicates first. |
| `02_Clustering_House_Prices.ipynb` | Silhouette: K-Means 0.253 and hierarchical 0.220 (4 clusters). DBSCAN shows 0.636 but found only one cluster besides noise, so it is not a useful comparison. |
| `02_Clustering_Customer_Segmentation.ipynb` | K-Means silhouette 0.149, which indicates weakly separated clusters. |

## What was checked

On 28 November 2026, with the versions in `requirements.txt` on macOS:

- The two tests passed.
- The app started, all eight pages opened without a Streamlit exception, and the price form returned a prediction.
- Scoring `models/best_pipeline.pkl` on the 20% test split of `models/processed_data.csv` gave R² 0.0227, matching the fast XGBoost row.

Not verified: the training scripts and notebooks were not re-run after the data files moved to `data/` (only their paths changed), and batch upload was not tested. XGBoost warns that the saved model was written by an older XGBoost version.

## Limitations

- The app's predictions come from a model with very low accuracy (see above). The data includes 49 rows with a price of zero, which the fast script keeps.
- The "confidence range" is a fixed ±15% around the prediction, not a statistical interval.
- The price form has no year-built or renovation input; it assumes a house built in 1990 and never renovated.
- `house_age` is computed from the current year, so retraining in another year changes the feature values.
- Some text in the app, such as the R² on the home and help pages, is hard-coded.
- The home page loads an image from Unsplash.

## Project structure

```text
app.py                       Streamlit app
train_model*.py              training scripts
train_stacked.py             stacked ensemble
merge_results.py             merges result files
01_*.ipynb, 02_*.ipynb       analysis notebooks
data/                        house_prices.csv, customers.csv
models/                      saved pipeline, processed data, result CSVs
tests/                       dataset checks
docs/images/                 screenshots
```

## Team and data

Team project. Members in the commit history:

- [Ahmedbakr78](https://github.com/Ahmedbakr78) (the app is signed "Ahmed Abobakr")
- [Ali Alyan](https://github.com/ali-ezz)

This is a fork of [Ahmedbakr78/House-Price-Prediction-Customer-Segmentation](https://github.com/Ahmedbakr78/House-Price-Prediction-Customer-Segmentation). Later upstream changes are not merged here.

Data: `data/house_prices.csv` holds house sales dated May to July 2014 in Washington State, USA, including street addresses. `data/customers.csv` holds 5,000 customer rows. The source and terms of both datasets are not documented in the repository.

## License

GNU Affero General Public License v3.0, the license of the upstream project. See [LICENSE](LICENSE).
