# 🏗️ San Francisco Building Permit Cost Predictor

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Library](https://img.shields.io/badge/Library-Scikit--Learn%20%7C%20XGBoost%20%7C%20LightGBM-orange)
![Status](https://img.shields.io/badge/Status-CV--Ready-success)

## 📌 Project Overview
This project implements an end-to-end Machine Learning pipeline to predict the **Estimated Cost** of building permits in San Francisco. Using the [SF Open Data](https://data.sfgov.org/) portal dataset, the model analyzes location, structural details, and permit definitions to forecast construction expenses.

**Business Value:** Accurately predicting permit costs helps urban planners and developers anticipate budget requirements and identify high-value construction zones.

**Key Technical Challenge:** Construction costs follow a Power Law distribution (spanning $500 to $500M) and the raw data contains significant missing values (~40% in location data). This project solves these issues via **Log-Transformation** and **Hierarchical Spatial Imputation**.

---

## ⚙️ Architecture & Methodology

The project is structured into two modular engines to ensure separation of concerns:

### 1. The ETL Pipeline (`src/pipeline.py`)
Responsible for cleaning, imputation, and feature engineering.
* **Leakage Prevention:** Rigorously drops features that imply the target, such as `revised_cost` (future knowledge) and `completed_date` (implies approval success).
* **Hierarchical Imputation:** Implements a custom logic for filling missing location data:
    * *Primary:* Map `Block` → `Zipcode` / `Neighborhood`.
    * *Secondary:* Map `Street Name` → `Street Suffix` context.
    * *Fallback:* Global Mode.
* **Domain-Specific Logic:** Infers missing `Proposed Stories` based on permit type (e.g., New Construction vs. Demolition logic).
* **Feature Engineering:** Creates a `days_to_issue` feature (Issued Date - Filed Date) to quantify bureaucratic complexity.

### 2. The Modeling Engine (`src/modeling.py`)
Responsible for model selection, tuning, and evaluation.
* **Target Transformation:** Applies `np.log1p` (Log + 1) to the target variable (`estimated_cost`) to normalize the highly skewed distribution, and `np.expm1` to inverse-transform predictions for interpretable error metrics.
* **Model Stacking:** Trains and compares multiple regressors:
    * *Baseline:* Linear Regression
    * *Ensemble:* Random Forest
    * *Gradient Boosting:* XGBoost, LightGBM, CatBoost
* **Hyperparameter Tuning:** Uses `RandomizedSearchCV` with 3-Fold Cross-Validation to optimize `learning_rate`, `depth`, and `estimators`.

---

## 📂 Project Structure
```text
sf_permit_prediction/
│
├── data/                  # Raw dataset (Git-ignored)
│   └── Building_Permits.csv
│
├── src/                   # Source Code
│   ├── pipeline.py        # ETL & Feature Engineering Class
│   └── modeling.py        # Model Training & Evaluation Class
│
├── notebooks/             # Exploratory Analysis (Optional)
│
├── main.py                # Entry point script
├── requirements.txt       # Dependencies
└── README.md              # Project Documentation
```

---

## 🚀 Installation & Usage

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/rekroOoO/sf_permit_prediction.git
cd sf_permit_prediction

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Pipeline

Ensure your dataset is in the `data/` folder, then run:
```bash
python main.py
```

This script will:
* Load and clean the data.
* Perform hierarchical imputation on location data.
* Train models (RF, XGBoost, LightGBM) with hyperparameter tuning.
* Output a Leaderboard of R² and RMSE scores.
* Generate a Feature Importance plot.

---

## 📊 Model Performance

**Note:** Results depend on the specific data split.

| Model | R2 Score | RMSE | Insight |
| :--- | :--- | :--- | :--- |
| **Random Forest** | **0.867** | **$965k** | **Best Performance.** Effectively handled high-cardinality label-encoded location features. |
| CatBoost | 0.583 | $1.70M | Good baseline, but struggled with sparse categorical features compared to RF. |
| Linear Regression | -0.06 | $2.72M | Failed to capture non-linear relationships in cost drivers. |
| XGBoost / LightGBM | < 0 | > $5M | Overfit on label-encoded spatial data; requires target encoding for improvement. |

### Key Findings
* **Top Predictors:** `proposed_use`, `number_of_stories`, and `days_to_issue` are the strongest drivers of cost.
* **Bureaucracy:** The `days_to_issue` feature suggests that projects stuck in approval longer tend to be significantly more expensive.

---

## 🔮 Future Improvements

* **Text Analysis:** Implement NLP (TF-IDF) on the `description` column to extract keywords like "kitchen remodel" or "solar installation".
* **External Data:** Integrate Interest Rate or CPI data to account for inflation over time.
* **Deployment:** Wrap the model in a FastAPI endpoint or a Streamlit dashboard for real-time inference.

---

## 👤 Author

**[Oleh Honcharenko]**
* LinkedIn Profile(https://www.linkedin.com/in/oleh-honcharenko-1a921b2b3/)