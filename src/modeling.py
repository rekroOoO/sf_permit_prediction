import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Import your pipeline
from pipeline import main as run_pipeline

class PermitCostPredictor:
    def __init__(self, df):
        self.df = df
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.results = {}
        self.best_model = None
        
    def prepare_data(self, target_col='estimated_cost', test_size=0.2):
        """
        Prepares data for regression.
        **CRITICAL STEP:** Applies Log-Transformation to Cost.
        Construction costs span orders of magnitude ($500 to $500M).
        Models struggle with this unless we predict log(cost).
        """
        print("Splitting Data and applying Log-Transformation to Target...")
        
        X = self.df.drop(columns=[target_col])
        y = self.df[target_col]
        
        # Split Data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Log Transform Target (np.log1p handles log(0+1))
        self.y_train_log = np.log1p(self.y_train)
        self.y_test_log = np.log1p(self.y_test)
        
        print(f"Training Features Shape: {self.X_train.shape}")

    def train_models(self):
        """
        Trains a suite of models: Baseline, Tree, and GBMs.
        """
        models = {
            "Linear Regression (Baseline)": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
            "XGBoost": xgb.XGBRegressor(
                objective='reg:squarederror',
                n_estimators=1000,
                learning_rate=0.05,
                max_depth=6,
                n_jobs=-1,
                random_state=42
            ),
            "LightGBM": lgb.LGBMRegressor(
                objective='regression',
                n_estimators=1000,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42
            ),
            "CatBoost": cb.CatBoostRegressor(
                loss_function='RMSE',
                iterations=1000,
                learning_rate=0.05,
                depth=6,
                verbose=0,
                random_state=42
            )
        }
        
        print("\n--- Starting Training Loop ---")
        for name, model in models.items():
            print(f"Training {name}...")
            # Train on Log Target
            model.fit(self.X_train, self.y_train_log)
            
            # Predict
            preds_log = model.predict(self.X_test)
            
            # Inverse Transform (Convert Log-Cost back to Dollar-Cost)
            preds_dollar = np.expm1(preds_log)
            
            # Calculate Metrics
            rmse = np.sqrt(mean_squared_error(self.y_test, preds_dollar))
            mae = mean_absolute_error(self.y_test, preds_dollar)
            r2 = r2_score(self.y_test, preds_dollar)
            
            self.results[name] = {
                "RMSE": rmse,
                "MAE": mae,
                "R2": r2,
                "Model": model
            }
            
            print(f"  -> RMSE: ${rmse:,.2f} | R2: {r2:.4f}")
    
    def train_with_tuning(self, n_iter=10):
        """
        Trains models using RandomizedSearchCV to find optimal hyperparameters.
        """
        print("\n--- Starting Hyperparameter Tuning (Randomized Search) ---")
        
        # 1. Define Base Models
        models = {
            "Random Forest": RandomForestRegressor(random_state=42),
            "XGBoost": xgb.XGBRegressor(objective='reg:squarederror', n_jobs=-1, random_state=42),
            "LightGBM": lgb.LGBMRegressor(objective='regression', random_state=42)
        }

        # 2. Define Parameter Grids (Search Space)
        param_grids = {
            "Random Forest": {
                'n_estimators': [100, 200, 500],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            },
            "XGBoost": {
                'n_estimators': [500, 1000],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.7, 0.9]
            },
            "LightGBM": {
                'n_estimators': [500, 1000],
                'learning_rate': [0.01, 0.05, 0.1],
                'num_leaves': [31, 50, 70]
            }
        }

        # 3. Tuning Loop
        for name, model in models.items():
            print(f"Tuning {name}...")
            
            # Setup Search
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grids[name],
                n_iter=n_iter,        # Number of combinations to try
                scoring='neg_root_mean_squared_error',
                cv=3,                 # 3-Fold Cross Validation
                verbose=1,
                random_state=42,
                n_jobs=-1
            )
            
            # Fit on Log-Transformed Data
            search.fit(self.X_train, self.y_train_log)
            
            # Get Best Model
            best_model = search.best_estimator_
            print(f"  Best Params: {search.best_params_}")
            
            # Predict on Test Set
            preds_log = best_model.predict(self.X_test)
            preds_dollar = np.expm1(preds_log) # Inverse Transform
            
            # Metrics
            rmse = np.sqrt(mean_squared_error(self.y_test, preds_dollar))
            r2 = r2_score(self.y_test, preds_dollar)
            
            # Save Results
            self.results[name] = {
                "RMSE": rmse,
                "R2": r2,
                "Model": best_model,
                "Best_Params": search.best_params_
            }
            print(f"  -> Test RMSE: ${rmse:,.2f} | R2: {r2:.4f}\n")

    def get_leaderboard(self):
        """Returns a sorted dataframe of model performance."""
        results_df = pd.DataFrame(self.results).T.drop(columns=['Model'])
        return results_df.sort_values(by="R2", ascending=False)

    def plot_feature_importance(self, model_name="XGBoost"):
        """
        Plots feature importance for the specified model.
        Essential for the 'CV Angle' - explaining the 'Why'.
        """
        if model_name not in self.results:
            print(f"Model {model_name} not found.")
            return
            
        model = self.results[model_name]["Model"]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_names = self.X_train.columns
            
            fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
            fi_df = fi_df.sort_values(by='Importance', ascending=False).head(20)
            
            plt.figure(figsize=(12, 8))
            sns.barplot(x='Importance', y='Feature', data=fi_df, palette='viridis')
            plt.title(f"Top 20 Features driving Construction Cost ({model_name})")
            plt.xlabel("Relative Importance")
            plt.show()
        else:
            print(f"{model_name} does not expose feature_importances_.")

if __name__ == "__main__":
    # 1. Run the Pipeline from the previous step
    # Note: Ensure san_francisco_permits_pipeline.py is in the same folder
    df_clean = run_pipeline()
    
    # 2. Initialize Modeler
    predictor = PermitCostPredictor(df_clean)
    
    # 3. Prepare Data (Log Transform)
    predictor.prepare_data()
    
    # 4. Train
    predictor.train_models()
    
    # 5. Show Results
    print("\n--- Final Leaderboard ---")
    print(predictor.get_leaderboard())
    
    # 6. Visualize "Why"
    predictor.plot_feature_importance("XGBoost")
    
    print("\nProject Complete. Ready for CV Write-up.")