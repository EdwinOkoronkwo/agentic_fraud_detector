import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

OUTPUT_DIR = "fraud_prototype"

# 1. VISUALIZATION & ANALYSIS
def generate_eda_plots(file_path: str, target_col: str = 'is_fraud'):
    """Generates Correlation Heatmap and Initial Class Distribution."""
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        df = pd.read_csv(file_path)
        numeric_df = df.select_dtypes(include=[np.number])
        
        # Correlation Heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Feature Correlation Matrix")
        plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"))
        plt.close()
        
        # Distribution Plot
        plt.figure(figsize=(8, 5))
        sns.countplot(x=target_col, data=df, hue=target_col, palette='viridis', legend=False)
        plt.title(f"Original Distribution: {df[target_col].value_counts().to_dict()}")
        plt.savefig(os.path.join(OUTPUT_DIR, "original_distribution.png"))
        plt.close()
        
        return {"status": "SUCCESS", "analysis": df.describe().to_dict()}
    except Exception as e:
        return {"status": "ERROR", "message": str(e)}

# 2. SCALING & CLEANING
def scale_features(file_path: str, target_col: str = 'is_fraud'):
    """Standardizes numeric features while preserving identifiers."""
    try:
        df = pd.read_csv(file_path)
        
        # 1. Separate ID and Target
        # We keep txn_id safe so it doesn't get 'standardized' (which makes no sense for an ID)
        ids = df['txn_id'] if 'txn_id' in df.columns else None
        y = df[target_col]
        
        # 2. Select Features
        # Drop non-numeric and target-related columns for scaling
        X = df.select_dtypes(include=[np.number]).drop(columns=[target_col])
        if 'txn_id' in X.columns:
            X = X.drop(columns=['txn_id'])
            
        # 3. Scaling
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        
        # 4. Re-assembly
        # We put the scaled features back together with their original labels and IDs
        scaled_df = pd.concat([X_scaled, y], axis=1)
        if ids is not None:
            scaled_df.insert(0, 'txn_id', ids.values)
        
        scaled_path = os.path.join(OUTPUT_DIR, "scaled_temp.csv")
        scaled_df.to_csv(scaled_path, index=False)
        
        return {
            "status": "SUCCESS", 
            "scaled_file": os.path.abspath(scaled_path),
            "features_scaled": list(X.columns)
        }
    except Exception as e:
        return {"status": "ERROR", "message": str(e)}

# 3. SMOTE & FINAL OUTPUT
def apply_smote(file_path: str, target_col: str = 'is_fraud'):
    """Balances the dataset and standardizes IDs for the Modeling Team."""
    try:
        df = pd.read_csv(file_path)
        
        # 1. Prepare for SMOTE
        # Drop non-features (txn_id) and the target
        X = df.select_dtypes(include=[np.number]).drop(columns=[target_col])
        if 'txn_id' in X.columns:
            X = X.drop(columns=['txn_id'])
        y = df[target_col]
        
        # 2. Apply SMOTE
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X, y)
        
        # 3. Reconstruct & ID Standardization
        resampled_df = pd.concat([X_res, y_res], axis=1)
        # We assign BAL_ IDs to ALL rows so agents in Sprint 2 don't get confused 
        # by a mix of original and synthetic ID formats.
        resampled_df['txn_id'] = [f"BAL_{i}" for i in range(len(resampled_df))]
        
        # 4. Final Distribution Plot
        plt.figure(figsize=(8, 5))
        sns.countplot(x=target_col, data=resampled_df, hue=target_col, palette='magma', legend=False)
        plt.title(f"Final Balanced Distribution: {y_res.value_counts().to_dict()}")
        plt.savefig(os.path.join(OUTPUT_DIR, "balanced_distribution.png"))
        plt.close()
        
        # 5. Save Final Production Data
        final_path = os.path.join(OUTPUT_DIR, "balanced_fraud_data.csv")
        resampled_df.to_csv(final_path, index=False)
        
        return {
            "status": "SUCCESS", 
            "final_file": os.path.abspath(final_path),
            "new_counts": y_res.value_counts().to_dict(),
            "sample_ids": resampled_df['txn_id'].head(3).tolist()
        }
    except Exception as e:
        return {"status": "ERROR", "message": str(e)}