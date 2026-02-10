import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from core.agent_core import state_registry

def run_supervised_analysis(file_path: str, target_col: str = 'is_fraud'):
    try:
        df = pd.read_csv(file_path)
        
        # 1. Dynamic Feature Selection
        # Grabs all numbers, drops target and IDs
        X = df.select_dtypes(include=[np.number]).drop(columns=[target_col], errors='ignore')
        
        # Explicitly drop common non-feature columns if they exist
        cols_to_drop = ['txn_id', 'Unnamed: 0']
        X = X.drop(columns=[c for c in cols_to_drop if c in X.columns])
        
        # 2. Define Target (Now outside the IF block!)
        y = df[target_col]

        # 3. Model Training
        param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
        rf = RandomForestClassifier(random_state=42)
        grid = GridSearchCV(rf, param_grid, cv=3, scoring='f1')
        grid.fit(X, y)
        
        # 4. Prediction & ID Extraction
        best_rf = grid.best_estimator_
        df['preds'] = best_rf.predict(X)
        
        # Mapping to string for the set intersection in Consensus
        flagged_ids = df[df['preds'] == 1]['txn_id'].map(str).tolist()
        
        # 5. Registry Updates
        state_registry.supervised_flagged = flagged_ids
        state_registry.file_path = file_path
        state_registry.update_status("Supervised_Agent", "SUCCESS")
        
        # Console Debugging (So you can see it working)
        print(f"DEBUG: Supervised_Agent flagged {len(flagged_ids)} transactions.")
        
        return {
            "agent_id": "Supervised_Agent",
            "status": "SUCCESS",
            "flagged_count": len(flagged_ids),
            "f1_train_score": float(round(grid.best_score_, 3)), 
            "message": "IDs registered in Core. Ready for Consensus."
        }
    except Exception as e:
        state_registry.update_status("Supervised_Agent", "FAILED")
        return {"status": "ERROR", "message": str(e)}