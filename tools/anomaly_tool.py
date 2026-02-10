import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from core.agent_core import state_registry


from sklearn.ensemble import IsolationForest
import pandas as pd
import numpy as np

def run_anomaly_detection(file_path: str, contamination: float = 0.15, target_col: str = 'is_fraud'):
    """Detects anomalies using Isolation Forest."""
    try:
        df = pd.read_csv(file_path)
        X = df.select_dtypes(include=[np.number]).drop(columns=[target_col])
        if 'txn_id' in X.columns: X = X.drop(columns=['txn_id'])
        
        # Use the contamination passed by the agent
        model = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)
        preds = model.fit_predict(X)
        # 4. Extract IDs
        anomaly_indices = np.where(preds == -1)[0]
        flagged_ids = df.iloc[anomaly_indices]['txn_id'].astype(str).tolist()
        
        # 5. Update Registry for Consensus
        state_registry.anomaly_flagged = flagged_ids
        state_registry.update_status("Anomaly_Agent", "SUCCESS")
        
        return {
            "agent_id": "Anomaly_Agent",
            "status": "SUCCESS",
            "method": "Isolation Forest",
            "flagged_count": len(flagged_ids),
            "message": f"Isolation Forest identified {len(flagged_ids)} outliers."
        }
    except Exception as e:
        return {"status": "ERROR", "message": str(e)}