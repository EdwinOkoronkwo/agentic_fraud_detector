import pandas as pd
from typing import Any
from core.agent_core import state_registry

# Added **kwargs to safely ignore agent-hallucinated arguments
def calculate_accuracy(file_path: str): # No kwargs at all
    """
    Computes the intersection of Supervised and Anomaly flags.
    Args:
        file_path (str): The path to the balanced CSV file.
    """
    try:
        clean_path = file_path.strip("'").strip('"')
        
        # USE the cleaned path here
        df = pd.read_csv(clean_path) 
        
        # 2. Gather Flags from the Global Registry
        sup_flags = set(map(str, state_registry.supervised_flagged))
        ano_flags = set(map(str, state_registry.anomaly_flagged))
        
        # 3. Manual Consensus Calculation (The Intersection)
        consensus_flags = sup_flags.intersection(ano_flags)

        # --- DIAGNOSTIC CHECK ---
        if len(sup_flags) > 0 and len(ano_flags) > 0 and len(consensus_flags) == 0:
            return f"""
    --- FINAL EVALUATION REPORT ---
    Status: DESYNC_ERROR
    Supervised found {len(sup_flags)} flags.
    Anomaly found {len(ano_flags)} flags.
    Zero overlap detected.
    Sample Supervised: {list(sup_flags)[:2]}
    Sample Anomaly: {list(ano_flags)[:2]}
            """
        
        # 3. Ground Truth Setup
        if 'is_fraud' not in df.columns:
            return "ERROR: 'is_fraud' column missing for evaluation."
            
        if 'txn_id' in df.columns:
            actual_fraud = set(map(str, df[df['is_fraud'] == 1]['txn_id']))
        else:
            actual_fraud = set(map(str, df[df['is_fraud'] == 1].index))

        # 4. Manual Metric Computation
        tp = len(consensus_flags.intersection(actual_fraud))
        fp = len(consensus_flags - actual_fraud)
        fn = len(actual_fraud - consensus_flags)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # 5. Explanatory Report
        report = f"""
--- FINAL EVALUATION REPORT ---
### Strategy: Dual-Agent Consensus
The metrics below represent the performance of the system when **both** agents agree.

### Raw Counts
- Total Transactions: {len(df)}
- Supervised Agent Flags: {len(sup_flags)}
- Anomaly Agent Flags: {len(ano_flags)}
- **Combined Consensus Flags**: {len(consensus_flags)}

### Performance
- **Precision**: {precision:.4f}
- **Recall**: {recall:.4f}
- **F1-Score**: {f1:.4f}

### Logic Explanation
Enforced a "double-check" protocol. Precision measures consensus quality; Recall measures coverage of known fraud.
"""
        state_registry.update_status("Consensus_Agent", "SUCCESS")
        return report

    except Exception as e:
        return f"ERROR in evaluation: {str(e)}"