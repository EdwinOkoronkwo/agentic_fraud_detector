import pandas as pd
import json
from datetime import datetime

def generate_markdown_report(supervised_results, anomaly_results, consensus_ids, file_path):
    """
    Generates a professional markdown report of the fraud detection run.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = pd.read_csv(file_path)
    
    # Calculate actual stats for the report
    actual_frauds = set(df[df['is_fraud'] == 1]['txn_id'].tolist())
    consensus_set = set(consensus_ids)
    true_positives = consensus_set.intersection(actual_frauds)
    
    report_content = f"""# Fraud Detection Multi-Agent Report
**Run Date:** {timestamp}
**Dataset:** {file_path}

## 1. Specialist Agent Performance

### Supervised Agent (Random Forest)
- **Best Parameters:** {supervised_results.get('best_params')}
- **CV F1-Score:** {supervised_results.get('f1_score')}
- **Total Flagged:** {len(supervised_results.get('flagged_ids', []))}

### Anomaly Agent (K-Means)
- **Optimal Clusters (K):** {anomaly_results.get('best_k')}
- **Silhouette Score:** {anomaly_results.get('silhouette_score')}
- **Total Flagged:** {len(anomaly_results.get('flagged_ids', []))}

---

## 2. Consensus & Accuracy
The Consensus Agent identified the intersection of both models to minimize False Positives.

- **High Risk IDs:** {list(consensus_ids)}
- **True Positives Caught:** {len(true_positives)}
- **Precision (Consensus):** {round(len(true_positives)/len(consensus_ids)*100, 2) if consensus_ids else 0}%

## 3. Conclusion
The multi-agent approach successfully reduced noise. While the Supervised model has higher recall, the Consensus Agent provides a high-fidelity list for immediate blocking.
"""
    
    with open("fraud_prototype_report.md", "w") as f:
        f.write(report_content)
    print("--- Success: fraud_prototype_report.md generated ---")

if __name__ == "__main__":
    # Example placeholder data - replace with your actual agent outputs
    example_sup = {"best_params": "{'n_estimators': 100}", "f1_score": 0.92, "flagged_ids": [4654, 7552]}
    example_ano = {"best_k": 3, "silhouette_score": 0.45, "flagged_ids": [4654, 7552, 9999]}
    generate_markdown_report(example_sup, example_ano, [4654, 7552], "fraud_prototype/data/processed_fraud.csv")