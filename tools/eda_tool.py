import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

def run_eda(file_path: str):
    try:
        df = pd.read_csv(file_path)
        
        # 1. Ensure the output directory exists
        output_dir = "fraud_prototype"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 2. Check Imbalance (Crucial for the Data Quality Lead)
        if 'is_fraud' not in df.columns:
            return {"status": "ERROR", "message": "Column 'is_fraud' not found."}
            
        counts = df['is_fraud'].value_counts()
        imbalance_ratio = counts.get(1, 0) / counts.get(0, 1) # Avoid div by zero
        
        # 3. Visualize Original Distribution
        # Use numeric columns only for plotting to avoid TypeError
        plt.figure(figsize=(10, 6))
        
        # Focus on these specific features for the scatter plot
        # If 'dist_from_home' or 'amount' are missing, we use the first two numeric cols
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        x_axis = 'amount' if 'amount' in numeric_cols else numeric_cols[0]
        y_axis = 'dist_from_home' if 'dist_from_home' in numeric_cols else numeric_cols[1]

        sns.scatterplot(data=df, x=x_axis, y=y_axis, hue='is_fraud', alpha=0.5)
        plt.title(f"Original Data Distribution\nFraud Ratio: {imbalance_ratio:.4f}")
        
        plot_path = os.path.join(output_dir, "original_distribution.png")
        plt.savefig(plot_path)
        plt.close()

        print(f"📊 EDA Plot saved to: {plot_path}")
        print(f"🔍 Imbalance Ratio: {imbalance_ratio:.4f}")

        return {
            "status": "SUCCESS",
            "imbalance_ratio": imbalance_ratio,
            "counts": counts.to_dict(),
            "plot_path": os.path.abspath(plot_path),
            "numeric_columns": numeric_cols
        }
    except Exception as e:
        return {"status": "ERROR", "message": str(e)}