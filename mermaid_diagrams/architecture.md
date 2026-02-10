[ DATA INGESTION ]
       |
       v
+-----------------------------+
|    DATA PREPROCESSING       |
|-----------------------------|
| 1. Scaling & Normalization  |
| 2. SMOTE (Class Balancing)  |
| 3. EDA (Visual Analytics)   |
+-----------------------------+
       |
       | (Balanced Dataset)
       v
+--------------------------------------------+
|             HYBRID MODELING                |
|--------------------------------------------|
| [ Supervised Learning ] [ Anomaly Detect ] |
| (XGBoost/RNN Logic)     (Isolation Forest) |
+--------------------------------------------+
       |
       | (Probabilistic Scores)
       v
+-----------------------------+
|     CONSENSUS ENGINE        |
|-----------------------------|
| Logic: "Strict Dual-Check"  |
+-----------------------------+
       |
       v
+-----------------------------+
|    CONSOLIDATED REPORT      |
|-----------------------------|
| - Accuracy/F1 Metrics       |
| - Financial Impact (ROI)    |
| - Audit Trail (SHA-256)     |
+-----------------------------+