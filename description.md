Executive Summary: Multi-Agent Fraud Consensus Framework

The system is a self-orchestrating AI pipeline designed to maximize fraud detection precision. 
It utilizes a Multi-Agent System (MAS) to manage two distinct lifecycle phases: Automated Data Engineering 
(handling EDA and class balancing via SMOTE) and Hybrid Modeling. By employing a unique "Dual-Agent Consensus" protocol, 
the system requires agreement between Supervised Learning and Unsupervised Anomaly detection before flagging a transaction. 
This "double-check" logic intentionally prioritizes a zero false-positive rate (1.0 Precision), ensuring high-security 
decision-making and an immutable, audit-ready record for financial compliance.


Project Overview

The project is a Modular AI Orchestration Pipeline designed to solve the "False Positive" problem in financial fraud detection. It uses a Multi-Agent System (MAS) to manage the entire lifecycle of fraud analysis—from raw data preparation to a high-security "double-check" consensus between different machine learning models.
Phase 1: Automated Data Engineering (The Prep Team)

The system first deploys a specialized team of agents to transform raw, imbalanced transaction data into a model-ready dataset.

    EDA & Quality Control: The EDA_Analyst and Data_Quality_Lead identify patterns and ensure the data isn't corrupted.

    Class Balancing (SMOTE): The Data_Engineer applies synthetic oversampling to ensure a 50/50 balance between "Fraud" and "Normal" cases, preventing the AI from simply ignoring rare fraud events.

Phase 2: Hybrid Modeling (The Specialist Team)

Once the data is verified, the system spins up a second team to attack the problem from two different mathematical perspectives:

    Supervised Learning: One agent focuses on "Known Fraud" by training on historical labels (achieving a high F1-score of 0.998 in your logs).

    Unsupervised Anomaly Detection: A second agent uses Isolation Forests to find "Unknown Fraud" by identifying outliers that don't fit normal behavior.

Phase 3: Conservative Consensus & Validation

This is the "Brain" of the project. Instead of trusting one model, a Consensus Agent enforces a strict Dual-Agent Agreement protocol.

    Logic: A transaction is only flagged if both specialists agree it is fraud.

    The Result: This achieved a 1.00 Precision (0% False Positives). While it reduced the "Recall" (total fraud caught), it created a "Gold Standard" system that never accidentally blocks a legitimate customer's card.

Phase 4: Agentic Supervision (The Critic)

A Modeling Critic agent acts as a Level 5 Supervisor. It doesn't just watch; it executes a physical Python tool (calculate_accuracy) to verify the agents' claims against the actual data. It then cryptographically "locks" the results with a SHA-256 hash, creating an immutable audit trail for compliance.
Key Accomplishments

    Eliminated False Positives: Proved that agentic consensus can reach 100% precision.

    End-to-End Automation: The system moves from raw CSV to a signed Deployment Key ("DEPLOY_CLEARANCE_GRANTED_2024") without human intervention.

    Auditability: Built a system that is "Audit-Ready" for regulations like GDPR, featuring a full log of every agent's decision-making process.