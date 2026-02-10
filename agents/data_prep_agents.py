from autogen_agentchat.agents import AssistantAgent
from tools.eda_tool import run_eda
from tools.preprocess_smote import apply_smote, generate_eda_plots, scale_features

from pydantic import BaseModel
from typing import Literal, Optional

class QualityVerdict(BaseModel):
    status: Literal["VERIFIED", "REJECTED"]
    current_balance: str  # e.g., "2000 vs 2000"
    error_details: Optional[str] = None
    instruction_for_engineer: Optional[str] = None
    termination_signal: Optional[Literal["DATA_VERIFIED"]] = None

def create_data_prep_team(model_client):
    # 1. ANALYST (Observation only)
    eda_agent = AssistantAgent(
        name="EDA_Analyst",
        model_client=model_client,
        system_message="""You are an EDA Specialist. 
        Your job is to interpret the results of 'generate_eda_plots'. 
        Look at the correlation matrix and identify which features (like 'amt') 
        have the strongest relationship with 'is_fraud'."""
    )

    # 2. ENGINEER (Execution)
    # Inside data_prep_agents.py
    data_engineer = AssistantAgent(
        name="Data_Engineer",
        model_client=model_client,
        tools=[generate_eda_plots, scale_features, apply_smote],
        system_message="""You are a Data Engineer. 
        The target column for this project is 'is_fraud'. 
        Never use 'class' or 'target' as the column name.
        Always execute generate_eda_plots, scale_features, and apply_smote in order."""
    )
    # 3. QUALITY LEAD (Verification)
    data_critic = AssistantAgent(
        name="Data_Quality_Lead",
        model_client=model_client,
        system_message="""You are the Quality Lead. 
        You MUST verify three things:
        - Did 'correlation_matrix.png' get created?
        - Is the 'balanced_fraud_data.csv' saved?
        - Are the final counts exactly 50/50?
        Once all three are true, say: DATA_VERIFIED."""
    )

    return [eda_agent, data_engineer, data_critic]