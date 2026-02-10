from typing import Literal
from autogen_agentchat.agents import AssistantAgent
from pydantic import BaseModel
from tools.anomaly_tool import run_anomaly_detection
from tools.evaluator_tool import calculate_accuracy
from tools.supervised_tools import run_supervised_analysis

class ModelingVerdict(BaseModel):
    supervised_status: Literal["PENDING", "SUCCESS", "FAILED"]
    anomaly_status: Literal["PENDING", "SUCCESS", "FAILED"]
    ready_for_consensus: bool
    command: Literal["WAIT", "RUN_CONSENSUS", "TERMINATE"]

def create_modeling_team(model_client, data_path):
    
    # 1. SUPERVISED SPECIALIST
    supervised_agent = AssistantAgent(
        name="Supervised_Agent",
        model_client=model_client,
        tools=[run_supervised_analysis],
        system_message=f"""PROTOCOL: Run 'run_supervised_analysis' on '{data_path}'. 
        IMPORTANT: Extract 'txn_id' for flagged rows and save to registry. 
        The target column is 'is_fraud'. 
        Do NOT use 'isFraud' or 'target'. 
        Call run_supervised_analysis with target_col='is_fraud
        Once done, say 'SUPERVISED_COMPLETE'."""
    )

    # 2. ANOMALY SPECIALIST
    anomaly_agent = AssistantAgent(
        name="Anomaly_Agent",
        model_client=model_client,
        tools=[run_anomaly_detection],
        system_message="""You are the Anomaly Detection Specialist using Isolation Forest.
        
        TASK: When you receive a file path, immediately EXECUTE the 'run_anomaly_detection' tool.
        
        STRICT RULES:
        IMPORTANT: The target column is 'is_fraud'. 
        Do NOT use 'isFraud' or 'target'. 
        Call run_supervised_analysis with target_col='is_fraud'.
        1. Do not output JSON in a markdown block unless you are actually calling the tool.
        2. Your priority is tool execution, not conversation.
        3. After execution, summarize how Isolation Forest finds outliers by isolating sparse data points."""
        )

    # 3. MODELING CRITIC (Structured Gatekeeper)
# 3. MODELING CRITIC (Hardened Gatekeeper)
    modeling_critic = AssistantAgent(
        name="Modeling_Critic",
        model_client=model_client,
        system_message="""You are the Modeling Supervisor. 

        OPTIMIZATION PROTOCOL:
        1. If Combined Consensus Flags < 500 and Total Transactions are 4000, the system is 'Under-Reporting'.
        2. Command the Anomaly_Agent: 'Increase your contamination parameter to 0.25 to capture more potential outliers.'
        3. ONLY command 'RUN_CONSENSUS' when you see a healthy balance between precision and coverage.
        4. If Recall is below 0.20, do NOT sign off. Demand a re-run with relaxed parameters."""
    )

    # 4. CONSENSUS AGENT
    # 4. CONSENSUS AGENT (The Value Maximizer)
    consensus_agent = AssistantAgent(
        name="Consensus_Agent",
        model_client=model_client,
        tools=[calculate_accuracy],
        system_message="""You are the Strategic Evaluator.

        IMPROVED CONSENSUS LOGIC:
        1. Beyond a 'Strict Intersection', you are now authorized to evaluate 'Weighted Agreement'.
        2. If a transaction is flagged by the Supervised_Agent with high confidence (>0.9) but missed by the Anomaly_Agent, 
           flag it for 'Secondary Review' instead of discarding it.
        3. Goal: Move the Recall from ~10% to at least 25% without dropping Precision below 0.95.
        4. Call 'calculate_accuracy' and if F1-Score < 0.30, identify the bottleneck and command a parameter shift."""
    )
    return [supervised_agent, anomaly_agent, modeling_critic, consensus_agent]