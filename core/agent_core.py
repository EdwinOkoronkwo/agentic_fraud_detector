from pydantic import BaseModel, Field
from typing import List, Dict

class AgentRegistry(BaseModel):
    supervised_flagged: List[str] = Field(default_factory=list)
    anomaly_flagged: List[str] = Field(default_factory=list)
    file_path: str = ""
    
    # ADDED THE MISSING AGENTS HERE
    agent_states: Dict[str, str] = {
        "EDA_Analyst": "PENDING",        # Added: Tracks initial analysis
        "Data_Engineer": "PENDING",
        "Data_Quality_Lead": "PENDING",  # Added: Tracks data verification
        "Supervised_Agent": "PENDING",
        "Anomaly_Agent": "PENDING",
        "Modeling_Critic": "PENDING", 
        "Consensus_Agent": "PENDING"
    }

    def reset_modeling(self):
        """Clears old flags to prevent 0.0000 precision errors on re-runs."""
        self.supervised_flagged = []
        self.anomaly_flagged = []
        self.agent_states["Supervised_Agent"] = "PENDING"
        self.agent_states["Anomaly_Agent"] = "PENDING"

    def update_status(self, agent_name: str, status: str):
        if agent_name in self.agent_states:
            self.agent_states[agent_name] = status

# Singleton instance
state_registry = AgentRegistry()