"""
Sequential Agents Root Agent
Entry point for ADK framework
"""

import logging
from .coordinator import qc_orchestrator

logger = logging.getLogger(__name__)

# Root agent for ADK framework - the orchestrator as entry point
root_agent = qc_orchestrator

logger.info("Sequential Agents root_agent initialized: QC_Orchestrator")
