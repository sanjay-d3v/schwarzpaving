"""
Orchestrator Package - Routes queries through QC agents in parallel
Complete end-to-end pipeline: Query → Parallel Agents → Coordinator → Master
"""

from .orchestrator import (
    query_all_agents,
    send_to_master,
    full_qc_analysis,
    format_analysis_for_ui,
    handle_orchestrator_request,
    orchestrator,
    orchestrator_agent_factory,
)

# ADK requires root_agent to be exposed at module level
root_agent = orchestrator

__all__ = [
    "query_all_agents",
    "send_to_master",
    "full_qc_analysis",
    "format_analysis_for_ui",
    "handle_orchestrator_request",
    "orchestrator",
    "root_agent",
    "orchestrator_agent_factory",
]

__version__ = "1.0.0"
__author__ = "QC System"
