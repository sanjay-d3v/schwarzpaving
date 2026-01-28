"""
Sequential Agents Module
Root agent: qc_orchestrator_factory from co_sec
"""

from .co_sec import qc_orchestrator_factory

# Root agent for ADK framework - only this agent runs
root_agent = qc_orchestrator_factory()

__all__ = ["root_agent"]