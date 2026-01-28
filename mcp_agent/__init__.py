from .agent import root_agent_factory

root_agent = root_agent_factory()   # <--- MUST be named root_agent
__all__ = ["root_agent"]