"""
PaveIQ QC Agents Package
Provides specialized QC agents for asphalt paving quality control.
"""

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import all QC agent instances (simplified factory pattern)
try:
    from .qc_law_agent import qc_law
    from .qc_tech_agent import qc_tech
    from .qc_cordinator import unified_qc_analyzer
    from .qc_master_agent_new import qc_master
    logger.info("✓ All QC agents loaded successfully")
except ImportError as e:
    logger.warning(f"⚠️ Some QC agents could not be loaded: {e}")

__all__ = [
    "qc_law",
    "qc_tech", 
    "unified_qc_analyzer",
    "qc_master",
]