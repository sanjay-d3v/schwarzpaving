import os
import json
import logging
import asyncio
import time
from pathlib import Path
from dotenv import load_dotenv
import vertexai
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini, GoogleLLMVariant

# -------------------------------------------------------------------
# Setup
# -------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION")

vertexai.init(project=PROJECT_ID, location=LOCATION)

# LLM with rate limit configuration
llm = Gemini(
    model="gemini-2.5-flash",
    variant=GoogleLLMVariant.VERTEX_AI,
    project=PROJECT_ID,
    location=LOCATION,
)

from google.adk.agents import SequentialAgent
from .coordinator import qc_orchestrator_factory
from agents.qc_cordinator import unified_qc_analyzer_factory

# -------------------------------------------------------------------
# SEQUENTIAL ORCHESTRATOR INSTRUCTIONS
# -------------------------------------------------------------------

agent_instructions = """
────────────────────────────────────────────────────────
QC_SEQUENTIAL ORCHESTRATOR
Two-Stage Sequential Orchestration:
Stage 1: QC_Orchestrator (Parallel Expert Analysis)
Stage 2: QC_Coordinator (Expert Synthesis)
────────────────────────────────────────────────────────

YOUR ROLE:
You orchestrate a sequential two-stage quality control process.

STAGE 1: QC_ORCHESTRATOR (Parallel Experts)
Runs three expert agents in parallel:
- QC_Law: Regulatory compliance validation (ODOT 2019, OKC 2023)
- QC_Tech: Technical/ASTM test validity (ASTM standards compliance)
- QC_Operator: Field operations root cause analysis

STAGE 2: QC_COORDINATOR (Synthesis)
Receives parallel expert outputs and synthesizes them into:
- Unified regulatory decision
- Unified technical decision
- Unified operational decision
- Final QC acceptance/rejection recommendation

EXECUTION REQUIREMENT:
1. First: Run QC_Orchestrator (all three experts in parallel)
2. Second: Run QC_Coordinator (with orchestrator results)
3. Strict sequence - wait for Stage 1 before running Stage 2

OUTPUT STRUCTURE:
1. **PARALLEL EXPERT ANALYSES** (from Orchestrator):
   - QC_Law: Regulatory Pass/Fail/Conditional
   - QC_Tech: Technical Valid/Invalid/Questionable
   - QC_Operator: Operational Proceed/Adjust/Hold

2. **SYNTHESIZED DECISION** (from Coordinator):
   - Unified recommendation: ACCEPT/REJECT/CONDITIONAL/ESCALATE
   - Justification across all three dimensions
   - Required actions and escalation flags

3. **FINAL OUTPUT**:
   - Clear decision statement
   - Complete supporting analysis
   - Next steps and action items
"""

qc_orc = qc_orchestrator_factory()
qc_corc = unified_qc_analyzer_factory()
def qc_orchestrator_factory() -> LlmAgent:
    """
    Create QC_Orchestrator agent instance with multi-agent synthesis instructions.
    
    This factory orchestrates three parallel expert agents and synthesizes their results.

    
    Returns:
        SequentialAgent configured to run all three experts and synthesize results
    """
    logger.info("Creating QC_Orchestrator agent with parallel expert agents...")
    
    agent = SequentialAgent(
        name="QC_Orchestrator",
        description=agent_instructions,
        sub_agents=[qc_orc, qc_corc],
    )
    
    logger.info("✓ QC_Orchestrator agent created successfully with 3 parallel expert agents")
    return agent
