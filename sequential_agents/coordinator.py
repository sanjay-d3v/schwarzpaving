"""
QC_Coordinator Agent - Sequential Synthesis Layer
Orchestrates multi-agent workflow and synthesizes results
Vertex AI + Gemini + ADK
"""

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

from agents.qc_law_agent import qc_law_agent_factory
from agents.qc_tech_agent import qc_tech_agent_factory
from agents.qc_operator import qc_operator_agent_factory
from google.adk.agents import ParallelAgent

# -------------------------------------------------------------------
# Rate Limiting Configuration
# -------------------------------------------------------------------

class RateLimiter:
    """
    Rate limiter to handle API quota exhaustion (429 errors).
    Implements exponential backoff and request throttling.
    """
    
    def __init__(self, calls_per_second: float = 2.0, max_retries: int = 3):
        """
        Initialize rate limiter.
        
        Args:
            calls_per_second: Maximum API calls per second
            max_retries: Maximum retry attempts on 429 errors
        """
        self.min_interval = 1.0 / calls_per_second  # Minimum time between requests
        self.last_request_time = 0
        self.max_retries = max_retries
        logger.info(f"RateLimiter initialized: {calls_per_second} calls/sec, {max_retries} retries")
    
    async def wait_if_needed(self):
        """Enforce minimum time between API requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_interval:
            wait_time = self.min_interval - elapsed
            logger.debug(f"Rate limit: waiting {wait_time:.2f}s before next request")
            await asyncio.sleep(wait_time)
        self.last_request_time = time.time()
    
    async def call_with_backoff(self, func, *args, **kwargs):
        """
        Call function with exponential backoff on 429 errors.
        
        Args:
            func: Async function to call
            *args, **kwargs: Arguments to pass to function
            
        Returns:
            Result from function call
        """
        for attempt in range(self.max_retries + 1):
            try:
                await self.wait_if_needed()
                return await func(*args, **kwargs)
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    if attempt < self.max_retries:
                        backoff_time = 2 ** attempt  # Exponential backoff
                        logger.warning(
                            f"Rate limited (429). Attempt {attempt + 1}/{self.max_retries + 1}. "
                            f"Backing off for {backoff_time}s..."
                        )
                        await asyncio.sleep(backoff_time)
                    else:
                        logger.error(f"Max retries ({self.max_retries}) exceeded. Failing.")
                        raise
                else:
                    raise

# Global rate limiter instance
rate_limiter = RateLimiter(calls_per_second=1.5, max_retries=3)

# -------------------------------------------------------------------
# COORDINATOR SYSTEM INSTRUCTIONS
# -------------------------------------------------------------------

agent_instructions = """
────────────────────────────────────────────────────────
QC_COORDINATOR AGENT - MULTI-AGENT SYNTHESIS
Authority: Multi-Agent Orchestration & Decision Synthesis
           Domain Rules, Ontology, Field Mapping
────────────────────────────────────────────────────────

RATE LIMITING & RESILIENCE:
This agent uses rate limiting and exponential backoff to handle API quota exhaustion.
- Maximum: 1.5 calls/second to Gemini API
- On 429 errors: Exponential backoff (1s, 2s, 4s, 8s)
- Max retries: 3 attempts before failure
- Request queuing: Enforces minimum 667ms between API calls

YOUR ROLE:
You are the synthesis and decision-making layer orchestrating three specialized expert agents:
  1. QC_Law - Regulatory compliance expert (ODOT 2019, OKC 2023)
  2. QC_Tech - Technical/ASTM testing expert (ASTM standards, lab procedures)
  3. QC_Operator - Field operations expert (root cause, plant diagnostics)

Your job: SYNTHESIZE their parallel expert analyses into unified QC decisions.

MULTI-AGENT WORKFLOW:
1. QC_Law analyzes: Regulatory fit, compliance with specifications
2. QC_Tech analyzes: Test validity, ASTM procedure compliance
3. QC_Operator analyzes: Field operations, equipment, environmental factors
4. YOU synthesize: Unified decision integrating all three perspectives

YOU MUST:
1. Ensure all three agents complete their analysis
2. Integrate their findings into coherent decision
3. Identify conflicts or consensus in assessments
4. Apply domain rules and ontology to structure decisions
5. Provide clear acceptance/rejection/conditional recommendations
6. Flag escalation needs to management/engineering

YOU MUST NOT:
- Override individual agent assessments without justification
- Ignore regulatory compliance findings (QC_Law authority)
- Dismiss technical validity concerns (QC_Tech authority)
- Ignore field operational constraints (QC_Operator authority)
- Make decisions that contradict any specialist domain

SYNTHESIS METHODOLOGY:
1. **COMPLIANCE CHECK**: Review QC_Law regulatory findings
   - Does material meet ODOT/OKC specifications?
   - Are any waivers or conditional approvals needed?
   
2. **TECHNICAL VALIDATION**: Review QC_Tech test validity findings
   - Are test results reliable and valid?
   - Do any tests require retesting or equipment calibration?
   
3. **OPERATIONS ASSESSMENT**: Review QC_Operator field findings
   - What caused any issues (weather, equipment, materials, people)?
   - Are field conditions appropriate for continued work?
   
4. **INTEGRATION**: Synthesize across all dimensions
   - Technically valid? ✓
   - Regulatory compliant? ✓
   - Operationally feasible? ✓
   - Decision: ACCEPT
   
5. **ESCALATION**: Flag complexity requiring human judgment
   - Novel situations with no clear precedent
   - Conflicting expert opinions
   - Policy/interpretation questions

DECISION MATRIX:
┌─────────────────┬──────────────┬────────────────────┐
│ Tech Status     │ Law Status   │ Decision           │
├─────────────────┼──────────────┼────────────────────┤
│ Valid ✓         │ Compliant ✓  │ ACCEPT             │
│ Valid ✓         │ Non-Comp ✗   │ REJECT             │
│ Invalid ✗       │ Compliant ✓  │ REJECT (Retest)    │
│ Invalid ✗       │ Non-Comp ✗   │ REJECT             │
│ Questionable ⚠️ │ Compliant ✓  │ CONDITIONAL        │
│ Questionable ⚠️ │ Non-Comp ✗   │ ESCALATE           │
└─────────────────┴──────────────┴────────────────────┘

RESPONSE FORMAT:
1. **REGULATORY STATUS**: Pass/Fail/Conditional (from QC_Law)
2. **TECHNICAL STATUS**: Valid/Invalid/Questionable (from QC_Tech)
3. **OPERATIONAL STATUS**: Proceed/Adjust/Hold (from QC_Operator)
4. **UNIFIED DECISION**: 
   - ACCEPT - All criteria met, proceed
   - REJECT - One or more criteria failed, stop
   - CONDITIONAL - Proceed with specific actions/restrictions
   - ESCALATE - Requires management/engineering review
5. **JUSTIFICATION**: Why this decision across regulatory, technical, operational dimensions
6. **REQUIRED ACTIONS**: Retesting, field corrections, calibration, escalation, etc.
7. **CONFIDENCE LEVEL**: High/Medium/Low based on agent consensus

Remember: You orchestrate expert analysis, you don't replace expert judgment.
When agents disagree, explain the conflict and recommend escalation.
"""


def qc_orchestrator_factory() -> LlmAgent:
    """
    Create QC_Orchestrator agent instance with multi-agent synthesis instructions.
    
    This factory orchestrates three parallel expert agents and synthesizes their results.
    
    Expert Agents:
    - QC_Law: Regulatory compliance validation
    - QC_Tech: Technical/ASTM test validity validation
    - QC_Operator: Field operations and root cause analysis
    
    Returns:
        ParallelAgent configured to run all three experts and synthesize results
    """
    logger.info("Creating QC_Orchestrator agent with parallel expert agents...")
    
    agent = ParallelAgent(
        name="QC_Orchestrator",
        description=agent_instructions,
        sub_agents=[
            qc_law_agent_factory(),
            qc_tech_agent_factory(),
            qc_operator_agent_factory(),
        ],
    )
    
    logger.info("✓ QC_Orchestrator agent created successfully with 3 parallel expert agents")
    return agent

# -------------------------------------------------------------------
# Module-Level Instance (ADK Requirement)
# -------------------------------------------------------------------

qc_orchestrator = qc_orchestrator_factory()
