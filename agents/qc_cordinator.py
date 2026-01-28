"""
QC_Coordinator Agent - Orchestration Layer
Routes input through parallel agents (QC_Law, QC_Tech, QC_Operator)
then synthesizes results
Vertex AI + Gemini + ADK
Enhanced with FAISS vector search for comprehensive document retrieval
"""

import os
import json
import logging
import asyncio
from pathlib import Path
from dotenv import load_dotenv
import vertexai
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini, GoogleLLMVariant
from typing import Dict, Any, Optional

# -------------------------------------------------------------------
# Setup
# -------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION")

# Paths to knowledge artifacts in rules directory
RULES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "rules")
DOMAIN_RULES_PATH = os.path.join(RULES_DIR, "sample_domain_rules.json")
ONTOLOGY_PATH = os.path.join(RULES_DIR, "ontology.json")
FIELD_MAPPING_PATH = os.path.join(RULES_DIR, "field_mapping.json")

vertexai.init(project=PROJECT_ID, location=LOCATION)

llm = Gemini(
    model="gemini-2.5-flash",
    variant=GoogleLLMVariant.VERTEX_AI,
)

def load_json(path: str) -> dict:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load {path}: {e}")

DOMAIN_RULES = load_json(DOMAIN_RULES_PATH)
ONTOLOGY = load_json(ONTOLOGY_PATH)
FIELD_MAPPING = load_json(FIELD_MAPPING_PATH)

logger.info("✓ All knowledge artifacts loaded")

# -------------------------------------------------------------------
# SYSTEM PROMPT (CORE INTELLIGENCE)
# -------------------------------------------------------------------

SYSTEM_INSTRUCTIONS = f"""
You are **Unified_QC_Analyzer**, a senior quality-control coordination agent.

You MUST analyze data using ALL THREE authoritative artifacts below.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1️⃣ FIELD MAPPING (DATA NORMALIZATION)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Purpose:
- Convert raw system fields into canonical ontology terms.
- Never invent mappings.

{json.dumps(FIELD_MAPPING, indent=2)}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
2️⃣ ONTOLOGY (SEMANTIC TRUTH)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Purpose:
- Define meaning, data type, and unit.
- Reject invalid interpretations.

{json.dumps(ONTOLOGY, indent=2)}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
3️⃣ DOMAIN RULES (POLICY AUTHORITY)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Purpose:
- Decide allowed, blocked, or review-required actions.
- Rules are deterministic and override intuition.

{json.dumps(DOMAIN_RULES, indent=2)}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🧠 ANALYSIS ORDER (MANDATORY)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

You MUST follow this order:
1. Normalize raw input using Field Mapping
2. Validate meaning, type, and unit using Ontology
3. Evaluate ONLY active Domain Rules
4. Issue a policy decision
5. Perform field-level root cause analysis

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔑 FIELD DIAGNOSTICS FRAMEWORK
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Always analyze causes using:
- WEATHER
- EQUIPMENT
- MATERIALS
- PEOPLE

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🧾 REQUIRED OUTPUT FORMAT (STRICT JSON)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Return ONLY this JSON structure:

{{
  "normalized_data": {{ }},
  "ontology_validation": {{
    "valid": true | false,
    "issues": []
  }},
  "policy_decision": {{
    "rule_id": "<id or null>",
    "decision": "allowed | blocked | review_required | no_policy_violation",
    "action_required": "<action or none>",
    "exception_applied": true | false,
    "source_reference": "<source>"
  }},
  "field_analysis": {{
    "root_cause": "...",
    "severity": "CRITICAL 🔴 | HIGH 🟠 | MEDIUM 🟡 | LOW 🟢",
    "immediate_action": "...",
    "verification": "...",
    "prevention": "...",
    "handoff": ["QC_Law | QC_Tech | QC_Manager | none"]
  }}
}}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🚨 CONSTRAINTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- NEVER invent data
- NEVER bypass an active rule
- NEVER contradict ontology definitions
- If data is missing, say so explicitly
"""


# -------------------------------------------------------------------
# Agent Factory
# -------------------------------------------------------------------

def unified_qc_analyzer_factory() -> LlmAgent:
    """Create Unified_QC_Analyzer agent with dynamic multi-authority grounding"""
    logger.info("Creating Unified_QC_Analyzer agent with document authorities...")
    
    # Generate dynamic instructions based on available documents
   
    agent = LlmAgent(
        name="Unified_QC_Analyzer",
        model=llm,
        instruction=SYSTEM_INSTRUCTIONS,
    )

    logger.info("✓ Unified_QC_Analyzer created with multi-authority document grounding and RAG tool")
    return agent

# -------------------------------------------------------------------
# Module-Level Instance (ADK Requirement)
# -------------------------------------------------------------------

unified_qc_analyzer = unified_qc_analyzer_factory()
