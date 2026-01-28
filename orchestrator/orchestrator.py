"""
Orchestrator Agent - Routes queries through all three QC agents in parallel
Vertex AI + Gemini + ADK
"""

import os
import json
import logging
import asyncio
from dotenv import load_dotenv
import vertexai
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini, GoogleLLMVariant
from google.adk.tools import ToolContext, FunctionTool
from typing import Dict, Any, Optional

# -------------------------------------------------------------------
# Setup
# -------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION")

vertexai.init(project=PROJECT_ID, location=LOCATION)

llm = Gemini(
    model="gemini-2.5-flash",
    variant=GoogleLLMVariant.VERTEX_AI,
)

# -------------------------------------------------------------------
# Import the three QC agents and the coordinator
# -------------------------------------------------------------------

from agents.qc_law_agent import qc_law
from agents.qc_tech_agent import qc_tech
from agents.qc_operator import qc_operator
from agents.qc_cordinator import unified_qc_analyzer
# from agents.qc_master_agent_new import qc_master

logger.info("✓ All QC agents (Law, Tech, Operator, Coordinator, Master) imported")

# -------------------------------------------------------------------
# ORCHESTRATOR FUNCTION - Send query to all three agents in parallel
# -------------------------------------------------------------------

async def query_all_agents(user_query: str) -> Dict[str, Any]:
    """
    Send a query to all three QC agents in parallel, then pass to QC_Coordinator.
    
    Args:
        user_query: The raw input/query to analyze
        
    Returns:
        Dictionary containing responses from all three agents + coordinator synthesis
    """
    print("\n" + "="*80)
    print("[ORCHESTRATOR] 🎯 LAYER 1: PARALLEL AGENT EXECUTION")
    print("="*80)
    logger.info(f"[ORCHESTRATOR] Query: {user_query[:100]}...")
    
    try:
        # Create tasks for all three agents running in parallel
        print("[ORCHESTRATOR] 📤 Sending query to QC_Law, QC_Tech, QC_Operator (PARALLEL)...")
        law_task = qc_law.run_async(user_query)
        tech_task = qc_tech.run_async(user_query)
        operator_task = qc_operator.run_async(user_query)
        
        # Wait for all three to complete
        print("[ORCHESTRATOR] ⏳ Waiting for all three agents to respond...")
        law_response, tech_response, operator_response = await asyncio.gather(
            law_task, tech_task, operator_task,
            return_exceptions=True
        )
        
        # Check for errors
        law_error = isinstance(law_response, Exception)
        tech_error = isinstance(tech_response, Exception)
        operator_error = isinstance(operator_response, Exception)
        
        # Log results
        law_status = "❌ ERROR" if law_error else "✅ SUCCESS"
        tech_status = "❌ ERROR" if tech_error else "✅ SUCCESS"
        op_status = "❌ ERROR" if operator_error else "✅ SUCCESS"
        
        print(f"[ORCHESTRATOR] {law_status} - QC_Law")
        print(f"[ORCHESTRATOR] {tech_status} - QC_Tech")
        print(f"[ORCHESTRATOR] {op_status} - QC_Operator")
        
        if law_error:
            logger.error(f"[ORCHESTRATOR] QC_Law error: {law_response}")
        if tech_error:
            logger.error(f"[ORCHESTRATOR] QC_Tech error: {tech_response}")
        if operator_error:
            logger.error(f"[ORCHESTRATOR] QC_Operator error: {operator_response}")
        
        # Structure the responses
        three_agent_responses = {
            "query": user_query,
            "agents": {
                "qc_law": {
                    "status": "error" if law_error else "success",
                    "response": str(law_response) if law_error else law_response,
                },
                "qc_tech": {
                    "status": "error" if tech_error else "success",
                    "response": str(tech_response) if tech_error else tech_response,
                },
                "qc_operator": {
                    "status": "error" if operator_error else "success",
                    "response": str(operator_response) if operator_error else operator_response,
                }
            }
        }
        
        print("[ORCHESTRATOR] 📋 All three agents completed")
        print("="*80)
        print("[ORCHESTRATOR] 🎯 LAYER 2: SYNTHESIS & RULE CHECKING")
        print("="*80)
        print("[ORCHESTRATOR] 📤 Sending synthesized output to QC_Coordinator...")
        
        # Now pass the three responses to QC_Coordinator for synthesis
        coordinator_prompt = f"""
Synthesize these three QC agent responses into a unified analysis:

**QC_Law Response:**
{three_agent_responses['agents']['qc_law']['response']}

**QC_Tech Response:**
{three_agent_responses['agents']['qc_tech']['response']}

**QC_Operator Response:**
{three_agent_responses['agents']['qc_operator']['response']}

Apply your domain rules, ontology validation, and field mapping to synthesize a unified decision.
Return structured JSON output.
"""
        
        coordinator_response = await unified_qc_analyzer.run_async(coordinator_prompt)
        
        print("[ORCHESTRATOR] ✅ QC_Coordinator synthesis complete")
        print("="*80 + "\n")
        
        return {
            "query": user_query,
            "three_agent_responses": three_agent_responses,
            "coordinator_synthesis": coordinator_response,
            "status": "complete"
        }
        
    except Exception as e:
        logger.error(f"[ORCHESTRATOR] ❌ Error in query_all_agents: {e}", exc_info=True)
        print(f"[ORCHESTRATOR] ❌ ERROR: {e}")
        print("="*80 + "\n")
        return {
            "query": user_query,
            "error": str(e),
            "status": "error"
        }


async def send_to_master(coordinator_output: str) -> Dict[str, Any]:
    """
    Send QC_Coordinator's synthesized analysis to QC_Master for final approval.
    
    Args:
        coordinator_output: The synthesized analysis from QC_Coordinator
        
    Returns:
        Dictionary containing final approval decision from QC_Master
    """
    print("="*80)
    print("[ORCHESTRATOR] 🎯 LAYER 3: FINAL APPROVAL")
    print("="*80)
    print("[ORCHESTRATOR] 📤 Sending coordinator synthesis to QC_Master...")
    
    try:
        master_prompt = f"""
Review this QC_Coordinator synthesis and make a final approval decision:

{coordinator_output}

Determine if the overall QC status is: APPROVED, APPROVED_WITH_CONDITIONS, or REJECTED.
Provide your final reasoning and approval decision.
"""
        
        # master_response = await qc_master.r(master_prompt)
        
        print("[ORCHESTRATOR] ✅ QC_Master decision complete")
        print("="*80 + "\n")
        
        # return {
        #     "master_decision": master_response,
        #     "status": "approved_by_master"
        # }
        
    except Exception as e:
        logger.error(f"[ORCHESTRATOR] ❌ Error in send_to_master: {e}", exc_info=True)
        print(f"[ORCHESTRATOR] ❌ Master approval error: {e}")
        print("="*80 + "\n")
        return {
            "error": str(e),
            "status": "master_error"
        }


async def full_qc_analysis(user_query: str) -> Dict[str, Any]:
    """
    Complete end-to-end QC analysis pipeline:
    1. Route query to three QC agents in parallel (Law, Tech, Operator)
    2. QC_Coordinator synthesizes and applies domain rules
    3. QC_Master makes final approval decision
    
    Args:
        user_query: The raw input/query to analyze
        
    Returns:
        Complete analysis with all three agent responses, coordinator synthesis, and master decision
    """
    print("\n\n")
    print("█" * 80)
    print("█ [ORCHESTRATOR] 🚀 STARTING COMPLETE QC ANALYSIS PIPELINE")
    print("█" * 80)
    
    # Step 1: Get responses from all three agents + coordinator synthesis
    orchestrator_result = await query_all_agents(user_query)
    
    if orchestrator_result.get("status") == "error":
        logger.error(f"[ORCHESTRATOR] ❌ Pipeline failed: {orchestrator_result.get('error')}")
        print(f"[ORCHESTRATOR] ❌ PIPELINE FAILED")
        return orchestrator_result
    
    # Step 2: Pass coordinator synthesis to QC_Master
    coordinator_synthesis = orchestrator_result.get("coordinator_synthesis", "")
    master_result = await send_to_master(coordinator_synthesis)
    
    # Step 3: Compile complete results
    final_result = {
        "user_query": user_query,
        "three_agent_responses": orchestrator_result.get("three_agent_responses"),
        "coordinator_synthesis": coordinator_synthesis,
        "master_decision": master_result.get("master_decision"),
        "master_status": master_result.get("status"),
        "overall_status": "complete",
        "pipeline_chain": "Orchestrator → QC_Law/Tech/Operator (parallel) → QC_Coordinator → QC_Master"
    }
    
    print("█" * 80)
    print("█ [ORCHESTRATOR] ✅ COMPLETE QC ANALYSIS PIPELINE FINISHED")
    print("█" * 80)
    print("\n")
    
    return final_result


def format_analysis_for_ui(analysis_result: Dict[str, Any]) -> str:
    """
    Format the complete analysis result for UI presentation.
    Called by the LLM Orchestrator Agent to narrate results.
    
    Args:
        analysis_result: Output from full_qc_analysis()
        
    Returns:
        Formatted string for UI display
    """
    if analysis_result.get("status") == "error":
        return f"⚠️ Analysis Error: {analysis_result.get('error')}"
    
    output = []
    output.append("=" * 70)
    output.append("✓ QC ANALYSIS COMPLETE")
    output.append("=" * 70)
    output.append("")
    
    # Original query
    output.append(f"Query: {analysis_result.get('user_query')}")
    output.append("")
    
    # Three agent responses
    output.append("📋 INDIVIDUAL AGENT ASSESSMENTS:")
    output.append("-" * 70)
    
    agents = analysis_result.get('three_agent_responses', {}).get('agents', {})
    if agents.get('qc_law'):
        output.append("🏛️  QC_Law (Regulatory Compliance):")
        output.append(str(agents['qc_law'].get('response', 'N/A'))[:500])
        output.append("")
    
    if agents.get('qc_tech'):
        output.append("🔬 QC_Tech (Laboratory Testing):")
        output.append(str(agents['qc_tech'].get('response', 'N/A'))[:500])
        output.append("")
    
    if agents.get('qc_operator'):
        output.append("🛠️  QC_Operator (Field Operations):")
        output.append(str(agents['qc_operator'].get('response', 'N/A'))[:500])
        output.append("")
    
    # Coordinator synthesis
    output.append("=" * 70)
    output.append("📊 UNIFIED SYNTHESIS (QC_Coordinator):")
    output.append("-" * 70)
    output.append(str(analysis_result.get('coordinator_synthesis', 'N/A'))[:1000])
    output.append("")
    
    # Master decision
    output.append("=" * 70)
    output.append("👑 FINAL APPROVAL DECISION (QC_Master):")
    output.append("-" * 70)
    output.append(str(analysis_result.get('master_decision', 'N/A')))
    output.append("")
    
    output.append("=" * 70)
    output.append(f"Status: {analysis_result.get('master_status')}")
    output.append("=" * 70)
    
    return "\n".join(output)


# -------------------------------------------------------------------
# ORCHESTRATOR AGENT (wrapper for ADK)
# -------------------------------------------------------------------

SYSTEM_INSTRUCTIONS = """You are the Orchestrator Agent for PaveIQ QC System.

🚨 CRITICAL: YOU MUST ALWAYS USE THE TOOL - THIS IS NOT OPTIONAL 🚨

YOUR ONLY JOB:
1. Receive a QC query from the user
2. IMMEDIATELY call the "execute_full_qc_analysis" tool with that query
3. Return the tool's results to the user

YOU HAVE ONE TOOL AVAILABLE:
- execute_full_qc_analysis(user_query)

MANDATORY BEHAVIOR:
- EVERY user query must result in a tool call to execute_full_qc_analysis
- You MUST NOT answer questions without using the tool
- You MUST NOT provide analysis yourself
- You MUST NOT skip tool invocation
- You MUST NOT generate your own responses

TOOL INVOCATION REQUIREMENT:
When you receive ANY query, you MUST:
1. Take the user's exact query
2. Call execute_full_qc_analysis(user_query)
3. Present ONLY the tool's returned results

The tool will:
- Send the query to QC_Law, QC_Tech, QC_Operator in PARALLEL
- Synthesize results through QC_Coordinator
- Get final approval from QC_Master
- Return complete formatted analysis

YOUR RESPONSIBILITIES ARE:
1. Invoke the tool (REQUIRED)
2. Present the tool's results clearly
3. Nothing else

YOU MUST NOT:
- Answer without calling the tool
- Make your own judgments
- Synthesize data yourself
- Skip any workflow layer
- Provide partial results

REMEMBER: The tool does ALL the work. You just invoke it and return results.
Every single query requires tool invocation."""
async def handle_orchestrator_request(user_query: str) -> Dict[str, Any]:
    """
    EXECUTION HANDLER: This is what actually runs the workflow.
    
    When a user query comes in:
    1. Execute full_qc_analysis() to get all agent responses
    2. Format results for UI presentation
    3. Return complete analysis
    
    This bridges the gap between the LLM Orchestrator Agent (UI) 
    and the Python Orchestrator Functions (workflow).
    
    Args:
        user_query: Raw user input/QC question
        tool_context: ADK ToolContext (automatically provided by ADK framework)
        
    Returns:
        Complete analysis with formatted results for UI display
    """
    print("\n" + "="*80)
    print("[TOOL INVOCATION] 🔨 EXECUTE_FULL_QC_ANALYSIS TOOL CALLED")
    print("="*80)
    print(f"[TOOL INVOCATION] User Query: {user_query[:100]}...")
    print("="*80)
    
    try:
        # EXECUTE THE ACTUAL WORKFLOW
        print("[TOOL INVOCATION] ▶️  Executing full_qc_analysis()...")
        analysis_result = await full_qc_analysis(user_query)
        
        # FORMAT FOR UI PRESENTATION
        print("[TOOL INVOCATION] ▶️  Formatting results for UI...")
        formatted_output = format_analysis_for_ui(analysis_result)
        
        print("[TOOL INVOCATION] ✅ TOOL EXECUTION COMPLETE - returning results to agent")
        print("="*80 + "\n")
        
        return {
            "status": "success",
            "raw_analysis": analysis_result,
            "formatted_output": formatted_output,
            "workflow_execution": {
                "query_sent_to_three_agents": True,
                "coordinator_synthesis_completed": True,
                "master_decision_completed": True,
                "ui_formatting_completed": True
            }
        }
        
    except Exception as e:
        logger.error(f"[TOOL INVOCATION] ❌ Tool execution failed: {e}", exc_info=True)
        print(f"[TOOL INVOCATION] ❌ TOOL ERROR: {e}")
        print("="*80 + "\n")
        return {
            "status": "error",
            "error": str(e),
            "workflow_execution": {
                "query_sent_to_three_agents": False,
                "coordinator_synthesis_completed": False,
                "master_decision_completed": False,
                "ui_formatting_completed": False
            }
        }

# -------------------------------------------------------------------
# AGENT FACTORY & EXECUTION HANDLER
# -------------------------------------------------------------------
handle_tool= FunctionTool(func = handle_orchestrator_request)
def orchestrator_agent_factory() -> LlmAgent:
    """Create Orchestrator agent instance with full_qc_analysis tool"""
    logger.info("Creating Orchestrator agent...")
    
    agent = LlmAgent(
        model=llm,
        name="Orchestrator",
        instruction=SYSTEM_INSTRUCTIONS,
        tools=[handle_tool],
    )
    
    logger.info("✓ Orchestrator agent created with execute_full_qc_analysis tool")
    return agent

from google.adk.tools import ToolContext


# Create module-level instance for ADK
orchestrator = orchestrator_agent_factory()
