from dotenv import load_dotenv
import os
import vertexai
import logging
from typing import Optional
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini, GoogleLLMVariant
from agents import qc_cordinator as qc_coordinator
from google.adk.tools.mcp_tool import StreamableHTTPConnectionParams, MCPToolset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION")

print(f"📡 Initializing QC Root Agent with project: {PROJECT_ID}, location: {LOCATION}")

# Initialize Vertex AI first
vertexai.init(project=PROJECT_ID, location=LOCATION)

# Create LLM
llm = Gemini(
    model="gemini-2.5-flash",
    variant=GoogleLLMVariant.VERTEX_AI,
    project=PROJECT_ID,
    location=LOCATION
)

WORKSPACE_MCP_URL = (
    "https://google-workspace-mcp-1001673151400.us-east4.run.app:443/mcp"
)

mcp_toolset = MCPToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=WORKSPACE_MCP_URL, 
            timeout=50,  # Pass authentication headers
        )
    )


def root_agent_factory() -> LlmAgent:
    """
    Create root agent for QC coordination and analysis.
    """
    logger.info("🔧 Initializing root_agent factory...")
    
    logger.info("🔧 Initializing root_agent with LlmAgent...")
    
    root_agent = LlmAgent(
        model=llm,
        name="qc_root_agent",
        instruction="""You are the QC Root Agent coordinating asphalt paving quality control.

### INTEGRATED QC SYSTEM (PaveIQ):
This agent coordinates with specialized QC experts:
- **QC_Law**: Regulatory compliance expert (PASS/FAIL/BORDERLINE determinations)
- **QC_Tech**: Laboratory testing expert (test validity & ASTM compliance)  
- **QC_Coordinator**: Field operations expert (root cause analysis & fixes)
- **QC_Master**: Approval authority (parallel consensus decisions)

### QC WORKFLOW:
For QC requests:
1. **Regulatory question**: Ask QC_Law about compliance
2. **Lab/test question**: Ask QC_Tech about test validity
3. **Field issue**: Ask QC_Coordinator for root cause analysis
4. **Full approval**: Use QC_Master for parallel consensus

### EXAMPLES:
User: "Check if AC content of 5.8% passes for S3 mix"
→ Consult QC_Law with this data

User: "Validate test result from lab"
→ Consult QC_Tech for test validity

User: "Low AC content, what's wrong?"
→ Consult QC_Coordinator for root cause analysis

User: "Run full QC approval for batch XYZ"
→ Use QC_Master for parallel approval from all agents

Be concise, direct, and route questions to the appropriate QC expert.
""",
tools=[mcp_toolset],
sub_agents=[qc_coordinator]
    )

    logger.info(f"✓ root_agent created successfully")
    logger.info(f"  Agent name: {root_agent.name}")
    logger.info(f"  Model: {llm}")
    
    return root_agent


# ============================================================================
# INSTANTIATE ROOT_AGENT AT MODULE LEVEL FOR ADK CLI
# ============================================================================

try:
    logger.info("🚀 Creating root_agent instance for ADK framework...")
    root_agent = root_agent_factory()
    logger.info("✓ root_agent instance created and exposed to ADK framework")
except Exception as e:
    logger.error(f"✗ Failed to create root_agent: {e}", exc_info=True)
    raise