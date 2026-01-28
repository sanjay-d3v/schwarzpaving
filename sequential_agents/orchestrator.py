"""
Sequential Agent Orchestrator
Manages sequential execution of specialized agents:
1. QC_Tech (technical validation)
2. QC_Law (regulatory compliance)
3. QC_Operator (field operations)
4. QC_Coordinator (synthesis)
"""

import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


class SequentialOrchestrator:
    """
    Orchestrates sequential execution of QC agents.
    
    Execution flow:
    1. Input → QC_Tech (technical validation)
    2. Tech Results → QC_Law (regulatory check)
    3. Law Results → QC_Operator (field implications)
    4. All Results → QC_Coordinator (synthesis)
    """
    
    def __init__(self, 
                 tech_agent=None, 
                 law_agent=None, 
                 operator_agent=None, 
                 coordinator_agent=None):
        """
        Initialize orchestrator with agent instances.
        
        Args:
            tech_agent: QC_Tech agent instance
            law_agent: QC_Law agent instance
            operator_agent: QC_Operator agent instance
            coordinator_agent: QC_Coordinator agent instance
        """
        self.tech_agent = tech_agent
        self.law_agent = law_agent
        self.operator_agent = operator_agent
        self.coordinator_agent = coordinator_agent
        
        logger.info("SequentialOrchestrator initialized")
    
    async def execute_sequential_workflow(self, 
                                         input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute agents in sequence and synthesize results.
        
        Args:
            input_data: Initial QC data to process
            
        Returns:
            Synthesized results from all agents
        """
        logger.info("Starting sequential agent workflow...")
        
        results = {
            "input": input_data,
            "tech_analysis": None,
            "law_analysis": None,
            "operator_analysis": None,
            "coordinator_synthesis": None,
            "execution_order": []
        }
        
        try:
            # Step 1: Technical Analysis
            if self.tech_agent:
                logger.info("Step 1: Executing QC_Tech agent...")
                tech_input = self._format_tech_input(input_data)
                results["tech_analysis"] = await self._run_agent(
                    self.tech_agent, 
                    tech_input
                )
                results["execution_order"].append("QC_Tech")
            
            # Step 2: Regulatory Compliance Check
            if self.law_agent:
                logger.info("Step 2: Executing QC_Law agent...")
                law_input = self._format_law_input(
                    input_data, 
                    results.get("tech_analysis")
                )
                results["law_analysis"] = await self._run_agent(
                    self.law_agent, 
                    law_input
                )
                results["execution_order"].append("QC_Law")
            
            # Step 3: Field Operations Analysis
            if self.operator_agent:
                logger.info("Step 3: Executing QC_Operator agent...")
                operator_input = self._format_operator_input(
                    input_data,
                    results.get("tech_analysis"),
                    results.get("law_analysis")
                )
                results["operator_analysis"] = await self._run_agent(
                    self.operator_agent,
                    operator_input
                )
                results["execution_order"].append("QC_Operator")
            
            # Step 4: Synthesis
            if self.coordinator_agent:
                logger.info("Step 4: Executing QC_Coordinator agent...")
                coordinator_input = self._format_coordinator_input(results)
                results["coordinator_synthesis"] = await self._run_agent(
                    self.coordinator_agent,
                    coordinator_input
                )
                results["execution_order"].append("QC_Coordinator")
            
            logger.info(f"Sequential workflow completed. Order: {results['execution_order']}")
            return results
            
        except Exception as e:
            logger.error(f"Sequential workflow failed: {str(e)}", exc_info=True)
            results["error"] = str(e)
            return results
    
    async def _run_agent(self, agent, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run a single agent with input data."""
        try:
            # For ADK agents, use generate_content or similar method
            # This is a placeholder - adapt to actual ADK API
            response = await agent.generate_content(input_data)
            return {
                "status": "success",
                "response": response
            }
        except Exception as e:
            logger.error(f"Agent execution failed: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def _format_tech_input(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Format input for QC_Tech agent."""
        return {
            "task": "validate_test_results",
            "data": data,
            "context": "Technical validation phase - ASTM compliance check"
        }
    
    def _format_law_input(self, 
                          data: Dict[str, Any], 
                          tech_results: Optional[Dict] = None) -> Dict[str, Any]:
        """Format input for QC_Law agent."""
        return {
            "task": "validate_regulatory_compliance",
            "data": data,
            "tech_analysis": tech_results,
            "context": "Regulatory compliance phase - ODOT/OKC specifications check"
        }
    
    def _format_operator_input(self,
                               data: Dict[str, Any],
                               tech_results: Optional[Dict] = None,
                               law_results: Optional[Dict] = None) -> Dict[str, Any]:
        """Format input for QC_Operator agent."""
        return {
            "task": "diagnose_field_operations",
            "data": data,
            "tech_analysis": tech_results,
            "law_analysis": law_results,
            "context": "Field operations phase - root cause and corrective action"
        }
    
    def _format_coordinator_input(self, all_results: Dict[str, Any]) -> Dict[str, Any]:
        """Format input for QC_Coordinator agent (synthesis)."""
        return {
            "task": "synthesize_qc_analysis",
            "all_agent_results": {
                "tech": all_results.get("tech_analysis"),
                "law": all_results.get("law_analysis"),
                "operator": all_results.get("operator_analysis")
            },
            "original_input": all_results.get("input"),
            "context": "Synthesis phase - unified QC decision"
        }
