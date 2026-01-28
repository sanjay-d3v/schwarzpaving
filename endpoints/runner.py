import json
from multiprocessing import context
import os
import uuid
import logging
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Request, File, UploadFile

# Suppress OpenTelemetry context detach errors (harmless, known issue)
logging.getLogger("opentelemetry.context").setLevel(logging.WARNING)
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session
from google.cloud import storage
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google.oauth2.service_account import Credentials
from google.adk.sessions import DatabaseSessionService
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.genai import types
from google.adk.runners import Runner as runner
from datetime import datetime, timedelta
from fastapi.concurrency import run_in_threadpool

router = APIRouter(prefix="/api/v1/adk", tags=["ADK Runner"])



# -------------------------------------------------------
# Global executor instance (lazy loaded)
# -------------------------------------------------------
_executor_instance = None

# async def get_executor_async():
#     """Get or create executor instance (async-safe)"""
#     global _executor_instance
#     if _executor_instance is None:
#         # Initialize in async context to handle greenlet properly
#         import anyio
#         _executor_instance = await anyio.to_thread.run_sync(
#             ADKExecutor,
#             dbot_agent,
#             ADK_DATABASE_URL,
#             "agents",
#         )
#     return _executor_instance

# async def get_workflow_executor_async():
#     """Get or create executor instance (async-safe)"""
#     global _executor_instance
#     if _executor_instance is None:
#         # Initialize in async context to handle greenlet properly
#         import anyio
#         _executor_instance = await anyio.to_thread.run_sync(
#             ADKExecutor,
#             workflow_agent_root,
#             ADK_DATABASE_URL,
#             "agents",
#         )
#     return _executor_instance
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION")
GOOGLE_APPLICATION_CREDENTIALS = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")

logger.info(
    f"📡 Initializing Pave IQ Agent with project: {PROJECT_ID}, location: {LOCATION}"
)
import vertexai
from google.genai import types
from google.adk.models.google_llm import Gemini, GoogleLLMVariant
vertexai.init(project=PROJECT_ID, location=LOCATION)

model = Gemini(model="gemini-2.5-flash", variant=GoogleLLMVariant.VERTEX_AI)

from google.adk.agents.sequential_agent import SequentialAgent
from agents.qc_law_agent import qc_law_agent_factory
from agents.qc_tech_agent import qc_tech_agent_factory
from agents.qc_cordinator import unified_qc_analyzer_factory
from agents.qc_operator import qc_operator_agent_factory
from sequential_agents import root_agent

def initial_adk_state(user_id: str, org_id: str, tenant_ids: list[str], role: str):
    return {
        "identity": {
            "user_id": user_id,
            "org_id": org_id,
            "tenant_ids": tenant_ids,
            "role": role,
        },
        "preferences": {},
        "context": {}
    }

from google.adk.sessions import InMemorySessionService
session_service = InMemorySessionService()

# -------------------------------------------------------------------
# ARTIFACT SERVICE CONFIGURATION
# -------------------------------------------------------------------
# Three options:
# 1. InMemoryArtifactService - Development/testing (no persistence)
# 2. Google Cloud Storage - Production (recommended for PDFs)
# 3. Local file storage - Alternative

# Option 1: In-Memory (Current - good for dev, loses data on restart)
artifact_service = InMemoryArtifactService()
logger.info("✓ Using InMemoryArtifactService (development mode)")

# Option 2: Uncomment to use Google Cloud Storage (production)
# from google.adk.artifacts.gcs_artifact_service import GcsArtifactService
# artifact_service = GcsArtifactService(
#     project_id=PROJECT_ID,
#     bucket_name="your-pave-iq-artifacts-bucket"
# )
# logger.info(f"✓ Using GcsArtifactService: gs://your-pave-iq-artifacts-bucket")

# Option 3: Uncomment to use local file storage
# from google.adk.artifacts.file_system_artifact_service import FileSystemArtifactService
# artifact_dir = os.path.join(os.path.dirname(__file__), "..", "artifacts")
# os.makedirs(artifact_dir, exist_ok=True)
# artifact_service = FileSystemArtifactService(artifact_dir)
# logger.info(f"✓ Using FileSystemArtifactService: {artifact_dir}")

# -------------------------------------------------------------------
# PDF Upload Endpoint
# -------------------------------------------------------------------

@router.post("/run-with-pdf")
async def run_with_pdf(
    query: str,
    pdf_file: UploadFile = File(...),
):
    """
    Run a query against the Pave IQ agent with an attached document.
    Supports: PDF, DOCX, TXT, DOC
    
    Args:
        query: The user's input query
        pdf_file: Document file to analyze
        
    Returns:
        Dictionary with session info and agent response
    """
    try:
        # Read file content
        file_content = await pdf_file.read()
        file_name = pdf_file.filename
        
        logger.info(f"📄 Processing file: {file_name} ({len(file_content)} bytes)")
        
        # Detect MIME type from filename
        file_ext = file_name.lower().split('.')[-1] if '.' in file_name else ''
        
        # Only MIME types supported by Gemini API
        mime_type_map = {
            'pdf': 'application/pdf',
            'txt': 'text/plain',
            'html': 'text/html',
            'htm': 'text/html',
            'md': 'text/markdown',
            'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'doc': 'application/msword',
            'json': 'application/json',
            'xml': 'application/xml',
            # Image formats
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'png': 'image/png',
            'gif': 'image/gif',
            'webp': 'image/webp',
        }
        
        if file_ext not in mime_type_map:
            unsupported_types = ['.xls', '.xlsx', '.csv', '.ppt', '.pptx']
            is_unsupported = any(file_name.lower().endswith(t) for t in unsupported_types)
            
            error_msg = f"Unsupported file type: {file_ext}"
            if is_unsupported:
                error_msg += f". Gemini does not support Excel/CSV/PowerPoint files. Supported: PDF, DOCX, DOC, TXT, HTML, Markdown, JSON, XML, Images"
            
            logger.error(error_msg)
            return {
                "status": "error",
                "error": error_msg,
                "supported_types": list(mime_type_map.keys()),
            }
        
        mime_type = mime_type_map[file_ext]
        
        # Create a new session for this request
        session = await session_service.create_session(
            state={
                "file_name": file_name,
                "file_size_bytes": len(file_content),
                "file_type": file_ext,
            },
            app_name='pave_iq',
            user_id='user'
        )
        
        # Prepare user content with file passed directly to model
        file_part = types.Part.from_bytes(
            data=file_content,
            mime_type=mime_type
        )
        
        user_content = types.Content(
            role="user",
            parts=[
                types.Part(text=f"Analyze this document:\n\n{query}"),
                file_part,
            ],
        )
        
        # Initialize the runner with the agent and services
        runner_instance = runner(
            agent=root_agent,
            session_service=session_service,
            artifact_service=artifact_service,
            app_name="pave_iq",
        )
        
        # Execute the agent with the query and file
        events = runner_instance.run_async(
            user_id='user',
            session_id=session.id,
            new_message=user_content,
        )
        
        # Collect response from events
        final_response_text = ""
        response_parts = []
        
        # Process events to extract response
        async for event in events:
            if hasattr(event, 'content') and event.content:
                for part in event.content.parts:
                    if hasattr(part, 'text') and part.text:
                        response_parts.append(part.text)
                        
        final_response_text = "\n".join(response_parts)
        
        return {
            "status": "completed",
            "session_id": session.id,
            "file_name": file_name,
            "file_type": file_ext,
            "mime_type": mime_type,
            "query": query,
            "response": final_response_text,
            "timestamp": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"❌ Error processing file query: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "error": str(e),
        }

# -------------------------------------------------------------------
# Text Query Endpoint (Original)
# -------------------------------------------------------------------

@router.post("/run")
async def run_chat(
    query: str,
):
    """
    Run a query against the Pave IQ agent using ADK runner.
    
    Args:
        query: The user's input query
        
    Returns:
        Dictionary with session info and agent response
    """
    try:
        # Create a new session for this request
        session = await session_service.create_session(
            state={},  # Optional state dictionary for session-specific data
            app_name='pave_iq',  # Application identifier
            user_id='user'  # User identifier
        )

        # Prepare the user content
        content = types.Content(
            role="user",
            parts=[types.Part(text=query)],
        )

        # Initialize the runner with the agent and services
        runner_instance = runner(
            agent=root_agent,
            session_service=session_service,
            artifact_service=artifact_service,
            app_name="pave_iq",
        )

        # Execute the agent with the query
        events = runner_instance.run_async(
            user_id='user',
            session_id=session.id,
            new_message=content,
        )
        
        # Collect response from events
        final_response_text = ""
        response_parts = []
        
        # Process events to extract response
        async for event in events:
            if hasattr(event, 'content') and event.content:
                for part in event.content.parts:
                    if hasattr(part, 'text') and part.text:
                        response_parts.append(part.text)
                        
        final_response_text = "\n".join(response_parts)
        
        return {
            "status": "completed",
            "session_id": str(session.id),
            "user_id": "user",
            "query": query,
            "response": final_response_text,
            "timestamp": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logging.error(f"Agent execution failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Agent execution failed: {str(e)}"
        )


@router.post("/run_stream")
async def run_chat_stream(
    query: str,
):
    """
    Run a query against the Pave IQ agent using ADK runner with streaming response.
    
    Args:
        query: The user's input query
        
    Returns:
        Streaming response from the agent
    """
    from fastapi.responses import StreamingResponse
    
    async def event_generator():
        """Generate events from the agent execution."""
        try:
            # Create a new session for this request
            session = session_service.create_session(
                state={},
                app_name='pave_iq',
                user_id='user'
            )

            # Prepare the user content
            content = types.Content(
                role="user",
                parts=[types.Part(text=query)],
            )

            # Initialize the runner
            runner_instance = runner(
                agent="pave_iq_agent",
                session_service=session_service,
                artifact_service=artifact_service,
                app_name="pave_iq",
            )

            # Execute the agent
            events = runner_instance.run_async(
                user_id='user',
                session_id=session.id,
                new_message=content,
            )
            
            # Stream events as they come
            async for event in events:
                if hasattr(event, 'content') and event.content:
                    for part in event.content.parts:
                        if hasattr(part, 'text') and part.text:
                            yield json.dumps({
                                "type": "content",
                                "data": part.text,
                                "timestamp": datetime.now().isoformat()
                            }) + "\n"
                            
            # Signal completion
            yield json.dumps({
                "type": "complete",
                "status": "success",
                "session_id": str(session.id),
                "timestamp": datetime.now().isoformat()
            }) + "\n"
            
        except Exception as e:
            logging.error(f"Stream execution failed: {str(e)}", exc_info=True)
            yield json.dumps({
                "type": "error",
                "status": "failed",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }) + "\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson"
    )
