"""
PaveIQ Main Application
Paving Quality Control Agent with ADK Integration
"""

import os
import json
import logging
import warnings
from datetime import datetime
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load environment variables IMMEDIATELY before other imports
dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path=dotenv_path)

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from google.adk.cli.fast_api import get_fast_api_app

import vertexai

# Import routers
from endpoints.runner import router as adk_runner_router

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# SILENCE NOISY LOGS
logging.getLogger("google_genai.types").setLevel(logging.ERROR)
logging.getLogger("google_adk.google.adk.tools.base_authenticated_tool").setLevel(logging.ERROR)

# Environment config
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION")

if not PROJECT_ID or not LOCATION:
    missing = []
    if not PROJECT_ID:
        missing.append("GOOGLE_CLOUD_PROJECT")
    if not LOCATION:
        missing.append("GOOGLE_CLOUD_LOCATION")
    raise RuntimeError(f"Missing required configuration: {', '.join(missing)}")

# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location=LOCATION)
logger.info(f"✅ Vertex AI initialized: project={PROJECT_ID}, location={LOCATION}")

# Silence warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

AGENT_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------------------------------
# CORS Configuration
# -------------------------------------------------------

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:8000",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown"""
    logger.info("🚀 PaveIQ Agent starting up...")
    logger.info("📡 ADK endpoints initialized")
    logger.info("✓ Application ready to receive requests")
    try:
        yield
    except Exception as e:
        logger.error(f"Error during lifespan: {e}")
    finally:
        logger.info("🛑 PaveIQ Agent shutting down...")


# -------------------------------------------------------
# FastAPI Application (ADK-wrapped)
# -------------------------------------------------------

app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    lifespan=lifespan,
)

logger.info("✅ FastAPI app with ADK integration initialized")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,
)

# Add OPTIONS handler for CORS preflight
@app.options("/{full_path:path}")
async def options_handler(full_path: str):
    return {"method": "OPTIONS"}


# -------------------------------------------------------
# Health Check Endpoints
# -------------------------------------------------------

@app.get("/health")
@app.get("/_health")
async def health_check():
    """Health check endpoint for Cloud Run and monitoring"""
    return {
        "status": "healthy",
        "service": "PaveIQ Agent",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "PaveIQ - Paving Quality Control Agent",
        "version": "1.0.0",
        "description": "Specialized AI assistant for asphalt pavement QC management",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "api_v1": "/api/v1/adk",
            "pdf_analysis": "/api/v1/adk/run-with-pdf"
        }
    }


# -------------------------------------------------------
# Include Routers
# -------------------------------------------------------

app.include_router(adk_runner_router)


# -------------------------------------------------------
# Custom OpenAPI: exclude noisy ADK system routes
# -------------------------------------------------------

def custom_openapi():
    try:
        if app.openapi_schema:
            return app.openapi_schema

        # Exclude known-problematic system routes
        EXCLUDE_PATH_KEYWORDS = ["eval", "trace", "debug"]
        working_routes = []
        for route in app.routes:
            path = getattr(route, "path", "")
            if not any(k in path for k in EXCLUDE_PATH_KEYWORDS):
                working_routes.append(route)

        openapi_schema = get_openapi(
            title=app.title or "PaveIQ ADK API",
            version=app.version or "1.0.0",
            description=app.description or "PaveIQ - Asphalt Pavement QC Agent",
            routes=working_routes,
        )

        app.openapi_schema = openapi_schema
        return app.openapi_schema

    except Exception as e:
        logger.warning(f"⚠️ OpenAPI generation issue: {e}")
        return {
            "openapi": "3.0.0",
            "info": {"title": app.title, "version": app.version},
            "paths": {},
        }


app.openapi = custom_openapi


# -------------------------------------------------------
# Main
# -------------------------------------------------------

if __name__ == "__main__":
    print("Starting PaveIQ FastAPI server...")
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("API_HOST", "0.0.0.0")
    logger.info(json.dumps({"host": host, "port": port, "reload": False}))
    uvicorn.run(app, host=host, port=port, reload=False)
