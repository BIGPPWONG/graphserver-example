import os
import asyncio
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import logging
import traceback

from pathlib import Path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0].parent
#print("ROOT:{}".format(ROOT))
import sys
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(ROOT.parent) not in sys.path:
    sys.path.append(str(ROOT.parent))
if str(ROOT.parent.parent) not in sys.path:
    sys.path.append(str(ROOT.parent.parent))
output_path = str(ROOT.parent.parent) + "/" + "outputs"
if output_path not in sys.path:
    sys.path.append(output_path)
# print(sys.path)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
# print(sys.path)
# exit(0)
# Import your graph module
from src.agent.graph import graph

from langchain_core.messages import HumanMessage
from agent.configuration import Configuration

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="DeepResearch Agent API",
    description="A research agent that can perform web searches and generate comprehensive reports",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class ResearchRequest(BaseModel):
    """Request model for research queries"""
    query: str
    max_research_loops: Optional[int] = 3
    initial_search_query_count: Optional[int] = 3
    reasoning_model: Optional[str] = None

class ResearchResponse(BaseModel):
    """Response model for research results"""
    success: bool
    save_paths: Optional[list] = None
    html:Optional[int] = 0
    error: Optional[str] = None

research_graph = None

@app.on_event("startup")
async def startup_event():
    """Initialize the research graph on startup"""
    global research_graph
    try:
        research_graph = graph
        logger.info("Research agent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize research agent: {e}")
        raise e


@app.post("/research", response_model=ResearchResponse)
async def research_query(request: ResearchRequest):
    """
    Main research endpoint that processes user queries
    
    Args:
        request: Research request containing the user query and optional parameters
        
    Returns:
        Research response with results, sources, and metadata
    """
    if not research_graph:
        raise HTTPException(
            status_code=500, 
            detail="Research agent not initialized"
        )
    
    try:
        logger.info(f"Processing research query: {request.query}")
        
        # Prepare the initial state
        initial_state = {
            "messages": [HumanMessage(content=request.query)],
            "max_research_loops": os.getenv("MAX_RESEARCH_LOOPS"),
            "initial_search_query_count": os.getenv("INITIAL_SEARCH_QUERY_COUNT"),
        }

        print("initial_state:{}".format(initial_state))
        
        
        # Run the research graph
        logger.info("Starting research process...")
        final_state = await asyncio.get_event_loop().run_in_executor(
            None, 
            lambda: research_graph.invoke(initial_state)
        )
        
        # Extract results
        
        if final_state.get("messages"):
            save_paths = final_state["messages"][-1].content
            html =  final_state.get("html",0)
    
        

        logger.info("Research completed successfully")
        
        return ResearchResponse(
            success=True,
            save_paths = save_paths,
            html=html
        )
        
    except Exception as e:
        logger.error(f"Error processing research query: {str(e)}")
        logger.error(traceback.format_exc())
        
        return ResearchResponse(
            success=False,
            error=f"Research failed: {str(e)}"
        )


if __name__ == "__main__":
    
    # Run the server
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info"
    )
