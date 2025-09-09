"""
Parent graph router for intelligent query handling.

This module should be placed in the same folder as graph.py (the agent folder).
It acts as a router that determines whether queries need comprehensive web research
or can be answered directly without invoking the research pipeline.
"""
import os
import json
import re
from typing import Literal, List, Optional
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from pydantic import BaseModel, Field

# Import the research graph from graph.py (same folder)
from .graph import graph as research_subgraph

# Set environment variables if not already set
if not os.getenv('DEEPSEEK_API_KEY'):
    os.environ['DEEPSEEK_API_KEY'] = 'sk-f3a5a365df9946b0824cf1544009e2aa'


# Define the parent graph state
class ParentState(TypedDict, total=False):
    """State for the parent graph router."""
    messages: List[BaseMessage]  # Required
    should_research: bool  # Required  
    routing_reasoning: str  # Required
    # Optional configuration parameters to pass through
    initial_search_query_count: Optional[int]
    max_research_loops: Optional[int]
    reasoning_model: Optional[str]
    # Optional sources from research
    sources_gathered: Optional[List[dict]]


# Define a structured output for routing decision
class RoutingDecision(BaseModel):
    """Structured output for routing decision."""
    should_research: bool = Field(
        description="Whether the query requires web research and comprehensive analysis"
    )
    reasoning: str = Field(
        description="Explanation of why the query does or doesn't require research"
    )


def get_deepseek_model(model_name="deepseek-chat", temperature=0):
    """Initialize DeepSeek model using OpenAI-compatible API."""
    return ChatOpenAI(
        model=os.getenv("MODEL_NAME"),
        api_key=os.getenv("MODEL_API_KEY"),
        base_url=os.getenv("MODEL_BASE_URL"),
        temperature=os.getenv("MODEL_TEMPERATURE"),
        max_retries = 2
    )


def route_query(state: ParentState) -> ParentState:
    """Determine whether the query should be sent to the research subgraph.
    
    This node analyzes the user's query and decides if it requires comprehensive
    web research or can be answered directly.
    
    Args:
        state: Current state containing the user's messages
        
    Returns:
        Updated state with routing decision
    """
    # Check if force research mode is enabled
    if state.get("should_research") and state.get("routing_reasoning") == "Forced research mode":
        # Skip analysis, keep the force research setting
        return state
    
    # Get the user's query
    user_query = state["messages"][-1].content if state["messages"] else ""
    
    # Create routing prompt
    routing_prompt = f"""You are a routing assistant that determines whether a query requires comprehensive web research.

Analyze the following query and determine if it should be sent to a research agent that:
- Performs web searches using Bocha AI
- Gathers information from multiple sources
- Creates comprehensive reports with citations
- Enhances content with relevant images

Query types that SHOULD use research (return should_research=true):
- Requests for reports, surveys, or comprehensive analysis
- Questions about current events, recent developments, or trending topics
- Queries requiring data from multiple sources
- Requests for market analysis, competitive analysis, or industry overviews
- Questions about specific products, companies, or technologies that need up-to-date information
- Any query explicitly asking for research, investigation, or detailed information

Query types that DON'T need research (return should_research=false):
- Simple factual questions that can be answered from general knowledge
- Mathematical calculations or logical problems
- Code generation or programming questions
- Personal advice or opinions
- Creative writing tasks
- Questions about well-established facts or concepts

User Query: "{user_query}"

Analyze this query and provide your decision."""

    # Initialize DeepSeek
    llm = get_deepseek_model()
    
    try:
        # Try structured output first
        structured_llm = llm.with_structured_output(RoutingDecision)

        #####no stream
        #decision = structured_llm.invoke(routing_prompt)

        ####liushi
        stream = structured_llm.stream(routing_prompt)
        decision = next(stream)
        for chunk in stream:
            decision += chunk

        return {
            "messages": state["messages"],
            "should_research": decision.should_research,
            "routing_reasoning": decision.reasoning,
            "sources_gathered": state.get("sources_gathered", []),
            # Preserve configuration parameters
            **{k: v for k, v in state.items() if k in ["initial_search_query_count", "max_research_loops", "reasoning_model"]}
        }
    except Exception as e:
        print(f"Structured output failed: {e}. Using fallback.")

        formatted_prompt = f"""{routing_prompt}

            Respond with a JSON object containing 'should_research' (boolean) and 'reasoning' (string)."""

        # formatted_prompt = routing_prompt + "\n\nRespond with a JSON object containing 'should_research' (boolean) and 'reasoning' (string)."
        
        #####no stream
        #response = llm.invoke(routing_prompt + "\n\nRespond with a JSON object containing 'should_research' (boolean) and 'reasoning' (string).")

        ####liushi
        stream = llm.stream(formatted_prompt)
        response = next(stream)
        for chunk in stream:
            #print(chunk)
            response += chunk
             
        try:
            # Extract JSON from response
            json_match = re.search(r'\{[^{}]+\}', response.content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                should_research = result.get("should_research", False)
                reasoning = result.get("reasoning", "Unable to determine routing reason")
            else:
                # Ultra fallback - look for keywords
                content_lower = response.content.lower()
                should_research = any(word in content_lower for word in ["should research", "requires research", "yes", "true"])
                reasoning = "Determined by keyword matching"
                
        except Exception as parse_error:
            print(f"JSON parsing failed: {parse_error}. Defaulting to research.")
            should_research = True  # Default to research for safety
            reasoning = "Failed to parse routing decision, defaulting to research"
            
        return {
            "messages": state["messages"],
            "should_research": should_research,
            "routing_reasoning": reasoning,
            "sources_gathered": state.get("sources_gathered", []),
            # Preserve configuration parameters
            **{k: v for k, v in state.items() if k in ["initial_search_query_count", "max_research_loops", "reasoning_model"]}
        }


def handle_direct_response(state: ParentState) -> ParentState:
    """Handle queries that don't require research.
    
    This node generates a direct response using DeepSeek without web research.
    
    Args:
        state: Current state containing the messages and routing decision
        
    Returns:
        Updated state with the direct response
    """
    # Get the user's query
    user_query = state["messages"][-1].content if state["messages"] else ""
    
    # Create a response prompt
    response_prompt = f"""You are a helpful AI assistant. The user's query has been analyzed and determined not to require web research.

Routing reasoning: {state.get('routing_reasoning', 'No research needed')}

Please provide a direct, helpful response to the following query:

User Query: "{user_query}"

Provide a clear, concise, and informative response based on your knowledge."""

    # Initialize DeepSeek
    llm = get_deepseek_model()
    
    # no stream
    #response = llm.invoke(response_prompt)

    ###liushi
    stream = llm.stream(response_prompt)
    response = next(stream)
    for chunk in stream:
        response += chunk
    # Add the response to messages
    return {
        "messages": state["messages"] + [AIMessage(content=response.content)],
        "should_research": state["should_research"],
        "routing_reasoning": state["routing_reasoning"],
        "sources_gathered": [],  # No sources for direct responses
        # Preserve configuration parameters
        **{k: v for k, v in state.items() if k in ["initial_search_query_count", "max_research_loops", "reasoning_model"]}
    }


def prepare_for_subgraph(state: ParentState) -> dict:
    """Prepare the state for the research subgraph.
    
    This function transforms the parent state into the format expected by
    the research subgraph.
    
    Args:
        state: Current parent state
        
    Returns:
        Dictionary with the state format expected by the research subgraph
    """
    # The research subgraph expects messages in its state
    # Pass through messages and any configuration parameters
    subgraph_state = {
        "messages": state["messages"]
    }
    
    # Pass through any additional configuration if present
    for key in ["initial_search_query_count", "max_research_loops", "reasoning_model"]:
        if key in state:
            subgraph_state[key] = state[key]
    
    return subgraph_state


def extract_subgraph_result(subgraph_state: dict) -> ParentState:
    """Extract results from the research subgraph.
    
    This function transforms the subgraph output back into the parent state format.
    
    Args:
        subgraph_state: The state returned by the research subgraph
        
    Returns:
        Parent state with the research results
    """
    # Extract the final messages from the subgraph
    # The subgraph should have added an AIMessage with the research results
    return {
        "messages": subgraph_state.get("messages", []),
        "should_research": True,  # We did research
        "routing_reasoning": "Research completed successfully",
        # Include any sources gathered for downstream processing
        "sources_gathered": subgraph_state.get("sources_gathered", [])
    }


def research_subgraph_wrapper(state: ParentState) -> ParentState:
    """Wrapper to handle state transformation for the research subgraph.
    
    This function prepares the state, calls the subgraph, and extracts results.
    
    Args:
        state: Parent graph state
        
    Returns:
        Updated parent state with research results
    """
    # Prepare state for subgraph
    subgraph_state = prepare_for_subgraph(state)
    
    # Invoke the research subgraph
    result = research_subgraph.invoke(subgraph_state)
    
    # Extract and transform results back to parent state
    return extract_subgraph_result(result)


# Add conditional routing based on should_research
def routing_logic(state: ParentState) -> Literal["research_subgraph", "handle_direct"]:
    """Determine which path to take based on routing decision."""
    # If already pre-determined (e.g., force-research flag), skip the message
    if state.get("routing_reasoning") == "Forced research mode":
        print(f"🔍 Force-research mode: routing to research subgraph")
        return "research_subgraph"
    
    if state["should_research"]:
        print(f"🔍 Routing to research subgraph. Reason: {state['routing_reasoning']}")
        return "research_subgraph"
    else:
        print(f"💬 Handling directly. Reason: {state['routing_reasoning']}")
        return "handle_direct"


# Create the parent graph
parent_builder = StateGraph(ParentState)
# Add nodes
parent_builder.add_node("route_query", route_query)
parent_builder.add_node("handle_direct", handle_direct_response)
# Add the research subgraph wrapper as a node
parent_builder.add_node("research_subgraph", research_subgraph_wrapper)

# Set the entry point
parent_builder.add_edge(START, "route_query")

parent_builder.add_conditional_edges(
    "route_query",
    routing_logic,
    {
        "research_subgraph": "research_subgraph",
        "handle_direct": "handle_direct"
    }
)

# Both paths lead to END
parent_builder.add_edge("research_subgraph", END)
parent_builder.add_edge("handle_direct", END)

# Compile the parent graph
parent_graph = parent_builder.compile(name="parent-router-graph")

# Export the parent graph and run function
__all__ = ["parent_graph", "run_parent_graph"]


# Example usage function
def run_parent_graph(query: str, **kwargs):
    """Run the parent graph with a given query.
    
    Args:
        query: The user's query string
        **kwargs: Additional configuration parameters (initial_search_query_count, max_research_loops, reasoning_model)
        
    Returns:
        The final state with the response
    """
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "should_research": False,
        "routing_reasoning": "",
        "sources_gathered": []
    }
    
    # Add any additional configuration parameters
    initial_state.update(kwargs)
    
    result = parent_graph.invoke(initial_state)
    return result


# If running as main script
if __name__ == "__main__":
    # Example queries to test
    test_queries = [
        "生成一份大语言模型调研报告",  # Should route to research
        "What is 2 + 2?",  # Should handle directly
        "Write a Python function to sort a list",  # Should handle directly
        "What are the latest developments in AI in 2024?",  # Should route to research
        "Analyze the competitive landscape of cloud computing providers"  # Should route to research
    ]
    
    print("🚀 Testing Parent Graph Router\n")
    
    # Test with the first query
    query = test_queries[0]
    print(f"📝 Testing with query: '{query}'\n")
    
    result = run_parent_graph(query)
    
    print("\n📊 Final Result:")
    print("-" * 50)
    if result["messages"]:
        final_message = result["messages"][-1]
        print(final_message.content[:500] + "..." if len(final_message.content) > 500 else final_message.content)
    print("-" * 50)