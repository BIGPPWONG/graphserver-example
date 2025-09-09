import requests
import json
import time
from typing import Dict, Any

class ResearchAgentClient:
    """Client for interacting with the Research Agent API"""
    
    def __init__(self, base_url: str = "http://localhost:2024"):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
    

    
    def research(
        self, 
        query: str, 
        max_research_loops: int = 3,
        initial_search_query_count: int = 3,
        reasoning_model: str = None
    ) -> Dict[str, Any]:
        """
        Send a research query to the API
        
        Args:
            query: The research question
            max_research_loops: Maximum number of research iterations
            initial_search_query_count: Number of initial search queries to generate
            reasoning_model: Optional model to use for reasoning
            
        Returns:
            API response dictionary
        """
        payload = {
            "query": query,
            "max_research_loops": max_research_loops,
            "initial_search_query_count": initial_search_query_count
        }
        
        if reasoning_model:
            payload["reasoning_model"] = reasoning_model
        
        try:
            print(f"🔍 Sending research query: {query}")
            print(f"⚙️ Config: {max_research_loops} loops, {initial_search_query_count} initial queries")
            
            start_time = time.time()
            response = self.session.post(
                f"{self.base_url}/research",
                json=payload,
                timeout=900  # 5 minute timeout
            )
            end_time = time.time()
            
            response.raise_for_status()
            result = response.json()
            
            print(f"⏱️ Research completed in {end_time - start_time:.2f} seconds")
            
            return result
            
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

def main():
    """Example usage of the Research Agent Client"""
    
    start_time = time.time()
    # Initialize client
    client = ResearchAgentClient()
    print("-------clinet-------")
    
    
    example_query = "写一份通用智能体Manus及其竞品的分析报告并生成html"

    result = client.research(
            query=example_query,
            # max_research_loops=max_loops,
            # initial_search_query_count=initial_queries
        )
    print(result)
    status = result.get('success')

    if status:
        save_paths = result.get("save_paths")
        print("save_paths:{}".format(save_paths))
        html = result.get("html")
        print("html:{}".format(html))
        
    else:
        print('-------------failure-------')
        print(result)
    print("time:{}".format(time.time()-start_time))


if __name__ == "__main__":
    main()


