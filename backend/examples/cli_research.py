import argparse
from langchain_core.messages import HumanMessage
from agent.graph import graph
import os
import re
from datetime import datetime
import time
import sys
from pathlib import Path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0].parent
# print("ROOT:{}".format(ROOT))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


def main() -> None:
    """Run the research agent from the command line."""
    parser = argparse.ArgumentParser(description="Run the LangGraph research agent")
    parser.add_argument("question", help="Research question")
    parser.add_argument(
        "--initial-queries",
        type=int,
        default=3,
        help="Number of initial search queries",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=2,
        help="Maximum number of research loops",
    )
    parser.add_argument(
        "--reasoning-model",
        default="gemini-2.5-pro-preview-05-06",
        help="Model for the final answer",
    )
    args = parser.parse_args()

    state = {
        "messages": [HumanMessage(content=args.question)],
        "initial_search_query_count": args.initial_queries,
        "max_research_loops": args.max_loops,
        "reasoning_model": args.reasoning_model,
    }
    start_time = time.time()

    result = graph.invoke(state)
    
    messages = result.get("messages", [])
    if messages:
        #print(messages[-1].content)

        
        os.makedirs("research_outputs_2", exist_ok=True)
        safe_name = re.sub(r'[^\w\s-]', '', args.question.lower())[:50]
        safe_name = re.sub(r'[-\s]+', '-', safe_name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"research_outputs_2/{safe_name}_{timestamp}.md"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"# {args.question}\n\n")
            f.write(f"*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n")
            f.write(messages[-1].content)
        
        print(f"\n📄 Saved to: {filename}")

        print("time:{}".format(time.time()-start_time))
    
        # add images to result
        # enhancer = MarkdownImageEnhancer("sk-141b2e10690d44f3a1e70565452f7302")
        # input_file = filename
        # output_file = f"{os.path.splitext(input_file)[0]}_enhanced.md"
        # enhancer.enhance_markdown(input_file, output_file)


if __name__ == "__main__":
    main()
