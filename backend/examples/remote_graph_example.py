import asyncio
from langgraph.pregel.remote import RemoteGraph

url = "http://127.0.0.1:2024"

# Using graph name (uses default assistant)
graph_name = "agent"
remote_graph = RemoteGraph(graph_name, url=url)

async def main():
    result = await remote_graph.ainvoke({
        "messages": [{"role": "user", "content": "帮我写一个北京旅游报告"}]
    })

    print(result)

if __name__ == "__main__":
    asyncio.run(main())