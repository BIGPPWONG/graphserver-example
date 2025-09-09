import os
print(os.path.exists(".env"))
from tkinter import NO
from tkinter.constants import NONE
from unittest import result
# os.environ['DEEPSEEK_API_KEY'] = 'sk-f3a5a365df9946b0824cf1544009e2aa'
# os.environ['BOCHA_API_KEY'] = 'sk-141b2e10690d44f3a1e70565452f7302'
import json
import requests
import re
from typing import List, Dict, Optional, Tuple
from openai import OpenAI

from agent.tools_and_schemas import SearchQueryList, Reflection
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.types import Send
from langgraph.graph import StateGraph
from langgraph.graph import START, END
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
# from bs4 import BeautifulSoup
from urllib.parse import urljoin

from agent.state import (
    OverallState,
    QueryGenerationState,
    ReflectionState,
    WebSearchState,
)
from agent.configuration import Configuration
from agent.prompts import (
    get_current_date,
    query_writer_instructions,
    web_searcher_instructions,
    reflection_instructions,
    answer_instructions,
    image_insert_prompt,
    search_summary_instructions,
    image_match_prompt,
)
from agent.utils import (
    get_citations,
    get_research_topic,
    insert_citation_markers,
    resolve_urls,
)

load_dotenv(".env")

# if os.getenv("DEEPSEEK_API_KEY") is None:
#     raise ValueError("DEEPSEEK_API_KEY is not set")

# Bocha AI Search Tool for DeepSeek
def bocha_search(query,freshness="noLimit",count=15,summary=True,image=False):
    """Search using Bocha AI (博查AI) and return results."""
    
    # Check if Bocha AI API key is set
    if not os.getenv("BOCHA_API_KEY"):
        return f"Bocha AI API key not found. Please set BOCHA_API_KEY in your .env file"
    
    try:
        # Bocha AI API endpoint
        url = os.getenv("BOCHA_URL")
        headers = {
            "Authorization": f"Bearer {os.getenv('BOCHA_API_KEY')}",
            "Content-Type": "application/json",
            #"Host":"api.bochaai.com"
        }
        
        # Bocha AI search parameters
        payload = {
            "query": query,
            "freshness": freshness,  # Options: oneDay, oneWeek, oneMonth, oneYear, noLimit
            "summary": summary,  # Whether to return summaries
            "count": count  # Number of results to return
        }
        
        response = requests.request("POST",url, headers=headers, json=payload)
        
        results = []
        if response.status_code == 200:
            #print("-----------------")
            response = response.json()
            #print(response)
            if not response['data']:
                return results
            if not image:
                if not response['data']['webPages'] or not response['data']['webPages']['value']:
                    return results
                webpages = response['data']['webPages']['value']
                #print(webpages)
                for item in webpages:
                    results.append(item['summary'])
            else:
                if not response['data']['images'] or not response['data']['images']['value']:
                    return results
                images = response['data']['images']['value']
                if not len(images):
                    return results
                else:
                    for image in images:
                        image_url = image["thumbnailUrl"]
                        if image_url.split(".")[-1].strip().lower() not in ["jpg","jpeg","png"]:
                            continue
                        else:
                            results.append(image_url)
                            break

            return results

        else:
            return f"bocha Search failed with status code: {response.status_code}. Error: {response.text}"
            
    except Exception as e:
        return f"Error performing search: {str(e)}"

def get_deepseek_model(model_name="deepseek-chat", temperature=0.7):
    """Initialize DeepSeek model using OpenAI-compatible API."""
    return ChatOpenAI(
        model=os.getenv("MODEL_NAME"),
        api_key=os.getenv("MODEL_API_KEY"),
        base_url=os.getenv("MODEL_BASE_URL"),
        temperature=os.getenv("MODEL_TEMPERATURE"),
        max_retries = 2,
        timeout=None,
    )


def image_check(state: OverallState):
    client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
    api_key="sk-4a0920cb45ae4495a9f099ac72a3cb84",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
    content = state["messages"][-1].content
    #print("content:{}".format(content))
    
    # 按段落分割（以两个及以上换行分割）
    paragraphs = re.split(r'\n\s*\n', content)
    #print("paragraphs:{}".format(paragraphs))
    results = []

    # 记录每一行属于哪个段落
    line_to_paragraph = []
    para_idx = 0
    lines = []
    for para in paragraphs:
        para_lines = para.splitlines()
        for line in para_lines:
            lines.append(line)
            line_to_paragraph.append(para_idx)
        para_idx += 1

    for idx, line in enumerate(lines):
        images = re.findall(r'!\[.*?\]\((.*?)\)', line)
        if images:
            # 获取上一段内容
            current_para_idx = line_to_paragraph[idx]
            prev_para = paragraphs[current_para_idx - 1].strip() if current_para_idx > 0 else ""
            for img_url in images:
                results.append({
                    "image_url": img_url,
                    "line_content": line.strip(),
                    "previous_paragraph": prev_para
                })
    #print("results:{}".format(results))

    ####puanduan image 
    remove_lines = []
    for item in results:
        # print("图片链接:", item["line_content"])
        # print("上一段内容:", item["previous_paragraph"])

        formatted_prompt = image_match_prompt.format(
            content = item["previous_paragraph"]
        )
        messages=[{"role": "user","content": [
                {"type": "image_url",
                "image_url":  {"url": item['image_url']}},
                {"type": "text", "text": formatted_prompt},
                ]}]

        try:
            #print(messages)
            completion = client.chat.completions.create(
            model="qwen-vl-plus",  # 此处以qwen-vl-plus为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
            messages=messages
            )
            #print(completion)

            data = json.loads(completion.model_dump_json())
            result = data['choices'][0]['message']['content']
            if  "不适合" in result:
                #print(item["previous_paragraph"])
                remove_lines.append(item["line_content"].strip())
        except Exception as e:
            print(f"❌ Error vl model match: {e}")
            remove_lines.append(item["line_content"].strip())
    
    print("remove_lines:{}".format(remove_lines))
    ####remove unsuitable images
    lines = content.splitlines()
    for line in lines:
        # print(line)
        # print("---------")
        if line.strip() in remove_lines:
            print(line)
            lines.remove(line)
        
    final_content = "\n".join(lines)


    # with open("result_tmp.md",'w', encoding='utf-8') as f:
    #     f.write(final_content)

    return {
            "messages": [AIMessage(content=final_content)],
            "sources_gathered": state.get("sources_gathered", [])
    }

    

# Markdown Image Enhancer functionality
class MarkdownImageEnhancer:
    """Enhances markdown content with images for each numbered subsection from Bocha AI."""

    def __init__(self):

        self.llm = get_deepseek_model()
        self.image_lines = []

    def extract_lowest_level_headings_content(self,lines):

        ####匹配所有标题
        heading_pattern = re.compile(r'^(#+)\s+(.*)')
        headings = []
        for idx, line in enumerate(lines):
            match = heading_pattern.match(line)
            if match:
                level = len(match.group(1))
                text = match.group(2).strip()
                headings.append((idx, level, text))
        #print("headings:{}".format(headings))
        if not headings:
            return {}
        
        # 找到最低级别
        min_level = max(level for _, level, _ in headings)


        # 提取最低级别标题及其内容
        result = {}
        for i, (idx, level, text) in enumerate(headings):
            if level == min_level:
                start = idx + 1
                # 查找下一个标题的行号
                if i + 1 < len(headings):
                    end = headings[i + 1][0]
                else:
                    end = len(lines)
                content = ''.join(lines[start:end]).strip()
                result[text] = content

        return result

    def insert_image_after_keyword(self,lines,keyword, image_url, alt_text="图片描述"):
        
        for idx, line in enumerate(lines):
            if keyword in line:
                #print("line:{}".format(line))
                if line in self.image_lines:
                    break
                print("insert :{},image:{}".format(keyword,image_url))
                lines.insert(idx + 1, f"\n![{alt_text}]({image_url})\n\n")
                #print("line:{}".format(line))
                self.image_lines.append(line)
                break
        return lines

    def enhance_markdown_content(self, content: str, min_heading_level: int = 2) -> str:
        """Enhance markdown content with images for numbered subsections."""
        lines = content.splitlines()
        lowest_heading_content = self.extract_lowest_level_headings_content(lines)
        #print(lowest_heading_content)
        
        for heading, content in lowest_heading_content.items():
            formatted_prompt = image_insert_prompt.format(
                heading = heading,
                content = content,
            )
            print("formatted_prompt:{}".format(formatted_prompt))

            ##no stream
            #response = self.llm.invoke(formatted_prompt)
            #####liushi
            stream = self.llm.stream(formatted_prompt)
            response = next(stream)
            for chunk in stream:
            #print(chunk)
                response += chunk
            try:
                content= response.content
                json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
                #print("json_match:{}".format(json_match))
                if json_match:
                    json_str = json_match.group()
                    result_dict = json.loads(json_str)
                else:
                    result_dict = json.loads(content)
                
                #print("result_dict:{}".format(result_dict))
                image_querys = result_dict['query']
                image_loc = result_dict['loc']
                print("image_querys:{}".format(image_querys))
                # print("image_loc:{}".format(image_loc))

                for i ,query in enumerate(image_querys):
                    # print("query:{}".format(query))
                    image_results = bocha_search(query=query,image=True)
                    # print("image_results:{}".format(image_results))
                    if image_results:
                        loc = image_loc[i]
                        #print("loc:{}".format(loc))
                        match = re.search(r'在(.*?)下方插入', loc)
                        if match:
                            keyword = match.group(1)
                        else:
                            #print("{} not match".format(loc))
                            #continue
                            keyword = loc
                        print("keyword:{}".format(keyword))
                        lines = self.insert_image_after_keyword(lines,keyword,image_results[0],alt_text=query)
                    else:
                        print("no images:{}".format(query))
                        


            except (json.JSONDecodeError, Exception) as parse_error:
                print(f"JSON parsing failed: {parse_error}. Using fallback query extraction.")

        result = "\n".join(lines)
        return result


# Nodes
def generate_query(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """LangGraph node that generates search queries based on the User's question.

    Uses DeepSeek to create optimized search queries for web research based on
    the User's question.

    Args:
        state: Current graph state containing the User's question
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated queries
    """
    print("---------generate_query----------")
    configurable = Configuration.from_runnable_config(config)

    # check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    # init Model
    llm = get_deepseek_model(temperature=1.0)
    structured_llm = llm.with_structured_output(SearchQueryList)

    current_date = get_current_date()
    formatted_prompt = query_writer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
    )
    
    # Try using structured output first, fall back to manual parsing if needed
    try:
        ## Generate the search queries
        #result = structured_llm.invoke(formatted_prompt)
        #####liushi
        #print("------stream-------")
        stream = structured_llm.stream(formatted_prompt)
        result = next(stream)
        for chunk in stream:
            result += chunk
        return {"search_query": result.query}
        
    except Exception as e:
        print(f"Structured output failed: {e}. Falling back to manual parsing.")
        ##Fallback: Manual JSON parsing
        # Get the fields of SearchQueryList
        try:
            # For Pydantic v2
            model_fields = SearchQueryList.model_fields
            has_rationale = 'rationale' in model_fields
            rationale_required = has_rationale and model_fields['rationale'].is_required()
        except AttributeError:
            # For Pydantic v1
            model_fields = SearchQueryList.__fields__
            has_rationale = 'rationale' in model_fields
            rationale_required = has_rationale and model_fields['rationale'].required
        
        # Create appropriate JSON prompt based on model requirements
        if has_rationale:
            json_prompt = f"""{formatted_prompt}

Respond with a JSON object in this exact format:
{{
    "rationale": "Explanation of why these search queries will help answer the user's question",
    "query": ["query1", "query2", "query3", ...]
}}"""
        else:
            json_prompt = f"""{formatted_prompt}

Respond with a JSON object in this exact format:
{{
    "query": ["query1", "query2", "query3", ...]
}}"""
        
        ##Generate the response
        #response = llm.invoke(json_prompt)
        #####liushi
        print("------stream-------")
        stream = llm.stream(formatted_prompt)
        response = next(stream)
        for chunk in stream:
            #print(chunk)
            response += chunk
        try:
            # Try to extract JSON from the response
            content = response.content
            
            # Find JSON object in the response
            json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result_dict = json.loads(json_str)
            else:
                result_dict = json.loads(content)
            
            # Extract fields based on model requirements
            queries = result_dict.get("query", [])
            
            # Create SearchQueryList object with appropriate fields
            if has_rationale:
                rationale = result_dict.get("rationale", "Generated search queries for the research topic")
                result = SearchQueryList(rationale=rationale, query=queries)
            else:
                result = SearchQueryList(query=queries)
            
        except (json.JSONDecodeError, Exception) as parse_error:
            print(f"JSON parsing failed: {parse_error}. Using fallback query extraction.")
            
            # Final fallback: extract queries from text
            queries = []
            
            # Try to find quoted strings that look like queries
            quoted_strings = re.findall(r'"([^"]+)"', response.content)
            for s in quoted_strings:
                # Filter out strings that are too short or too long to be queries
                if 5 < len(s) < 200 and not s.startswith("{") and not s.startswith("rationale"):
                    queries.append(s)
            
            # If no queries found, use the research topic
            if not queries:
                queries = [get_research_topic(state["messages"])]
            
            # Create result based on model requirements
            if has_rationale:
                result = SearchQueryList(
                    rationale="Fallback: extracted queries from response",
                    query=queries[:state["initial_search_query_count"]]
                )
            else:
                result = SearchQueryList(query=queries[:state["initial_search_query_count"]])
        
        print("search_query:{}".format(result.query))
        return {"search_query": result.query}


def continue_to_web_research(state: QueryGenerationState):
    """LangGraph node that sends the search queries to the web research node.

    This is used to spawn n number of web research nodes, one for each search query.
    """
    return [
        Send("web_research", {"search_query": search_query, "id": int(idx)})
        for idx, search_query in enumerate(state["search_query"])
    ]


def web_research(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs web research using search tools.

    Executes a web search using available search tools in combination with DeepSeek.

    Args:
        state: Current graph state containing the search query and research loop count
        config: Configuration for the runnable, including search API settings

    Returns:
        Dictionary with state update, including sources_gathered, research_loop_count, and web_research_results
    """
    print("----------web_search---------")
    print("query:{}".format(state['search_query']))
    # Configure
    configurable = Configuration.from_runnable_config(config)
    # Model
    llm = get_deepseek_model(temperature=0)

    ##bocha
    #print("search_qury:{}".format(state['search_query']))
    bocha_response = bocha_search(state['search_query'])
    #print("bocha_response:{}".format(bocha_response))
    formatted_prompt = search_summary_instructions.format(
        search_results=bocha_response,
        research_topic=state["search_query"],
    )

    #####no stream
    #response = llm.invoke(formatted_prompt)  

    #####liushi
    stream = llm.stream(formatted_prompt)
    response = next(stream)
    for chunk in stream:
        #print(chunk)
        response += chunk


    return {
        "search_query": [state["search_query"]],
        "web_research_result": [response.content],
    }


def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """LangGraph node that identifies knowledge gaps and generates potential follow-up queries.

    Analyzes the current summary to identify areas for further research and generates
    potential follow-up queries. Uses structured output to extract
    the follow-up query in JSON format.

    Args:
        state: Current graph state containing the running summary and research topic
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated follow-up query
    """
    print("---------reflection---------")
    configurable = Configuration.from_runnable_config(config)
    # Increment the research loop count and get the reasoning model
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = reflection_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n\n---\n\n".join(state["web_research_result"]),
    )
    
    # Add JSON format instruction
    json_prompt = f"""{formatted_prompt}

Respond with a JSON object in this exact format:
{{
    "is_sufficient": true/false,
    "knowledge_gap": "description of what's missing",
    "follow_up_queries": ["query1", "query2", ...]
}}"""
    
    # init DeepSeek
    llm = get_deepseek_model(temperature=1.0)

    ####no stream
    #response = llm.invoke(json_prompt)

    ####liushi
    stream = llm.stream(formatted_prompt)
    response = next(stream)
    for chunk in stream:
        #print(chunk)
        response += chunk
    
    # Parse the JSON response
    try:
        result_dict = json.loads(response.content)
        is_sufficient = result_dict.get("is_sufficient", False)
        knowledge_gap = result_dict.get("knowledge_gap", "")
        follow_up_queries = result_dict.get("follow_up_queries", [])
    except json.JSONDecodeError:
        # Fallback parsing
        is_sufficient = "sufficient" in response.content.lower() or "complete" in response.content.lower()
        knowledge_gap = "Unable to parse knowledge gap"
        follow_up_queries = []
    
    # Create Reflection object
    # from agent.tools_and_schemas import Reflection
    result = Reflection(
        is_sufficient=is_sufficient,
        knowledge_gap=knowledge_gap,
        follow_up_queries=follow_up_queries
    )

    return {
        "is_sufficient": result.is_sufficient,
        "knowledge_gap": result.knowledge_gap,
        "follow_up_queries": result.follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
    }


def evaluate_research(
    state: ReflectionState,
    config: RunnableConfig,
) -> OverallState:
    """LangGraph routing function that determines the next step in the research flow.

    Controls the research loop by deciding whether to continue gathering information
    or to finalize the summary based on the configured maximum number of research loops.

    Args:
        state: Current graph state containing the research loop count
        config: Configuration for the runnable, including max_research_loops setting

    Returns:
        String literal indicating the next node to visit ("web_research" or "finalize_summary")
    """
    print("----------evaluate-----------")
    configurable = Configuration.from_runnable_config(config)
    max_research_loops = (
        state.get("max_research_loops")
        if state.get("max_research_loops") is not None
        else configurable.max_research_loops
    )
    if state["is_sufficient"] or state["research_loop_count"] >= max_research_loops:
        return "finalize_answer"
    else:
        return [
            Send(
                "web_research",
                {
                    "search_query": follow_up_query,
                    "id": state["number_of_ran_queries"] + int(idx),
                },
            )
            for idx, follow_up_query in enumerate(state["follow_up_queries"])
        ]


def finalize_answer(state: OverallState, config: RunnableConfig):
    """LangGraph node that finalizes the research summary.

    Prepares the final output by deduplicating and formatting sources, then
    combining them with the running summary to create a well-structured
    research report with proper citations.

    Args:
        state: Current graph state containing the running summary and sources gathered

    Returns:
        Dictionary with state update, including running_summary key containing the formatted final summary with sources
    """
    print("---------finalize_answer------------")
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = answer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n---\n\n".join(state["web_research_result"]),
    )

    # init DeepSeek
    llm = get_deepseek_model(temperature=0)

    ##no stream
    #result = llm.invoke(formatted_prompt)
    
    #####liushi
    stream = llm.stream(formatted_prompt)
    result = next(stream)
    #print("--------aaa-------")
    for chunk in stream:
        #print(chunk)
        result += chunk
    #print("-------bbbb-------")

    # Replace the short urls with the original urls and add all used urls to the sources_gathered
    unique_sources = []
    for source in state["sources_gathered"]:
        if source["short_url"] in result.content:
            result.content = result.content.replace(
                source["short_url"], source["value"]
            )
            unique_sources.append(source)

    ###temp save
    # with open("test.md", 'w', encoding='utf-8') as f:
    #     f.write(result.content)


    return {
        "messages": [AIMessage(content=result.content)],
        "sources_gathered": unique_sources,
    }


def enhance_markdown(state: OverallState, config: RunnableConfig):
    """LangGraph node that enhances the markdown output with images.
    
    Takes the finalized answer (which should be in markdown format) and
    enhances it by adding relevant images for numbered subsections using
    Bocha AI image search.
    
    Args:
        state: Current graph state containing the messages with markdown content
        config: Configuration for the runnable
        
    Returns:
        Dictionary with state update, including enhanced markdown content
    """
    # Get the Bocha API key
    bocha_api_key = os.getenv("BOCHA_API_KEY")
    if not bocha_api_key:
        print("⚠️ Bocha API key not found. Skipping markdown enhancement.")
        return state
    
    # Get the last message content (should be the finalized answer)
    if not state.get("messages") or not state["messages"]:
        return state
    
    last_message = state["messages"][-1]
    markdown_content = last_message.content

    enhancer = MarkdownImageEnhancer()
    
    # Enhance the markdown content
    try:
        print("-------------MarkdownImageEnhancer----------")
        enhanced_content = enhancer.enhance_markdown_content(markdown_content)
        #print("enhanced_content:{}".format(enhanced_content))
        #print("bbbbbbbbbb")
        # Update the state with enhanced content
        return {
            "messages": [AIMessage(content=enhanced_content)],
            "sources_gathered": state.get("sources_gathered", [])
        }
    except Exception as e:
        print(f"❌ Error enhancing markdown: {e}")
        return state





# Create our Agent Graph
builder = StateGraph(OverallState, config_schema=Configuration)

# Define the nodes we will cycle between
builder.add_node("generate_query", generate_query)
builder.add_node("web_research", web_research)
builder.add_node("reflection", reflection)
builder.add_node("finalize_answer", finalize_answer)
builder.add_node("enhance_markdown", enhance_markdown)
builder.add_node("image_check",image_check)

# Set the entrypoint as `generate_query`
# This means that this node is the first one called
builder.add_edge(START, "generate_query")
# Add conditional edge to continue with search queries in a parallel branch
builder.add_conditional_edges(
    "generate_query", continue_to_web_research, ["web_research"]
)
# Reflect on the web research
builder.add_edge("web_research", "reflection")
# Evaluate the research
builder.add_conditional_edges(
    "reflection", evaluate_research, ["web_research", "finalize_answer"]
)


builder.add_edge("finalize_answer", "enhance_markdown")
builder.add_edge("enhance_markdown","image_check")
# End after enhancement
builder.add_edge("image_check", END)

graph = builder.compile(name="pro-search-agent")