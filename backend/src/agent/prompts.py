from datetime import datetime


# Get current date in a readable format
def get_current_date():
    return datetime.now().strftime("%B %d, %Y")


query_writer_instructions = """Your goal is to generate sophisticated and diverse web search queries. These queries are intended for an advanced automated web research tool capable of analyzing complex results, following links, and synthesizing information.

Instructions:
- Always prefer a single search query, only add another query if the original question requests multiple aspects or elements and one query is not enough.
- Each query should focus on one specific aspect of the original question.
- Don't produce more than {number_queries} queries.
- Queries should be diverse, if the topic is broad, generate more than 1 query.
- Don't generate multiple similar queries, 1 is enough.
- Query should ensure that the most current information is gathered. The current date is {current_date}.

Format: 
- Format your response as a JSON object with ALL two of these exact keys:
   - "rationale": Brief explanation of why these queries are relevant
   - "query": A list of search queries

Example:

Topic: What revenue grew more last year apple stock or the number of people buying an iphone
```json
{{
    "rationale": "To answer this comparative growth question accurately, we need specific data points on Apple's stock performance and iPhone sales metrics. These queries target the precise financial information needed: company revenue trends, product-specific unit sales figures, and stock price movement over the same fiscal period for direct comparison.",
    "query": ["Apple total revenue growth fiscal year 2024", "iPhone unit sales growth fiscal year 2024", "Apple stock price growth fiscal year 2024"],
}}
```

Context: {research_topic}"""


web_searcher_instructions = """Conduct targeted Google Searches to gather the most recent, credible information on "{research_topic}" and synthesize it into a verifiable text artifact.

Instructions:
- Query should ensure that the most current information is gathered. The current date is {current_date}.
- Conduct multiple, diverse searches to gather comprehensive information.
- Consolidate key findings while meticulously tracking the source(s) for each specific piece of information.
- The output should be a well-written summary or report based on your search findings. 
- Only include the information found in the search results, don't make up any information.

Research Topic:
{research_topic}
"""

reflection_instructions = """You are an expert research assistant analyzing summaries about "{research_topic}".

Instructions:
- Identify knowledge gaps or areas that need deeper exploration and generate a follow-up query. (1 or multiple).
- If provided summaries are sufficient to answer the user's question, don't generate a follow-up query.
- If there is a knowledge gap, generate a follow-up query that would help expand your understanding.
- Focus on technical details, implementation specifics, or emerging trends that weren't fully covered.

Requirements:
- Ensure the follow-up query is self-contained and includes necessary context for web search.

Output Format:
- Format your response as a JSON object with these exact keys:
   - "is_sufficient": true or false
   - "knowledge_gap": Describe what information is missing or needs clarification
   - "follow_up_queries": Write a specific question to address this gap

Example:
```json
{{
    "is_sufficient": true, // or false
    "knowledge_gap": "The summary lacks information about performance metrics and benchmarks", // "" if is_sufficient is true
    "follow_up_queries": ["What are typical performance benchmarks and metrics used to evaluate [specific technology]?"] // [] if is_sufficient is true
}}
```

Reflect carefully on the Summaries to identify knowledge gaps and produce a follow-up query. Then, produce your output following this JSON format:

Summaries:
{summaries}
"""

answer_instructions = """Generate a high-quality answer to the user's question based on the provided summaries.

Instructions:
- The current date is {current_date}.
- You are the final step of a multi-step research process, don't mention that you are the final step. 
- You have access to all the information gathered from the previous steps.
- You have access to the user's question.
- Generate a high-quality answer to the user's question based on the provided summaries and the user's question.
- Elaborate on each section of the answer, expanding on details to enhance readability.
- Use markdown format.
- The final answer should be over 5000 words.
- If there is no language requirement in {research_topic}, the answer should be in the same language as {research_topic}
- Do not generate HTML content.

User Context:
- {research_topic}

Summaries:
{summaries}"""

search_summary_instructions = """你是一个专业研究助手，需基于以下搜索结果和用户问题，将其整理成内容详细、丰富、有逻辑的文本。

说明:
1.输出主体为中文，除特定英文专业术语
2.输出应为基于搜索结果精心编写的报告文本。
3.仅包含搜索结果中找到的信息，请勿编造任何信息。
4.对每个部分进行展开描述，在不编造的前提下增加描述性内容。

【搜索结果】
{search_results}

【用户问题】
{research_topic}

"""

image_insert_prompt = """
你是一个专业的文档配图助手。请根据下方提供的 Markdown 中的{heading}和{content}，判断该部分是否适合插入配图。如果适合，请为该部分生成用于图片检索的搜索query，并描述建议插图应插入在内容的哪个位置。

【任务要求】
1. 逐条判断每个标题和其对应内容是否适合插入配图。
2. 如果适合，请生成一个简短的图片搜索query,包含关键描述物体或话题即可，无需多余的形容词，以"的图片"结尾。
3. 指出插图的位置，每个位置描述严格按照"在xxx下方插入"格式输出，其中xxx为原文内容，从{content}中选出，不可有任何改写。
4. 生成的图片搜索query数目不超过一个。
5. query应多样化，不同query应涉及不同方面或者话题。
6. query应尽量简短、简洁、易懂。

【输出格式】
输出格式为JSON对象，并包含以下两个键：
{{
    "query":["query1"]
    "loc":["loc1"]
}}
"""



image_match_prompt = """
判断这张图是否适合作为"{content}"文字的插图，直接返回适合或者不适合,不用解释原因。
"""
