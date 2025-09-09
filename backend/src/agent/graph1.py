import os
import sys
from pathlib import Path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0].parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
if str(ROOT.parent) not in sys.path:
    sys.path.append(str(ROOT.parent))
if str(ROOT.parent.parent) not in sys.path:
    sys.path.append(str(ROOT.parent.parent))
output_path = str(ROOT.parent.parent) + "/" + "outputs"
if output_path not in sys.path:
    sys.path.append(output_path)
# print(os.path.exists("/deepresearch/agent_one_graph/backend/.env"))
print(sys.path)

from tkinter import NO
from tkinter.constants import NONE
from unittest import result

import json
from datetime import datetime
import requests
import re
import base64
from typing import List, Dict, Optional, Tuple, final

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
from e2b_desktop import Sandbox
from e2b.sandbox.main import SandboxSetup
from e2b_desktop.main import _VNCServer
from openai import OpenAI



from src.agent.state import (
    OverallState,
    QueryGenerationState,
    ReflectionState,
    WebSearchState,
)
from src.agent.configuration import Configuration
from src.agent.prompts import (
    get_current_date,
    query_writer_instructions,
    web_searcher_instructions,
    reflection_instructions,
    answer_instructions,
    image_insert_prompt,
    search_summary_instructions,
    image_match_prompt
)
from src.agent.utils import (
    get_citations,
    get_research_topic,
    insert_citation_markers,
    resolve_urls,
)
#print("-------------------")
#print(os.path.exists("D:\\mty\\work\\2025\\yanfa\\deepresearch\\deepresearch_v4\\agent_one_graph\\backend\\.env"))
#load_dotenv("D:\\mty\\work\\2025\\yanfa\\deepresearch\\deepresearch_v4\\agent_one_graph\\backend\\.env")
load_dotenv("/deepresearch/agent_one_graph/backend/.env")


def get_host(self: SandboxSetup, port: int) -> str:
    """
    Monkey patch the get_host method to return the correct host address
    """
    if self.connection_config.debug:
        domain = self.connection_config.domain.split('//')[-1].split(':')[0]
        print(f"{domain}:{port}")
        return f"{domain}:{port}"
    
    return f"{port}-{self.sandbox_id}.{self.connection_config.domain}"

Sandbox.get_host = get_host
Sandbox.envd_port = 49990
_VNCServer._port = 6088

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
            "Host":"api.bochaai.com"
        }
        
        # Bocha AI search parameters
        payload = {
            "query": query,
            "freshness": freshness,  # Options: oneDay, oneWeek, oneMonth, oneYear, noLimit
            "summary": summary,  # Whether to return summaries
            "count": count  # Number of results to return
        }
        
        response = requests.request("POST",url, headers=headers, json=payload,verify=False)
        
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

def get_deepseek_model(model_name="MODEL_NAME", temperature=0.7):

    print("model_name:{}".format(os.getenv(model_name)))
    """Initialize DeepSeek model using OpenAI-compatible API."""
    return ChatOpenAI(
        model=os.getenv(model_name),
        api_key=os.getenv("MODEL_API_KEY"),
        base_url=os.getenv("MODEL_BASE_URL"),
        temperature=os.getenv("MODEL_TEMPERATURE"),
        max_retries = 2,
        timeout=600,
    )


# Markdown Image Enhancer functionality
class MarkdownImageEnhancer:
    """Enhances markdown content with images for each numbered subsection from Bocha AI."""

    def __init__(self,root_dir_name):

        self.llm = get_deepseek_model(model_name="IMAGE_QUERY_MODEL")
        #self.llm = get_deepseek_model()
        self.image_lines = []
        self.image_urls = []
        #####添加本地地址
        self.image_url_lines = []
        #self.sandbox = Sandbox(timeout=1200)
        # Sandbox.get_host = self.get_host
        # Sandbox.envd_port = 49990
        # _VNCServer._port = 6088
        self.sandbox = Sandbox(domain=os.getenv('SANDBOX_DOMAIN'), debug=True,timeout=1200)
        self.sandbox_path = self.make_dir(root_dir_name)

    
    # def get_host(self: SandboxSetup, port: int) -> str:
    #     """
    #     Monkey patch the get_host method to return the correct host address
    #     """
    #     if self.connection_config.debug:
    #         domain = self.connection_config.domain.split('//')[-1].split(':')[0]
    #         print(f"{domain}:{port}")
    #         return f"{domain}:{port}"
        
    #     return f"{port}-{self.sandbox_id}.{self.connection_config.domain}"

    def make_dir(self,root_dir_name):
        root_path = "/home/user/deepresearch"
        dir_path = root_path + "/" + root_dir_name
        print("dir_path:{}".format(dir_path))
        ls_command = f'ls -la "{root_path}"'
        mkdir_command = f'mkdir "{dir_path}"'
        image_path = dir_path + "/images"
        print("image_path:{}".format(image_path))
        
        try:
            ls_result = self.sandbox.commands.run(ls_command)
            if ls_result.exit_code == 0:
                makedir_result = self.sandbox.commands.run(mkdir_command)
                if makedir_result.exit_code == 0:
                    print("{} exists".format(dir_path))
                mkdir_command = f'mkdir "{image_path}"'
                makedir_result = self.sandbox.commands.run(mkdir_command)
                if makedir_result.exit_code == 0:
                    print("{} exists".format(image_path))
        except Exception as e:
            print(f"❌ 执行过程中发生错误: {str(e)}")
            if "No such file or directory" in str(e):
                print("No such file or directory")
        return dir_path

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

    def insert_image_after_keyword(self,lines,keyword, image_url, alt_text="图片描述", use_html=False):
        """
        在指定关键词后插入图片
        
        Args:
            lines: 文档行列表
            keyword: 关键词
            image_url: 图片URL或base64数据
            alt_text: 图片描述
            use_html: 是否使用HTML标签（推荐用于base64图片）
        """
        is_base64 = image_url.startswith('data:image/')
        
        for idx, line in enumerate(lines):
            if keyword in line:
                #print("line:{}".format(line))
                if is_base64:
                    if line in self.image_lines:
                        break
                    lines.insert(idx + 1, f'\n![{alt_text}]({image_url})\n\n')
                    self.image_lines.append(line)
                    break
                else:
                    if line in self.image_url_lines:
                        break
                    lines.insert(idx + 1, f'\n![{alt_text}]({image_url})\n\n')
                    self.image_url_lines.append(line)
                    break
        return lines
    
    def extract_sections_dict(self,markdown_text):
        # 匹配所有标题，捕获标题级别和标题内容
        pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
        matches = list(pattern.finditer(markdown_text))
        
        result = {}
        for i in range(len(matches) - 1):
            level1 = len(matches[i].group(1))
            level2 = len(matches[i+1].group(1))
            title = matches[i].group(2).strip()
            # 只提取后一个标题级别 >= 前一个标题级别的片段
            if level2 <= level1:
                start = matches[i].end()
                end = matches[i+1].start()
                content = markdown_text[start:end].strip()
                if content:
                    result[title] = content
        # 处理最后一个标题到文档结尾的内容
        if matches:
            last_title = matches[-1].group(2).strip()
            last_content = markdown_text[matches[-1].end():].strip()
            if last_content:
                result[last_title] = last_content
        return result
        
    def verify_image_file(self,file_path):
        """
        验证下载的图片文件是否完整
        """
        try:
            with open(file_path, 'rb') as f:
                # 读取文件头部分字节来检查文件类型
                header = f.read(10)
                
            # 检查常见图片格式的魔数
            if header.startswith(b'\xff\xd8\xff'):
                print("📸 文件类型验证: JPEG 图片")
                return True
            elif header.startswith(b'\x89PNG'):
                print("📸 文件类型验证: PNG 图片")
                return True
            elif header.startswith(b'GIF8'):
                print("📸 文件类型验证: GIF 图片")
                return True
            elif header.startswith(b'RIFF') and b'WEBP' in header:
                print("📸 文件类型验证: WebP 图片")
                return True
            else:
                print(f"⚠️ 警告: 无法识别的文件格式，文件头: {header.hex()}")
                return False
        except Exception as e:
            print(f"❌ 文件验证失败: {str(e)}")
            return False

    def download_from_sandbox_binary(self,remote_path, local_root_path):
        """
        从沙箱下载二进制文件到本地 - 使用base64编码方式
        这是处理图片等二进制文件最安全的方法
        
        Args:
            sandbox: E2B 沙箱实例
            remote_path: 沙箱中的文件路径
            local_path: 本地保存路径
        """
        try:
            # 确保本地目录存在
            if os.path.exists(local_root_path) and os.path.isdir(local_root_path):

                html_root_dir = local_root_path + "/html/"
                #html_root_dir = local_root_path + "\\html\\"
                if not os.path.exists(html_root_dir):
                    print("make :{}".format(html_root_dir))
                    os.mkdir(html_root_dir)
                else:
                    print("dir is exist :{}".format(html_root_dir))

                print(f"📥 正在从沙箱下载文件: {remote_path} -> {html_root_dir}")
            
                # 使用 base64 编码读取文件 - 这是处理二进制文件的最佳方式
                download_command = f"base64 -w 0 {remote_path}"
                base64_result = self.sandbox.commands.run(download_command)
            
                if base64_result.exit_code != 0:
                    raise Exception(f"base64 编码失败: {base64_result.stderr}")

                image_base64 = base64_result.stdout.strip()       
                # 解码 base64 内容
                file_content = base64.b64decode(base64_result.stdout.strip())
            
                # 写入本地文件（二进制模式）
                image_name = remote_path.split("/")[-1]
                print("image_name:{}".format(image_name))
                local_path = html_root_dir + image_name
                print("local_path:{}".format(local_path))
                with open(local_path, 'wb') as f:
                    f.write(file_content)
                print("image save success!!!")
                # 验证文件是否下载成功
                if os.path.exists(local_path):
                    file_size = os.path.getsize(local_path)
                    print(f"✅ 文件下载成功！")
                    print(f"📍 本地路径: {local_path}")
                    print(f"📏 文件大小: {file_size} 字节")
                
                # 验证图片文件完整性
                if self.verify_image_file(local_path):
                    base64_data = f"data:image/png;base64,{image_base64}"
                    return [image_name,base64_data]

            else:
                print("❌ 文件下载失败：本地文件夹不存在")
                return []
                
        except Exception as e:
            print(f"❌ 下载文件时发生错误: {str(e)}")
            return []

    def get_image_base64_from_url(self,image_url,local_root_path):

        try:
            # ls_command = f'ls -la "/home/user/deepresearch/output.md"'
            # 在沙箱中执行 wget 命令
            print("正在下载图片...")
            image_name = image_url.split("/")[-1]
            image_name = self.sandbox_path + "/images/" + image_name
            print("image_name:{}".format(image_name))
            # 构建 wget 命令，添加更多参数确保下载成功
            wget_command = f'wget --no-check-certificate -O "{image_name}" "{image_url }"'
            # 执行命令
            result = self.sandbox.commands.run(wget_command)
            # 检查命令执行结果
            if result.exit_code == 0:
                print("✅ 下载成功！")               
                # 验证文件是否存在并获取文件信息
                ls_command = f'ls -la "{image_name}"'
                ls_result = self.sandbox.commands.run(ls_command)
                if ls_result.exit_code == 0:
                    print(ls_result.stdout)
                    
                    # 从沙箱下载文件到本地
                    download_result=self.download_from_sandbox_binary(image_name,local_root_path)
                    return download_result
                    
                else:
                    print("⚠️ 警告：无法找到下载的文件")
                    return []
                    
            else:
                print(f"❌ 下载失败，退出码: {result.exit_code}")
                print(f"标准输出: {result.stdout}")
                print(f"标准错误: {result.stderr}")
                return []
                    
        except Exception as e:
            print(f"❌ 执行过程中发生错误: {str(e)}")
            return []

    def image_check(self,content):

        # 按段落分割（以两个及以上换行分割）
        paragraphs = re.split(r'\n\s*\n', content)
        img_pattern = re.compile(
        r'!\[(.*?)\]\((data:image\/[a-zA-Z0-9\+\-\.]+;base64,[A-Za-z0-9+/=]+)\)'
        r'|<img\s+[^>]*alt=["\'](.*?)["\'][^>]*src=["\'](data:image\/[a-zA-Z0-9\+\-\.]+;base64,[A-Za-z0-9+/=]+)["\'][^>]*>',
        re.IGNORECASE
    )
        #print("paragraphs:{}".format(paragraphs))
        result = []

        # 记录每一行属于哪个段落
        para_spans=[]
        pos=0
        for para in paragraphs:
            start = content.find(para, pos)
            para_spans.append((start, start + len(para)))
            pos = start + len(para)

        for match in img_pattern.finditer(content):
            # 获取图片base64
            if match.group(1) is not None and match.group(2) is not None:
                # markdown ![alt_text](data:image...)
                alt_text = match.group(1)
                base64_str = match.group(2)
            elif match.group(3) is not None and match.group(4) is not None:
                # html <img alt="..." src="data:image...">
                alt_text = match.group(3)
                base64_str = match.group(4)
            else:
                alt_text = None
                base64_str = None
            img_start = match.start()
            # 找到图片前的段落
            previous_para = ""
            for i, (start, end) in enumerate(para_spans):
                if end < img_start:
                    previous_para = paragraphs[i]
                elif start > img_start:
                    break
            result.append({
                "image_base64": base64_str,
                "alt_text":alt_text,
                "previous_paragraph": previous_para.strip()
                
            })
        print(len(result))

        ####puanduan image 
        remove_images = []
        remove_alt_text = []
        for item in result:
            
            formatted_prompt = image_match_prompt.format(
                content = item["previous_paragraph"]
            )
            
            messages=[{"role": "user","content": [
                    {"type": "image_url",
                    "image_url":  {"url":item["image_base64"]}},
                    {"type": "text", "text": formatted_prompt},
                    ]}]

            try:
                # client = OpenAI(
                #     # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
                #     api_key="sk-4a0920cb45ae4495a9f099ac72a3cb84",
                #     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                #     )
                # #print(messages)
                # completion = client.chat.completions.create(
                # model="qwen-vl-plus",  # 此处以qwen-vl-plus为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
                # messages=messages
                # )
                # print(completion)

                # data = json.loads(completion.model_dump_json())
                # result = data['choices'][0]['message']['content']

                #####70机器调用vl模型
                url = "http://10.230.123.70:4000/v1/chat/completions" # chatopenai格式下到/v1即可
                headers = {
                    "Authorization": "Bearer sk-juzhizhinengtipingtaiadmi"
                }
                data = {
                    "model": "Qwen25_VL_72B",
                    'messages': messages
                }
                data = json.dumps(data)

                res = requests.post(url, headers=headers, data=data, timeout=600)
                result = res.json()['choices'][0]['message']['content']
                print(result)

                if  "不适合" in result:
                    #print(item["previous_paragraph"])
                    remove_images.append(item["image_base64"].strip())
                    remove_alt_text.append(item['alt_text'])
            except Exception as e:
                print(f"❌ Error vl model match: {e}")
                remove_images.append(item["image_base64"].strip())
                remove_alt_text.append(item['alt_text'])

        print("remove_alt_text:{}".format(remove_alt_text))    
        ####remove unsuitable images
        lines = content.splitlines()
        for line in lines:
            if "data:image/" in line:
                comma_pos = line.find('[')
                end_pos = line.find(']')
                if comma_pos != -1:
                    image_alt = line[comma_pos + 1:end_pos]
                if image_alt.strip() in remove_alt_text:
                    print("cccccccc")
                    lines.remove(line)
            else:
                continue
         
        content = "\n".join(lines)
        return content,remove_alt_text

    def html_image_remove(self,content,remove_alt_text):
        lines = content.splitlines()
        for line in lines:
            if line.startswith("!"):
                comma_pos = line.find('[')
                end_pos = line.find(']')
                if comma_pos != -1:
                    image_alt = line[comma_pos + 1:end_pos]
                if image_alt.strip() in remove_alt_text:
                    print("cccccccc")
                    lines.remove(line)
            else:
                continue
         
        content = "\n".join(lines)
        return content
        

    def enhance_markdown_content(self, content: str, local_root_path,base64=True) -> str:
        """Enhance markdown content with images for numbered subsections."""
        lines = content.splitlines()
        lines_html = content.splitlines()
        #lowest_heading_content = self.extract_lowest_level_headings_content(lines)
        
        lowest_heading_content = self.extract_sections_dict(content)
        
        #####插入图片
        for heading, content in lowest_heading_content.items():
            formatted_prompt = image_insert_prompt.format(
                heading = heading,
                content = content,
            )
            # print("formatted_prompt:{}".format(formatted_prompt))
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
                        if image_results[0] in self.image_urls:
                            print("image exists!")
                            continue
                        self.image_urls.append(image_results[0])
                        loc = image_loc[i]
                        match = re.search(r'在(.*?)下方插入', loc)
                        if match:
                            keyword = match.group(1)
                        else:
                            #print("{} not match".format(loc))
                            keyword = loc
                        
                        print("keyword:{}".format(keyword))
                        
                        if base64:
                            sd_result = self.get_image_base64_from_url(image_results[0],local_root_path)
                            if not sd_result:
                                continue
                            image_base64=sd_result[1]
                            image_path = sd_result[0]
                            if not image_base64 or not image_path:
                                print("imagebase64 or image_path get error")
                                continue
                            lines = self.insert_image_after_keyword(lines,keyword,image_base64,alt_text=query)
                            lines_html = self.insert_image_after_keyword(lines_html,keyword,image_path,alt_text=query)
                        else:
                            lines = self.insert_image_after_keyword(lines,keyword,image_results[0],alt_text=query)
                    else:
                        print("no images:{}".format(query))
                        
            except (json.JSONDecodeError, Exception) as parse_error:
                print(f"JSON parsing failed: {parse_error}. Using fallback query extraction.")

        print("image insert success!!!!!")
        result = "\n".join(lines)
        result_html = "\n".join(lines_html)

        #####删除不合适图片
        final_content,remove_alts = self.image_check(result)
        print("check success!!!")
        content_path = local_root_path + "/output.md"
        #content_path = local_root_path + "\\output.md"
        print("content_path:{}".format(content_path))
        with open(content_path, 'w', encoding='utf-8') as file:
            file.write(final_content)
        final_html_content = self.html_image_remove(result_html,remove_alts)
        html_content_path = local_root_path + "/html/" +  "output.md"
        #html_content_path = local_root_path + "\\html\\" +  "outut.md"
        with open(html_content_path, 'w', encoding='utf-8') as file:
            file.write(final_html_content)

        return content_path,local_root_path+"/html/"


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
    root_dir_name = get_research_topic(state["messages"])
    html = 0
    # if "网页" in root_dir_name or "html" in root_dir_name:
    #     html=1
    print("html:{}".format(html))
    print("research_topic:{}".format(get_research_topic(state["messages"])))
    root_dir_name = re.sub(r'[^\w\s-]', '', root_dir_name.lower())[:50]
    root_dir_name = re.sub(r'[-\s]+', '-', root_dir_name)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    #root_dir_name = f"D:\\mty\\work\\2025\\yanfa\\deepresearch\\deepresearch_v4\\agent_one_graph\\backend\\outputs\\{root_dir_name}_{timestamp}"
    root_dir_name = f"/deepresearch/agent_one_graph/backend/outputs/{root_dir_name}_{timestamp}"
    try:
        os.mkdir(root_dir_name)
    except FileExistsError:
        print(f"文件夹 {root_dir_name} 已存在")
    except PermissionError:
        print("权限不足，无法创建")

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
        return {"search_query": result.query,"root_dir_name":root_dir_name,"html":html}
        
    except Exception as e:
        #print(f"Structured output failed: {e}. Falling back to manual parsing.")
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
        stream = llm.stream(json_prompt)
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
        
        # print("search_query:{}".format(result.query))
        return {"search_query": result.query,"root_dir_name":root_dir_name,"html":html}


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
    print("root_dir_name:{}".format(state['root_dir_name']))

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
    stream = llm.stream(json_prompt)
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
    except (json.JSONDecodeError, Exception) as parse_error:
        print(f"JSON parsing failed: {parse_error}. Using fallback query extraction.")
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
    with open("/deepresearch/agent_one_graph/backend/outputs/result.md", 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    # with open("D:\\mty\\work\\2025\\yanfa\\deepresearch\\deepresearch_v4\\agent_one_graph\\backend\\outputs\\result.md", 'w', encoding='utf-8') as f:
    #     f.write(markdown_content)
    print("original markdown save finish!!!")
    sandbox_root_name = state['root_dir_name'].split("/")[-1]
    enhancer = MarkdownImageEnhancer(sandbox_root_name)
    
    # Enhance the markdown content
    try:
        print("-------------MarkdownImageEnhancer----------")
        local_root_path = state['root_dir_name']
        print("local_root_path:{}".format(local_root_path))
        content_paths = enhancer.enhance_markdown_content(markdown_content,local_root_path)
        print("content_paths:{}".format(content_paths))
        #print("enhanced_content:{}".format(enhanced_content))
        #print("bbbbbbbbbb")
        # Update the state with enhanced content
        print("enhance finish !!!")
        sandbox = Sandbox(domain=os.getenv('SANDBOX_DOMAIN'), debug=True,timeout=1200)
        sb_path = "/home/user/deepresearch/" + sandbox_root_name + "/output.md"
        print("sb_path:{}".format(sb_path))
        with open(content_paths[0],'r',encoding='utf-8') as file:
            content = file.read()
            sandbox.files.write(sb_path,content)
        print("sandbox write finish!!!")

        ####ceshi
        content = sandbox.files.read(sb_path)
        with open("sb_file.md","w",encoding='utf-8') as file:
            # content_bi = content.encode("utf-8")
            file.write(content)

        return {
            "messages": AIMessage(content=[sb_path]),
            "html":state['html']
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
# End after enhancement
builder.add_edge("enhance_markdown", END)

graph = builder.compile(name="pro-search-agent")