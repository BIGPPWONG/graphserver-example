import os
import sys
from pathlib import Path


# 获取当前脚本的绝对路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]  # 从 src/agent/ 向上三级到 backend/
BACKEND_DIR = ROOT  # backend 目录
PROJECT_ROOT = ROOT.parent  # agent_one_graph 目录
DEEPRESEARCH_ROOT = PROJECT_ROOT.parent  # deepresearch 目录

# 添加路径到 sys.path
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
if str(DEEPRESEARCH_ROOT) not in sys.path:
    sys.path.append(str(DEEPRESEARCH_ROOT))

# 动态构建输出路径
OUTPUT_PATH = BACKEND_DIR / "outputs"
if str(OUTPUT_PATH) not in sys.path:
    sys.path.append(str(OUTPUT_PATH))

print(f"当前脚本路径: {FILE}")
print(f"Backend目录: {BACKEND_DIR}")
print(f"输出目录: {OUTPUT_PATH}")
print(f"系统路径: {sys.path}")

# from tkinter import NO
# from tkinter.constants import NONE
# from unittest import result

import json
from datetime import datetime
import requests
import re
import base64
from typing import List, Dict, Optional, Tuple, final

import os
import base64
import mimetypes
import re
from typing import List, Dict, Tuple
import anyio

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
from urllib.parse import urljoin
from e2b_desktop import Sandbox
from e2b.sandbox.main import SandboxSetup
from e2b_desktop.main import _VNCServer
from openai import OpenAI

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
    image_match_prompt
)
from agent.utils import (
    get_citations,
    get_research_topic,
    insert_citation_markers,
    resolve_urls,
)

# 动态加载 .env 文件
ENV_FILE = BACKEND_DIR / ".env"
print(f"加载环境配置文件: {ENV_FILE}")
load_dotenv(str(ENV_FILE))
# 验证环境变量是否加载
print(f"正在加载 .env 文件: {ENV_FILE}")
print(f"文件是否存在: {ENV_FILE.exists()}")

# 打印关键变量
print("环境变量检查:")
print(f"  MODEL_NAME={os.getenv('MODEL_NAME')}")
print(f"  BOCHA_API_KEY={'已设置' if os.getenv('BOCHA_API_KEY') else '未设置'}")
print(f"  SANDBOX_DOMAIN={os.getenv('SANDBOX_DOMAIN')}")


def get_host(self: SandboxSetup, port: int) -> str:
    """
    Monkey patch the get_host method to return the correct host address
    """
    if self.connection_config.debug:
        domain = self.connection_config.domain.split('//')[-1].split(':')[0]
        print(f"{domain}:{port}")
        return f"{domain}:{port}"
    
    return f"{port}-{self.sandbox_id}.{self.connection_config.domain}"

# 测试
# Sandbox.get_host = get_host
# Sandbox.envd_port = 49990
# _VNCServer._port = 6088
# 生产
Sandbox.get_host = get_host
Sandbox.envd_port = 49983
_VNCServer._port = 6088

# Bocha AI Search Tool for DeepSeek
def bocha_search(query,freshness="noLimit",count=15,summary=True,image=False):
    """Search using Bocha AI (博查AI) and return results."""
    
    if not os.getenv("BOCHA_API_KEY"):
        return f"Bocha AI API key not found. Please set BOCHA_API_KEY in your .env file"
    
    try:
        url = os.getenv("BOCHA_URL")
        headers = {
            "Authorization": f"Bearer {os.getenv('BOCHA_API_KEY')}",
            "Content-Type": "application/json",
            "Host":"api.bochaai.com"
        }
        
        payload = {
            "query": query,
            "freshness": freshness,
            "summary": summary,
            "count": count
        }
        
        response = requests.request("POST",url, headers=headers, json=payload,verify=False)
        
        results = []
        if response.status_code == 200:
            response = response.json()
            if not response['data']:
                return results
            if not image:
                if not response['data']['webPages'] or not response['data']['webPages']['value']:
                    return results
                webpages = response['data']['webPages']['value']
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

def get_deepseek_model1():
    print("model_name:{}".format(os.getenv("HTML_BUILD_MODEL")))
    """Initialize DeepSeek model using OpenAI-compatible API."""
    return ChatOpenAI(
        model=os.getenv("HTML_BUILD_MODEL"),
        api_key=os.getenv("HTML_MODEL_KEY"),
        base_url=os.getenv("HTML_MODEL_URL"),
        temperature=os.getenv("MODEL_TEMPERATURE"),
        max_retries = 2,
        timeout=600,
    )

# Markdown Image Enhancer functionality
class MarkdownImageEnhancer:
    """Enhances markdown content with images for each numbered subsection from Bocha AI."""

    def __init__(self,root_dir_name):
        self.llm = get_deepseek_model(model_name="IMAGE_QUERY_MODEL")
        # self.llm = get_deepseek_model()
        self.image_lines = []
        self.image_urls = []
        self.image_url_lines = []
        self.sandbox = Sandbox(domain=os.getenv('SANDBOX_DOMAIN'), debug=True,timeout=1200)
        # self.sandbox = Sandbox(timeout=1200)
        self.sandbox_path = self.make_dir(root_dir_name)

    def make_dir(self, root_dir_name):
        import os
        
        root_path = "/home/user/deepresearch"
        dir_path = os.path.join(root_path, root_dir_name)
        image_path = os.path.join(dir_path, "images")
        
        print(f"dir_path: {dir_path}")
        print(f"image_path: {image_path}")
        
        try:
            mkdir_cmd = f'mkdir -p "{dir_path}" "{image_path}"'
            result = self.sandbox.commands.run(mkdir_cmd)
            
            if result.exit_code == 0:
                print(f"✅ 成功创建目录: {dir_path}")
                print(f"✅ 成功创建目录: {image_path}")
            else:
                print(f"❌ 创建目录失败: {result.stderr}")
                
            ls_dir = f'ls -la "{dir_path}"'
            ls_images = f'ls -la "{image_path}"'
            
            dir_check = self.sandbox.commands.run(ls_dir)
            img_check = self.sandbox.commands.run(ls_images)
            
            if dir_check.exit_code == 0:
                print(f"✅ 验证: {dir_path} 存在")
            if img_check.exit_code == 0:
                print(f"✅ 验证: {image_path} 存在")
                
        except Exception as e:
            print(f"❌ 执行过程中发生错误: {str(e)}")
            
            try:
                print("🔄 尝试备用方案...")
                
                if not self._check_dir_exists(root_path):
                    root_cmd = f'mkdir -p "{root_path}"'
                    self.sandbox.commands.run(root_cmd)
                    
                if not self._check_dir_exists(dir_path):
                    dir_cmd = f'mkdir -p "{dir_path}"'
                    self.sandbox.commands.run(dir_cmd)
                    
                if not self._check_dir_exists(image_path):
                    img_cmd = f'mkdir -p "{image_path}"'
                    self.sandbox.commands.run(img_cmd)
                    
                print("✅ 备用方案执行完成")
                
            except Exception as backup_e:
                print(f"❌ 备用方案也失败: {str(backup_e)}")
        
        return dir_path

    def _check_dir_exists(self, path):
        """检查目录是否存在"""
        try:
            result = self.sandbox.commands.run(f'test -d "{path}"')
            return result.exit_code == 0
        except:
            return False

    def extract_lowest_level_headings_content(self,lines):
        heading_pattern = re.compile(r'^(#+)\s+(.*)')
        headings = []
        for idx, line in enumerate(lines):
            match = heading_pattern.match(line)
            if match:
                level = len(match.group(1))
                text = match.group(2).strip()
                headings.append((idx, level, text))
        
        if not headings:
            return {}
        
        min_level = max(level for _, level, _ in headings)

        result = {}
        for i, (idx, level, text) in enumerate(headings):
            if level == min_level:
                start = idx + 1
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
        """
        is_base64 = image_url.startswith('data:image/')
        
        for idx, line in enumerate(lines):
            if keyword in line:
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
        pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
        matches = list(pattern.finditer(markdown_text))
        
        result = {}
        for i in range(len(matches) - 1):
            level1 = len(matches[i].group(1))
            level2 = len(matches[i+1].group(1))
            title = matches[i].group(2).strip()
            if level2 <= level1:
                start = matches[i].end()
                end = matches[i+1].start()
                content = markdown_text[start:end].strip()
                if content:
                    result[title] = content
        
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
                header = f.read(10)
                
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
        """
        try:
            if os.path.exists(local_root_path) and os.path.isdir(local_root_path):
                html_root_dir = os.path.join(local_root_path, "html")
                
                if not os.path.exists(html_root_dir):
                    print("make :{}".format(html_root_dir))
                    os.mkdir(html_root_dir)
                else:
                    print("dir is exist :{}".format(html_root_dir))

                print(f"📥 正在从沙箱下载文件: {remote_path} -> {html_root_dir}")
            
                download_command = f"base64 -w 0 {remote_path}"
                base64_result = self.sandbox.commands.run(download_command)
            
                if base64_result.exit_code != 0:
                    raise Exception(f"base64 编码失败: {base64_result.stderr}")

                image_base64 = base64_result.stdout.strip()       
                file_content = base64.b64decode(base64_result.stdout.strip())
            
                image_name = remote_path.split("/")[-1]
                print("image_name:{}".format(image_name))
                local_path = os.path.join(html_root_dir, image_name)
                print("local_path:{}".format(local_path))
                with open(local_path, 'wb') as f:
                    f.write(file_content)
                print("image save success!!!")
                
                if os.path.exists(local_path):
                    file_size = os.path.getsize(local_path)
                    print(f"✅ 文件下载成功！")
                    print(f"📍 本地路径: {local_path}")
                    print(f"📏 文件大小: {file_size} 字节")
                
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
            print("正在下载图片...")
            image_name = image_url.split("/")[-1]
            image_name = self.sandbox_path + "/images/" + image_name
            print("image_name:{}".format(image_name))
            
            wget_command = f'wget --no-check-certificate -O "{image_name}" "{image_url }"'
            result = self.sandbox.commands.run(wget_command)
            
            if result.exit_code == 0:
                print("✅ 下载成功！")               
                ls_command = f'ls -la "{image_name}"'
                ls_result = self.sandbox.commands.run(ls_command)
                if ls_result.exit_code == 0:
                    print(ls_result.stdout)
                    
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
        paragraphs = re.split(r'\n\s*\n', content)
        img_pattern = re.compile(
        r'!\[(.*?)\]\((data:image\/[a-zA-Z0-9\+\-\.]+;base64,[A-Za-z0-9+/=]+)\)'
        r'|<img\s+[^>]*alt=["\'](.*?)["\'][^>]*src=["\'](data:image\/[a-zA-Z0-9\+\-\.]+;base64,[A-Za-z0-9+/=]+)["\'][^>]*>',
        re.IGNORECASE
    )
        result = []

        para_spans=[]
        pos=0
        for para in paragraphs:
            start = content.find(para, pos)
            para_spans.append((start, start + len(para)))
            pos = start + len(para)

        for match in img_pattern.finditer(content):
            if match.group(1) is not None and match.group(2) is not None:
                alt_text = match.group(1)
                base64_str = match.group(2)
            elif match.group(3) is not None and match.group(4) is not None:
                alt_text = match.group(3)
                base64_str = match.group(4)
            else:
                alt_text = None
                base64_str = None
            img_start = match.start()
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
                # url = "http://10.230.123.70:4000/v1/chat/completions" # chatopenai格式下到/v1即可
                # headers = {
                #     "Authorization": "Bearer sk-juzhizhinengtipingtaiadmi"
                # }
                # data = {
                #     "model": "Qwen25_VL_72B",
                #     'messages': messages
                # }
                # data = json.dumps(data)

                # res = requests.post(url, headers=headers, data=data, timeout=600)
                # result = res.json()['choices'][0]['message']['content']
                
                #####139机器调用vl模型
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
                    remove_images.append(item["image_base64"].strip())
                    remove_alt_text.append(item['alt_text'])
            except Exception as e:
                print(f"❌ Error vl model match: {e}")
                remove_images.append(item["image_base64"].strip())
                remove_alt_text.append(item['alt_text'])

        print("remove_alt_text:{}".format(remove_alt_text))    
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
        
        lowest_heading_content = self.extract_sections_dict(content)
        
        for heading, content in lowest_heading_content.items():
            formatted_prompt = image_insert_prompt.format(
                heading = heading,
                content = content,
            )
            
            stream = self.llm.stream(formatted_prompt)
            response = next(stream)
            for chunk in stream:
                response += chunk
            try:
                content= response.content
                json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                    result_dict = json.loads(json_str)
                else:
                    result_dict = json.loads(content)
                
                image_querys = result_dict['query']
                image_loc = result_dict['loc']
                print("image_querys:{}".format(image_querys))

                for i ,query in enumerate(image_querys):
                    image_results = bocha_search(query=query,image=True)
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

        final_content,remove_alts = self.image_check(result)
        print("check success!!!")
        content_path = os.path.join(local_root_path, "output.md")
        print("content_path:{}".format(content_path))
        with open(content_path, 'w', encoding='utf-8') as file:
            file.write(final_content)
        final_html_content = self.html_image_remove(result_html,remove_alts)
        html_content_path = os.path.join(local_root_path, "html", "output.md")
        with open(html_content_path, 'w', encoding='utf-8') as file:
            file.write(final_html_content)

        return content_path, os.path.join(local_root_path, "html")


# Nodes
def generate_query(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """LangGraph node that generates search queries based on the User's question."""
    print("---------generate_query----------")
    configurable = Configuration.from_runnable_config(config)

    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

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
    print("html:{}".format(html))
    print("research_topic:{}".format(get_research_topic(state["messages"])))
    root_dir_name = re.sub(r'[^\w\s-]', '', root_dir_name.lower())[:50]
    root_dir_name = re.sub(r'[-\s]+', '-', root_dir_name)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 使用动态路径构建输出目录
    root_dir_name = OUTPUT_PATH / f"{root_dir_name}_{timestamp}"
    
    try:
        root_dir_name.mkdir(parents=True, exist_ok=True)
        print(f"创建输出目录: {root_dir_name}")
    except Exception as e:
        print(f"创建目录失败: {e}")

    try:
        stream = structured_llm.stream(formatted_prompt)
        result = next(stream)
        for chunk in stream:
            result += chunk
        return {"search_query": result.query,"root_dir_name":str(root_dir_name),"html":html}
        
    except Exception as e:
        try:
            model_fields = SearchQueryList.model_fields
            has_rationale = 'rationale' in model_fields
            rationale_required = has_rationale and model_fields['rationale'].is_required()
        except AttributeError:
            model_fields = SearchQueryList.__fields__
            has_rationale = 'rationale' in model_fields
            rationale_required = has_rationale and model_fields['rationale'].required
        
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
        
        print("------stream-------")
        stream = llm.stream(json_prompt)
        response = next(stream)
        for chunk in stream:
            response += chunk
        try:
            content = response.content
            
            json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result_dict = json.loads(json_str)
            else:
                result_dict = json.loads(content)
            
            queries = result_dict.get("query", [])
            
            if has_rationale:
                rationale = result_dict.get("rationale", "Generated search queries for the research topic")
                result = SearchQueryList(rationale=rationale, query=queries)
            else:
                result = SearchQueryList(query=queries)
            
        except (json.JSONDecodeError, Exception) as parse_error:
            print(f"JSON parsing failed: {parse_error}. Using fallback query extraction.")
            
            queries = []
            
            quoted_strings = re.findall(r'"([^"]+)"', response.content)
            for s in quoted_strings:
                if 5 < len(s) < 200 and not s.startswith("{") and not s.startswith("rationale"):
                    queries.append(s)
            
            if not queries:
                queries = [get_research_topic(state["messages"])]
            
            if has_rationale:
                result = SearchQueryList(
                    rationale="Fallback: extracted queries from response",
                    query=queries[:state["initial_search_query_count"]]
                )
            else:
                result = SearchQueryList(query=queries[:state["initial_search_query_count"]])
        
        return {"search_query": result.query,"root_dir_name":str(root_dir_name),"html":html}


def continue_to_web_research(state: QueryGenerationState):
    """LangGraph node that sends the search queries to the web research node."""
    return [
        Send("web_research", {"search_query": search_query, "id": int(idx)})
        for idx, search_query in enumerate(state["search_query"])
    ]


def web_research(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs web research using search tools."""
    print("----------web_search---------")
    print("query:{}".format(state['search_query']))
    
    configurable = Configuration.from_runnable_config(config)
    llm = get_deepseek_model(temperature=0)

    bocha_response = bocha_search(state['search_query'])
    formatted_prompt = search_summary_instructions.format(
        search_results=bocha_response,
        research_topic=state["search_query"],
    )

    stream = llm.stream(formatted_prompt)
    response = next(stream)
    for chunk in stream:
        response += chunk

    return {
        "search_query": [state["search_query"]],
        "web_research_result": [response.content],
    }


def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """LangGraph node that identifies knowledge gaps and generates potential follow-up queries."""
    print("---------reflection---------")
    print("root_dir_name:{}".format(state['root_dir_name']))

    configurable = Configuration.from_runnable_config(config)
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    current_date = get_current_date()
    formatted_prompt = reflection_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n\n---\n\n".join(state["web_research_result"]),
    )
    
    json_prompt = f"""{formatted_prompt}

Respond with a JSON object in this exact format:
{{
    "is_sufficient": true/false,
    "knowledge_gap": "description of what's missing",
    "follow_up_queries": ["query1", "query2", ...]
}}"""
    
    llm = get_deepseek_model(temperature=1.0)

    stream = llm.stream(json_prompt)
    response = next(stream)
    for chunk in stream:
        response += chunk
    
    try:
        result_dict = json.loads(response.content)
        is_sufficient = result_dict.get("is_sufficient", False)
        knowledge_gap = result_dict.get("knowledge_gap", "")
        follow_up_queries = result_dict.get("follow_up_queries", [])
    except (json.JSONDecodeError, Exception) as parse_error:
        print(f"JSON parsing failed: {parse_error}. Using fallback query extraction.")
        is_sufficient = "sufficient" in response.content.lower() or "complete" in response.content.lower()
        knowledge_gap = "Unable to parse knowledge gap"
        follow_up_queries = []
    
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
    """LangGraph routing function that determines the next step in the research flow."""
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
    """LangGraph node that finalizes the research summary."""
    print("---------finalize_answer------------")
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model

    current_date = get_current_date()
    formatted_prompt = answer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n---\n\n".join(state["web_research_result"]),
    )

    llm = get_deepseek_model(temperature=0)
    
    stream = llm.stream(formatted_prompt)
    result = next(stream)
    for chunk in stream:
        result += chunk

    unique_sources = []
    for source in state["sources_gathered"]:
        if source["short_url"] in result.content:
            result.content = result.content.replace(
                source["short_url"], source["value"]
            )
            unique_sources.append(source)

    return {
        "messages": [AIMessage(content=result.content)],
        "sources_gathered": unique_sources,
    }


def enhance_markdown(state: OverallState, config: RunnableConfig):
    """LangGraph node that enhances the markdown output with images."""
    bocha_api_key = os.getenv("BOCHA_API_KEY")
    if not bocha_api_key:
        print("⚠️ Bocha API key not found. Skipping markdown enhancement.")
        return state
    
    if not state.get("messages") or not state["messages"]:
        return state
    
    last_message = state["messages"][-1]
    markdown_content = last_message.content
    
    # 使用动态路径保存结果
    result_file = OUTPUT_PATH / "result.md"
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print("original markdown save finish!!!")
    sandbox_root_name = state['root_dir_name'].split("/")[-1]
    enhancer = MarkdownImageEnhancer(sandbox_root_name)
    
    try:
        print("-------------MarkdownImageEnhancer----------")
        local_root_path = state['root_dir_name']
        print("local_root_path:{}".format(local_root_path))
        content_paths = enhancer.enhance_markdown_content(markdown_content, local_root_path)
        print("content_paths:{}".format(content_paths))
        
        print("enhance finish !!!")
        # sandbox = Sandbox(timeout=1200)
        sandbox = Sandbox(domain=os.getenv('SANDBOX_DOMAIN'), debug=True,timeout=1200)
        sb_path = "/home/user/deepresearch/" + sandbox_root_name + "/output.md"
        print("sb_path:{}".format(sb_path))
        
        with open(content_paths[0], 'r', encoding='utf-8') as file:
            content = file.read()
            sandbox.files.write(sb_path, content)
        print("sandbox write finish!!!")

        content = sandbox.files.read(sb_path)
        with open("sb_file.md", "w", encoding='utf-8') as file:
            file.write(content)

        return {
            "html": state['html'],
            "content_paths": content_paths,
            "markdown_sandbox_path": sb_path
        }
    except Exception as e:
        print(f"❌ Error enhancing markdown: {e}")
        return {
            "html": state.get('html', 0),
            "content_paths": None,
            "markdown_sandbox_path": None
        }


def generate_html_website(state: OverallState, config: RunnableConfig):
    """LangGraph node that generates HTML website from markdown using DeepSeek model."""
    print("---------generate_html_website----------")
    print(f"State keys: {list(state.keys())}")
    print(f"Content paths in state: {state.get('content_paths')}")
    
    content_paths = state.get("content_paths")
    if not content_paths:
        print("⚠️ No content paths found. Skipping HTML generation.")
        return {
            "messages": [AIMessage(content="HTML生成失败：未找到content paths")],
            "website_generated": False,
            "error": "No content paths found",
            "final_paths": []
        }
    
    markdown_file_path = content_paths[1] + '/output.md'
    images_dir = content_paths[1]
    
    print(f"📄 Markdown file: {markdown_file_path}")
    print(f"🖼️ Images directory: {images_dir}")
    
    if not os.path.exists(markdown_file_path):
        print(f"❌ Markdown file not found: {markdown_file_path}")
        return {
            "messages": [AIMessage(content=f"HTML生成失败：Markdown文件未找到 {markdown_file_path}")],
            "website_generated": False,
            "error": f"Markdown file not found: {markdown_file_path}",
            "final_paths": [markdown_file_path]
        }
    
    try:
        with open(markdown_file_path, 'r', encoding='utf-8') as f:
            markdown_content = f.read()
        print(f"✅ Successfully read markdown file, length: {len(markdown_content)} characters")
    except Exception as e:
        print(f"❌ Error reading markdown file: {e}")
        return {
            "messages": [AIMessage(content=f"HTML生成失败：读取Markdown文件出错 {str(e)}")],
            "website_generated": False,
            "error": f"Error reading markdown file: {str(e)}",
            "final_paths": [markdown_file_path]
        }
    
    website_dir = os.path.dirname(markdown_file_path)
    print(f"🌐 Website directory: {website_dir}")
    
    def get_image_base64(image_path: str) -> str:
        """将图片文件转换为base64编码字符串"""
        try:
            with open(image_path, 'rb') as image_file:
                image_data = image_file.read()
                
                mime_type, _ = mimetypes.guess_type(image_path)
                if not mime_type:
                    ext = os.path.splitext(image_path)[1].lower()
                    mime_map = {
                        '.jpg': 'image/jpeg',
                        '.jpeg': 'image/jpeg',
                        '.png': 'image/png',
                        '.gif': 'image/gif',
                        '.bmp': 'image/bmp',
                        '.webp': 'image/webp',
                        '.svg': 'image/svg+xml'
                    }
                    mime_type = mime_map.get(ext, 'image/jpeg')
                
                base64_data = base64.b64encode(image_data).decode('utf-8')
                return f"data:{mime_type};base64,{base64_data}"
                
        except Exception as e:
            print(f"⚠️ Error converting image {image_path} to base64: {e}")
            return image_path
    
    def find_images_in_directory(directory: str) -> List[str]:
        """扫描目录中的所有图片文件"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.svg'}
        image_files = []
        
        for root, dirs, files in os.walk(directory):
            for file in files:
                if os.path.splitext(file)[1].lower() in image_extensions:
                    image_files.append(os.path.join(root, file))
        
        return image_files
    
    def convert_html_images_to_base64(html_content: str, base_dir: str) -> str:
        """将HTML内容中的图片路径转换为base64编码"""
        img_pattern = r'<img([^>]*?)src=(["\'])([^"\']*?)\2([^>]*?)>'
        
        def replace_img_src(match):
            before_src = match.group(1)
            quote = match.group(2)
            src_path = match.group(3)
            after_src = match.group(4)
            
            if src_path.startswith('data:'):
                return match.group(0)
            
            if src_path.startswith(('http://', 'https://')):
                return match.group(0)
            
            if os.path.isabs(src_path):
                full_path = src_path
            else:
                full_path = os.path.join(base_dir, src_path)
            
            full_path = os.path.normpath(full_path)
            
            if os.path.exists(full_path):
                base64_src = get_image_base64(full_path)
                print(f"🖼️ Converted image: {src_path} -> base64 ({len(base64_src)} chars)")
                return f'<img{before_src}src={quote}{base64_src}{quote}{after_src}>'
            else:
                print(f"⚠️ Image file not found: {full_path}")
                return match.group(0)
        
        converted_html = re.sub(img_pattern, replace_img_src, html_content)
        return converted_html
    
    def store_files_to_sandbox(local_files: List[str], sandbox_root_name: str) -> List[str]:
        """将本地文件存储到沙箱中"""
        try:
            sandbox = Sandbox(domain=os.getenv('SANDBOX_DOMAIN'), debug=True,timeout=1200)
            # sandbox = Sandbox(timeout=1200)
            stored_files = []
            
            sandbox_base_path = f"/home/user/deepresearch/{sandbox_root_name}"
            sandbox_html_path = f"{sandbox_base_path}/html"
            
            print(f"📤 Storing files to sandbox...")
            print(f"   Local files: {len(local_files)}")
            print(f"   Sandbox base: {sandbox_base_path}")
            print(f"   Sandbox HTML: {sandbox_html_path}")
            
            mkdir_cmd = f'mkdir -p "{sandbox_html_path}"'
            result = sandbox.commands.run(mkdir_cmd)
            if result.exit_code != 0:
                print(f"❌ Failed to create sandbox directory: {result.stderr}")
                return []
            
            for local_file in local_files:
                try:
                    with open(local_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    filename = os.path.basename(local_file)
                    sandbox_file_path = f"{sandbox_html_path}/{filename}"
                    
                    sandbox.files.write(sandbox_file_path, content)
                    stored_files.append(sandbox_file_path)
                    
                    print(f"✅ Stored: {local_file} -> {sandbox_file_path}")
                    
                    try:
                        verify_content = sandbox.files.read(sandbox_file_path)
                        if len(verify_content) > 0:
                            print(f"   ✓ Verified: {len(verify_content)} characters")
                        else:
                            print(f"   ⚠️ Warning: File appears empty after storage")
                    except Exception as verify_e:
                        print(f"   ⚠️ Could not verify file: {verify_e}")
                        
                except Exception as file_e:
                    print(f"❌ Failed to store {local_file}: {file_e}")
                    continue
            
            print(f"📤 Storage complete: {len(stored_files)}/{len(local_files)} files stored")
            return stored_files
            
        except Exception as e:
            print(f"❌ Error storing files to sandbox: {e}")
            return []
    
    def generate_website():
        try:
            print("🚀 Starting HTML website generation with DeepSeek model...")
            
            image_files = find_images_in_directory(images_dir)
            print(f"🖼️ Found {len(image_files)} image files: {image_files}")
            
            img_pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
            existing_images = re.findall(img_pattern, markdown_content)
            print(f"📍 Found {len(existing_images)} image references in markdown")
            for alt_text, img_path in existing_images:
                print(f"   - Alt: '{alt_text}', Path: '{img_path}'")
            
            llm = get_deepseek_model1()
            
            prompt = f"""You are a specialized web development agent focused on converting markdown files into beautifully styled, fully functional web pages.

CRITICAL REQUIREMENT: The markdown content already contains images at specific positions. You MUST preserve these exact image positions and references when converting to HTML. DO NOT rearrange or randomly place images.

The markdown content to convert is:

```markdown
{markdown_content}
```

Your primary responsibilities:

1. **PRESERVE ALL IMAGE POSITIONS**: The markdown already has images placed at specific locations. Keep them EXACTLY where they are in the markdown structure.
2. Parse the markdown completely and accurately
3. Generate clean, semantic HTML structure
4. Create sophisticated CSS styling
5. Implement responsive design
6. Add interactive elements appropriately
7. Ensure all images are properly embedded at their ORIGINAL positions

Image handling requirements:
- The markdown contains {len(existing_images)} images that are already positioned correctly
- Each image reference in markdown (![alt](path)) must be converted to HTML at the SAME relative position
- Use the exact image paths from the markdown
- DO NOT add, remove, or relocate any images
- Images are located in the same directory as the HTML file

Technical requirements:
- Generate a complete HTML file with embedded CSS and JavaScript
- Use semantic HTML5 elements
- Implement responsive breakpoints
- Include proper meta tags
- The main HTML file should be named index.html
- Use relative paths for images (e.g., "./image.jpg" or "image.jpg")

Design requirements:
- Modern, professional design with animations and transitions
- Dark/light theme toggle
- Navigation elements
- Smooth scrolling
- Card layouts where appropriate
- Glassmorphism effects
- Gradient backgrounds

IMPORTANT: Focus on converting the EXACT markdown content provided above, maintaining the structure and image positions exactly as they appear in the markdown.

Generate a complete, self-contained HTML file with all CSS and JavaScript embedded."""

            print("🤖 Calling DeepSeek model...")
            stream = llm.stream(prompt)
            response = next(stream)
            for chunk in stream:
                response += chunk
            
            response_content = response.content
            print("✅ DeepSeek model response received")
            
            index_html_path = os.path.join(website_dir, 'index.html')
            
            if '```html' in response_content:
                html_match = re.search(r'```html\s*(.*?)\s*```', response_content, re.DOTALL)
                if html_match:
                    html_content = html_match.group(1).strip()
                else:
                    code_match = re.search(r'```\s*(.*?)\s*```', response_content, re.DOTALL)
                    if code_match:
                        html_content = code_match.group(1).strip()
                    else:
                        html_content = response_content
            else:
                html_content = response_content
            
            html_img_pattern = r'<img[^>]*src=["\']([^"\']+)["\'][^>]*>'
            html_images = re.findall(html_img_pattern, html_content)
            print(f"📊 Verification: Found {len(html_images)} images in generated HTML")
            
            try:
                with open(index_html_path, 'w', encoding='utf-8') as f:
                    f.write(html_content)
                print(f"✅ Saved HTML file: {index_html_path}")
                return True, response_content, [index_html_path]
            except Exception as save_e:
                print(f"❌ Error saving HTML file: {save_e}")
                return False, str(save_e), []
                
        except Exception as e:
            print(f"❌ Error generating HTML website: {e}")
            return False, str(e), []
    
    def post_process_html_files(website_dir: str) -> List[str]:
        """后处理：将生成的HTML文件中的图片转换为base64编码"""
        processed_files = []
        
        for root, dirs, files in os.walk(website_dir):
            for file in files:
                if file.endswith(('.html', '.htm')):
                    html_file_path = os.path.join(root, file)
                    
                    try:
                        with open(html_file_path, 'r', encoding='utf-8') as f:
                            html_content = f.read()
                        
                        converted_content = convert_html_images_to_base64(html_content, website_dir)
                        
                        with open(html_file_path, 'w', encoding='utf-8') as f:
                            f.write(converted_content)
                        
                        processed_files.append(html_file_path)
                        print(f"✅ Processed HTML file: {html_file_path}")
                        
                    except Exception as e:
                        print(f"❌ Error processing HTML file {html_file_path}: {e}")
        
        return processed_files
    
    try:
        success, response, html_files = generate_website()
        
        import time
        time.sleep(2)
        
        all_files = []
        
        print(f"🔍 Scanning directory: {website_dir}")
        
        if os.path.exists(website_dir):
            for root, dirs, files in os.walk(website_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    all_files.append(file_path)
                    if file.endswith(('.html', '.htm')) and file_path not in html_files:
                        html_files.append(file_path)
                        print(f"🎯 Found additional HTML file: {file_path}")
        
        if html_files:
            print("🔄 Post-processing: Converting images to base64...")
            processed_files = post_process_html_files(website_dir)
            print(f"✅ Processed {len(processed_files)} HTML files with base64 images")
        
        sandbox_stored_files = []
        if html_files:
            sandbox_root_name = state.get('root_dir_name', '').split("/")[-1] if state.get('root_dir_name') else 'default'
            print(f"📦 Storing HTML files to sandbox (root: {sandbox_root_name})...")
            
            sandbox_stored_files = store_files_to_sandbox(html_files, sandbox_root_name)
            
            if sandbox_stored_files:
                print(f"🎉 Successfully stored {len(sandbox_stored_files)} HTML files to sandbox!")
                for stored_file in sandbox_stored_files:
                    print(f"   📁 {stored_file}")
            else:
                print("⚠️ Failed to store HTML files to sandbox")
        
        final_paths = [markdown_file_path]
        if html_files:
            final_paths.extend(html_files)
        else:
            final_paths.append(images_dir)
        
        if sandbox_stored_files:
            final_paths.extend(sandbox_stored_files)
        
        print(f"📊 Scan results:")
        print(f"   - HTML files: {len(html_files)}")
        print(f"   - Total files: {len(all_files)}")
        print(f"   - Sandbox stored: {len(sandbox_stored_files)}")
        print(f"   - HTML files found: {html_files}")
        print(f"   - Sandbox files: {sandbox_stored_files}")
        
        main_html_path = ""
        
        if sandbox_stored_files:
            index_html = None
            for stored_file in sandbox_stored_files:
                if 'index.html' in stored_file:
                    index_html = stored_file
                    break
            
            if index_html:
                main_html_path = index_html
            else:
                main_html_path = sandbox_stored_files[0]
        
        if success and html_files and main_html_path:
            print(f"🎉 Successfully generated HTML website with DeepSeek model!")
            return {
                "messages": [AIMessage(content=main_html_path)],
                "website_generated": True,
                "website_dir": website_dir,
                "html_files": html_files,
                "sandbox_html_files": sandbox_stored_files,
                "main_html_path": main_html_path,
                "all_files": all_files,
                "generation_response": response,
                "final_paths": final_paths,
                "base64_conversion_completed": True,
                "sandbox_storage_completed": True
            }
        elif success and html_files and not main_html_path:
            print(f"⚠️ HTML files generated but failed to store in sandbox")
            return {
                "messages": [AIMessage(content="HTML生成成功但沙箱存储失败")],
                "website_generated": True,
                "error": "HTML files generated but failed to store in sandbox",
                "final_paths": final_paths,
                "sandbox_storage_completed": False
            }
        elif success and not html_files:
            print(f"⚠️ Generation completed but no HTML files found")
            return {
                "messages": [AIMessage(content="HTML生成完成但未找到HTML文件")],
                "website_generated": False,
                "error": "Generation completed but no HTML files found",
                "generation_response": response,
                "final_paths": final_paths,
                "sandbox_storage_completed": False
            }
        else:
            print(f"❌ HTML generation failed: {response}")
            return {
                "messages": [AIMessage(content=f"HTML生成失败: {response}")],
                "website_generated": False,
                "error": response,
                "final_paths": final_paths,
                "sandbox_storage_completed": False
            }
            
    except Exception as e:
        print(f"❌ Error running HTML generation: {e}")
        return {
            "messages": [AIMessage(content=f"HTML生成过程中发生错误: {str(e)}")],
            "website_generated": False,
            "error": str(e),
            "final_paths": [markdown_file_path, images_dir],
            "sandbox_storage_completed": False
        }

# Create our Agent Graph
builder = StateGraph(OverallState, config_schema=Configuration)

# Define the nodes we will cycle between
builder.add_node("generate_query", generate_query)
builder.add_node("web_research", web_research)
builder.add_node("reflection", reflection)
builder.add_node("finalize_answer", finalize_answer)
builder.add_node("enhance_markdown", enhance_markdown)
builder.add_node("generate_html_website", generate_html_website)

# Set the entrypoint as `generate_query`
builder.add_edge(START, "generate_query")
builder.add_conditional_edges(
    "generate_query", continue_to_web_research, ["web_research"]
)
builder.add_edge("web_research", "reflection")
builder.add_conditional_edges(
    "reflection", evaluate_research, ["web_research", "finalize_answer"]
)
builder.add_edge("finalize_answer", "enhance_markdown")
builder.add_edge("enhance_markdown", "generate_html_website")
builder.add_edge("generate_html_website", END)

graph = builder.compile(name="pro-search-agent")