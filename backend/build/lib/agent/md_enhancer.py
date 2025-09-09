#!/usr/bin/env python3
"""
Markdown Image Enhancer
Enhances markdown files by adding relevant images for each subsection using Bocha AI image search.
"""

import os
import re
import json
import requests
import argparse
from typing import List, Dict, Optional, Tuple
from langchain_openai import ChatOpenAI
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# Load environment variables from .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Note: python-dotenv not installed. Using system environment variables only.")

class MarkdownImageEnhancer:
    """Enhances markdown files with images for each numbered subsection from Bocha AI."""

    def __init__(self, bocha_api_key: str, deepseek_api_key: Optional[str] = None):
        self.bocha_api_key = bocha_api_key
        self.deepseek_api_key = deepseek_api_key or os.getenv("DEEPSEEK_API_KEY")
        self.api_url = "https://api.bochaai.com/v1/web-search"

        if self.deepseek_api_key:
            self.llm = ChatOpenAI(
                model="deepseek-chat",
                api_key=self.deepseek_api_key,
                base_url="https://api.deepseek.com",
                temperature=0.3
            )
        else:
            self.llm = None
            print("⚠️  DeepSeek API key not provided. Using heading text directly for searches.")

    def summarize_for_image_search(self, heading: str, content: str) -> str:
        """
        Use DeepSeek to refine an image search query for a subsection.
        Returns heading if LLM unavailable or content empty.
        """
        if not self.llm or not content.strip():
            return heading

        prompt = (
            "基于以下内容，生成一个简短的图片搜索关键词（10个字以内），要具体且视觉化：\n"
            f"标题：{heading}\n内容：{content[:500]}\n\n"
            "要求：1. 提取核心视觉元素（如地点、景点、美食名称）\n"
            "2. 不要包含抽象概念\n3. 直接输出关键词，不要解释\n"
        )
        try:
            response = self.llm.invoke(prompt)
            query = response.content.strip()
            print(f"       🤖 DeepSeek generated for '{heading}': '{query}'")
            return query
        except Exception as e:
            print(f"       ⚠️ DeepSeek error: {e}, using original heading")
            return heading

    def search_images(self, query: str, count: int = 1) -> List[Dict]:
        """
        Search Bocha AI for direct image results; fallback to scraping top pages.
        """
        headers = {
            "Authorization": f"Bearer {self.bocha_api_key}",
            "Content-Type": "application/json"
        }
        final_query = f"搜索图片：{query}"
        payload = {"query": final_query, "freshness": "oneYear", "summary": False, "count": 5}

        print(f"🔎 Bocha API Request: URL={self.api_url}, Query='{final_query}'")
        try:
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=10)
            print(f"   Status Code: {resp.status_code}")
            data = resp.json() if resp.status_code == 200 else {}
        except Exception as e:
            print(f"   ❌ Request error: {e}")
            return []

        images: List[Dict] = []
        # Direct Bocha images
        for img in data.get("data", {}).get("images", {}).get("value", []):
            url = img.get("contentUrl") or img.get("thumbnailUrl")
            if url:
                # images.append({"url": url, "title": img.get("name", "Image"), "source": img.get("hostPageUrl", "")})
                images.append({"url": url, "title": img.get("name", "Image")})
                break

        # Fallback: scrape top 5 pages
        if not images:
            pages = data.get("data", {}).get("webPages", {}).get("value", [])[:5]
            print(f"   ⚠️ No direct images; scraping top {len(pages)} pages...")
            for page in pages:
                try:
                    r = requests.get(page.get("url"), timeout=5)
                    if r.status_code == 200:
                        soup = BeautifulSoup(r.text, "html.parser")
                        for tag in soup.find_all("img"):
                            src = tag.get("src") or tag.get("data-src")
                            if not src:
                                continue
                            img_url = src if src.startswith("http") else urljoin(page.get("url"), src)
                            if img_url.lower().endswith((".jpg", ".jpeg", ".png", ".gif")):
                                images.append({"url": img_url, "title": tag.get("alt", "Image"), "source": page.get("url")})
                                break
                    if images:
                        break
                except Exception:
                    continue

        return images

    def generate_image_markdown(self, images: List[Dict]) -> str:
        """Generate markdown snippet for the first image."""
        if not images:
            return ""
        img = images[0]
        md = f"\n![{img.get('title')}]({img['url']})\n"
        if img.get('source'):
            md += f"*Source: {img['source']}*\n"
        return md

    def enhance_markdown(self, input_file: str, output_file: Optional[str] = None, min_heading_level: int = 2) -> str:
        """Enhance each numbered subsection with images and print their Bocha queries."""
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()

        heading_pattern = re.compile(r'^(#{1,6})\s+')
        subitem_pattern = re.compile(r'^\s*(\d+)\.\s+\*\*(.+?)\*\*')
        insertions: List[Tuple[int, str]] = []

        for idx, line in enumerate(lines):
            m = subitem_pattern.match(line)
            if not m:
                continue
            title = m.group(2)
            # collect detail lines
            details: List[str] = []
            j = idx + 1
            while j < len(lines) and not subitem_pattern.match(lines[j]) and not heading_pattern.match(lines[j]):
                details.append(lines[j].lstrip('- ').strip())
                j += 1
            content = '\n'.join(details).strip()

            # generate and print Bocha query
            query = self.summarize_for_image_search(title, content)
            print(f"🔍 Bocha query for '{title}': 搜索图片：{query}")

            # search and prepare markdown snippet
            imgs = self.search_images(query)
            if imgs:
                snippet = self.generate_image_markdown(imgs)
                insertions.append((j, snippet))

        # apply insertions in reverse order
        for pos, snippet in sorted(insertions, key=lambda x: x[0], reverse=True):
            lines.insert(pos, snippet)

        if not output_file:
            base = os.path.splitext(input_file)[0]
            output_file = f"{base}_with_images.md"

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))

        print(f"\n✅ Enhanced markdown saved to: {output_file}")
        return output_file


def main():
    parser = argparse.ArgumentParser(description="Enhance markdown files with subsection images via Bocha AI")
    parser.add_argument("input_file", help="Path to the input markdown file")
    parser.add_argument("-o", "--output", help="Path to the output file")
    parser.add_argument("-k", "--api-key", help="Bocha AI API key or set BOCHA_API_KEY")
    parser.add_argument("-l", "--min-level", type=int, default=2, help="Minimum heading level to process")
    args = parser.parse_args()

    key = args.api_key or os.getenv("BOCHA_API_KEY")
    if not key:
        print("❌ Error: Bocha AI API key not provided. Use --api-key or set BOCHA_API_KEY.")
        exit(1)

    if not os.path.exists(args.input_file):
        print(f"❌ Error: Input file '{args.input_file}' not found.")
        exit(1)

    enhancer = MarkdownImageEnhancer(key, os.getenv("DEEPSEEK_API_KEY"))
    try:
        out = enhancer.enhance_markdown(args.input_file, args.output, args.min_level)
        print(f"🎉 Done! Enhanced file at: {out}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        exit(1)

if __name__ == "__main__":
    main()
