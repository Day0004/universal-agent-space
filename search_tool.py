import re
import html
import logging
from typing import List, Dict, Any, Optional
import httpx

logger = logging.getLogger("UniversalAgent.Search")


async def search_web(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """
    Search the web using high-reliability RSS endpoints (Google News & Bing).
    Requires zero external API keys and functions seamlessly on cloud containers.
    """
    clean_query = query.strip()
    if not clean_query:
        return []

    results: List[Dict[str, str]] = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    }

    # 1. Try Google News RSS (Excellent for updates, games, tech news)
    try:
        url_news = f"https://news.google.com/rss/search?q={httpx.URL('', params={'q': clean_query}).query.decode('utf-8')}&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
        async with httpx.AsyncClient(timeout=8.0, headers=headers) as client:
            resp = await client.get(url_news)
            if resp.status_code == 200:
                xml_text = resp.text
                items = re.findall(r"<item>[\s\S]*?<title>(.*?)</title>[\s\S]*?<pubDate>(.*?)</pubDate>[\s\S]*?</item>", xml_text)
                for title, pubdate in items[:max_results]:
                    clean_title = html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
                    if clean_title:
                        results.append({
                            "title": clean_title,
                            "snippet": f"发布时间: {pubdate.strip()}",
                            "source": "Google News",
                        })
    except Exception as e:
        logger.warning("Google News search notice: %s", e)

    # 2. Try Bing RSS as complement if fewer than max_results
    if len(results) < max_results:
        try:
            url_bing = f"https://www.bing.com/search?q={httpx.URL('', params={'q': clean_query}).query.decode('utf-8')}&format=rss"
            async with httpx.AsyncClient(timeout=8.0, headers=headers) as client:
                resp = await client.get(url_bing)
                if resp.status_code == 200:
                    xml_text = resp.text
                    items = re.findall(r"<item>[\s\S]*?<title>(.*?)</title>[\s\S]*?<description>(.*?)</description>[\s\S]*?</item>", xml_text)
                    for title, desc in items:
                        if len(results) >= max_results:
                            break
                        clean_title = html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
                        clean_desc = html.unescape(re.sub(r"<[^>]+>", "", desc)).strip()
                        if clean_title and not any(r["title"] == clean_title for r in results):
                            results.append({
                                "title": clean_title,
                                "snippet": clean_desc[:200],
                                "source": "Bing",
                            })
        except Exception as e:
            logger.warning("Bing RSS search notice: %s", e)

    return results


async def format_search_context(query: str, max_results: int = 5) -> str:
    """Format web search results into a clean text block for LLM synthesis."""
    items = await search_web(query, max_results=max_results)
    if not items:
        return f"【网络检索关键词：{query}】\n未检索到近期的即时网络资讯，请基于已知通用知识进行回答与分析。"

    lines = [f"【最新网络实时检索结果（关键词：{query}）】："]
    for idx, item in enumerate(items):
        lines.append(f"{idx + 1}. 《{item['title']}》\n   摘要: {item['snippet']}")
    lines.append("（请基于上述最新客观检索结果，用你的角色性格与口吻为主人进行提炼、分析与汇报。）")
    return "\n".join(lines)
