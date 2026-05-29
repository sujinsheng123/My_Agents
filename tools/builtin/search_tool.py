import json
import re
import urllib.request
import urllib.error
from tools.base import Tool
import core.config as cfg


def _sanitize(text: str) -> str:
    """移除不可见控制字符（保留常见空白），避免终端编码报错。"""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏  ﻿]", "", text)


class SearchTool(Tool):
    """博查搜索工具 — 调用博查 Web Search API 进行互联网搜索。"""

    name = "search"
    description = (
        "互联网搜索工具，基于博查搜索引擎。可以搜索最新资讯、网页、新闻等。"
        "适合查找实时信息、事实核查、获取最新资料。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词或问题",
            },
            "count": {
                "type": "integer",
                "description": "返回结果数量，默认 10，最大 20",
            },
            "freshness": {
                "type": "string",
                "enum": ["noLimit", "oneDay", "oneWeek", "oneMonth", "oneYear"],
                "description": "时间范围：noLimit=不限, oneDay=一天内, oneWeek=一周内, oneMonth=一月内, oneYear=一年内",
            },
        },
        "required": ["query"],
    }

    def __init__(self):
        if not cfg.BOCHA_API_KEY:
            raise ValueError("BOCHA_API_KEY 未配置，请在 .env 中设置")

    def execute(self, **kwargs) -> str:
        query = kwargs.get("query", "")
        if not query.strip():
            return "搜索关键词不能为空。"

        count = min(kwargs.get("count", 10), 20)
        freshness = kwargs.get("freshness", "noLimit")

        body = json.dumps({
            "query": query,
            "count": count,
            "freshness": freshness,
        }).encode("utf-8")

        req = urllib.request.Request(
            url=cfg.BOCHA_BASE_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {cfg.BOCHA_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            return f"搜索请求失败: HTTP {e.code} — {body[:300]}"
        except urllib.error.URLError as e:
            return f"搜索请求失败: {e.reason}"
        except Exception as e:
            return f"搜索异常: {e}"

        return self._format_results(data, query)

    def _format_results(self, data: dict, query: str) -> str:
        # 博查 web-search 实际响应:
        # {"code": 200, "data": {"webPages": {"totalEstimatedMatches": N, "value": [...]}}}
        # value 中每项: {"name", "url", "snippet", "siteName", "dateLastCrawled"}
        code = data.get("code", -1)
        if code != 200:
            return f"搜索失败 (code={code}): {data.get('msg', '未知错误')}"

        inner = data.get("data", data)
        web_pages = inner.get("webPages", {}) if isinstance(inner, dict) else {}
        results = web_pages.get("value", [])
        if not results:
            return f"未找到与 '{query}' 相关的结果。"

        total = web_pages.get("totalEstimatedMatches", len(results))
        lines = [f"搜索 '{query}' 的结果（约 {total} 条，返回前 {len(results)} 条）:\n"]

        for i, r in enumerate(results, 1):
            title = _sanitize(r.get("name") or r.get("title", "无标题"))
            url = r.get("url", "")
            snippet = _sanitize(r.get("snippet", ""))
            site = _sanitize(r.get("siteName", ""))
            if len(snippet) > 250:
                snippet = snippet[:250] + "..."
            lines.append(f"{i}. {title}")
            if url:
                lines.append(f"   URL: {url}")
            if site:
                lines.append(f"   来源: {site}")
            lines.append(f"   {snippet}")
            lines.append("")

        return "\n".join(lines)
