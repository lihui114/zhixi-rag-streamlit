"""知析 · AI 数据管道 Web 应用（Streamlit Community Cloud 版）.

功能：
1. 数据概览：20 篇机器之心文章 / 85 个 RAG 分块 / 质量评分
2. 文章浏览：按分类、来源筛选，查看 Markdown 正文
3. RAG 检索：BM25 检索 + 证据摘要（无需云端 LLM / API Key）
4. 质量报告：查看并下载数据质量报告

本应用只读取仓库中预先生成的数据，不联网抓取，也不依赖本地 Ollama。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DOCUMENTS_PATH = DATA_DIR / "documents.jsonl"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
QUALITY_PATH = DATA_DIR / "quality_summary.json"
QUALITY_TXT = DATA_DIR / "quality_report.txt"
QUALITY_XLSX = DATA_DIR / "quality_report.xlsx"

st.set_page_config(
    page_title="知析 · AI 数据管道",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
    .stApp { background: #f3f7f5; }
    [data-testid="stSidebar"] { background: #10251f; }
    [data-testid="stSidebar"] * { color: #dcebe5; }
    [data-testid="stSidebar"] .stRadio label { color: #dcebe5 !important; }
    .hero {
        background: linear-gradient(120deg, #10251f 0%, #163c31 100%);
        border-radius: 20px;
        padding: 28px 32px;
        color: #ffffff;
        margin-bottom: 18px;
    }
    .hero h1 { color: #ffffff; font-size: 2rem; margin: 0 0 8px 0; }
    .hero p { color: #b8d3c8; margin: 0; font-size: 1.02rem; }
    .badge {
        display: inline-block; background: rgba(53,201,156,.16); color: #7fe6c6;
        padding: 4px 12px; border-radius: 999px; font-size: .75rem;
        letter-spacing: .08em; margin-bottom: 12px;
    }
    .card {
        background: #ffffff; border: 1px solid #e1ebe7; border-radius: 16px;
        padding: 16px 18px; margin-bottom: 12px;
    }
    .evidence {
        background: #f8fbfa; border: 1px solid #dbeae3; border-left: 4px solid #0f9d76;
        border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
    }
    .evidence .meta { color: #6c7f78; font-size: .82rem; }
    .evidence .title { color: #17382e; font-weight: 700; font-size: 1rem; }
    .muted { color: #6c7f78; }
    .answer {
        background: #eef9f4; border: 1px solid #cfe9dd; border-radius: 12px;
        padding: 14px 16px; color: #1f4b3e;
    }
    footer { visibility: hidden; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@st.cache_data(show_spinner=False)
def load_quality() -> dict:
    if QUALITY_PATH.exists():
        return json.loads(QUALITY_PATH.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# BM25 retrieval (pure Python, no LLM / no API key)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "我", "你", "他", "她", "它", "这", "那",
    "一个", "一种", "以及", "及", "与", "或", "并且", "但是", "因为", "所以", "对于",
    "通过", "进行", "可以", "可能", "已经", "正在", "目前", "近日", "今天", "表示",
    "认为", "介绍", "相关", "方面", "问题", "情况", "其中", "同时", "此外", "根据",
    "最近", "近期", "哪些", "什么", "如何", "进展", "动态", "报道", "一下",
}
QUERY_EXPANSIONS = {
    "智能体": ["Agent", "MCP", "工作流"],
    "工具": ["Agent", "智能体", "MCP", "编程", "工作流", "爬虫"],
    "数据采集": ["爬虫", "采集", "数据", "工作流"],
    "编程": ["代码", "Agent", "助手", "工作流"],
    "基础设施": ["算力", "推理", "芯片", "集群", "KV"],
    "算力": ["推理", "芯片", "集群", "GPU"],
    "多模态": ["视频", "图像", "语音", "生成"],
    "视频": ["多模态", "图像", "生成"],
    "具身": ["机器人", "导航", "操作"],
    "机器人": ["具身", "导航", "操作"],
}

try:
    import jieba

    jieba.setLogLevel(20)
except Exception:  # noqa: BLE001
    jieba = None


@st.cache_data(show_spinner=False)
def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = jieba.lcut(text) if jieba is not None else re.findall(r"[\u4e00-\u9fff]{2,4}|[a-z][a-z0-9.+-]{1,20}|\d+", text)
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    result = []
    for token in tokens:
        token = token.strip().lower()
        if len(token) < 2 or token in STOPWORDS:
            continue
        if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", token):
            result.append(token)
    return result


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(f"{row['title']} {row['title']} {row['text']}") for row in chunks]
        self.title_tokens = [set(tokenize(row["title"])) for row in chunks]
        self.freqs = [Counter(tokens) for tokens in self.docs]
        self.lengths = [len(tokens) for tokens in self.docs]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        df: Counter = Counter()
        for freq in self.freqs:
            df.update(freq.keys())
        n = len(self.docs)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_tokens = tokenize(query)
        for key, extra in QUERY_EXPANSIONS.items():
            if key in query:
                query_tokens.extend(tokenize(" ".join(extra)))
        query_tokens = list(dict.fromkeys(query_tokens))
        scores: list[tuple[float, int]] = []
        for index, freq in enumerate(self.freqs):
            score = 0.0
            length = self.lengths[index]
            for token in query_tokens:
                tf = freq.get(token, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * length / max(1, self.avgdl))
                score += self.idf.get(token, 0.0) * tf * (self.k1 + 1) / denom
            for token in set(query_tokens) & self.title_tokens[index]:
                score += 2.2 * self.idf.get(token, 0.0)
            if score > 0:
                scores.append((score, index))
        scores.sort(reverse=True)
        results = []
        for score, index in scores[:top_k]:
            row = dict(self.chunks[index])
            row["score"] = round(score, 2)
            results.append(row)
        return results


@st.cache_resource(show_spinner="正在构建检索索引…")
def get_engine() -> BM25:
    return BM25(load_jsonl(str(CHUNKS_PATH)))


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
docs = load_jsonl(str(DOCUMENTS_PATH))
chunks = load_jsonl(str(CHUNKS_PATH))
quality = load_quality()
doc_map = {row["doc_id"]: row for row in docs}
rows_by_category = Counter(row.get("category", "未分类") for row in docs)
rows_by_channel = Counter(row.get("channel", "机器之心") for row in docs)


def extractive_answer(query: str, results: list[dict]) -> str:
    """A transparent, LLM-free answer built from top retrieved chunks."""

    if not results:
        return "没有检索到与问题相关的片段，请尝试更换关键词。"
    lines = [
        "以下内容由 BM25 检索到的原文片段抽取整理（未调用云端大模型）：",
        "",
    ]
    for index, item in enumerate(results[:3], 1):
        snippet = re.sub(r"\s+", " ", item.get("text", ""))[:220]
        lines.append(f"**[{index}] {item.get('title', '')}**  ")
        lines.append(snippet + " …")
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 知析")
    st.caption("AI 数据管道 · RAG 检索实验")
    st.divider()
    page = st.radio(
        "页面导航",
        ["数据概览", "文章浏览", "RAG 检索", "质量报告"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**当前语料**")
    st.write(f"📄 文档：{len(docs)} 篇")
    st.write(f"🧩 分块：{len(chunks)} 个")
    st.caption("机器之心 / 机器之心 SOTA模型")
    st.divider()
    st.caption("离线数据 · 无云端模型依赖")
    st.caption("数据仅用于课程学习")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="badge">LOCAL RAG · STREAMLIT CLOUD</div>
      <h1>面向 RAG 的 AI 数据管道</h1>
      <p>以“AI 爬虫 / 智能体工具动态”为例：20 篇机器之心文章，清洗为 Markdown，
      结构化抽取并用 BM25 做可解释检索。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 数据概览
# ---------------------------------------------------------------------------
if page == "数据概览":
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("文档总数", f"{len(docs)} 篇")
    m2.metric("RAG 分块", f"{len(chunks)} 个")
    m3.metric("质量评分", f"{quality.get('quality_score', 0)} / 100")
    m4.metric("正文均长", f"{quality.get('avg_content_chars', 0):,.0f} 字")

    left, right = st.columns(2)
    with left:
        st.subheader("分类分布")
        chart_df = pd.DataFrame(
            {"分类": list(rows_by_category.keys()), "数量": list(rows_by_category.values())}
        ).set_index("分类")
        st.bar_chart(chart_df)
    with right:
        st.subheader("来源分布")
        source_df = pd.DataFrame(
            {"来源": list(rows_by_channel.keys()), "数量": list(rows_by_channel.values())}
        ).set_index("来源")
        st.bar_chart(source_df)

    st.subheader("最新文章")
    latest = sorted(docs, key=lambda row: row.get("date", ""), reverse=True)
    preview = pd.DataFrame(
        [
            {
                "日期": row.get("date", ""),
                "分类": row.get("category", ""),
                "标题": row.get("title", ""),
                "摘要": row.get("function_summary", ""),
            }
            for row in latest[:10]
        ]
    )
    st.dataframe(preview, width="stretch", hide_index=True)

    st.info("数据来源：机器之心 / 机器之心 SOTA模型公开 JSON Feed；正文由 Crawl4AI 清洗，结构化字段由 ScrapeGraphAI + Ollama 抽取。")

# ---------------------------------------------------------------------------
# 文章浏览
# ---------------------------------------------------------------------------
elif page == "文章浏览":
    categories = sorted({row.get("category", "") for row in docs})
    channels = sorted({row.get("channel", "") for row in docs})
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        category = st.selectbox("分类", ["全部"] + categories)
    with c2:
        channel = st.selectbox("来源", ["全部"] + channels)
    with c3:
        keyword = st.text_input("标题关键词", placeholder="例如：Agent、视频、机器人…")

    filtered = [
        row
        for row in docs
        if (category == "全部" or row.get("category") == category)
        and (channel == "全部" or row.get("channel") == channel)
        and (not keyword or keyword.lower() in (row.get("title", "") + row.get("function_summary", "")).lower())
    ]
    st.caption(f"共 {len(filtered)} 篇匹配")
    if not filtered:
        st.warning("没有匹配的文章，试试清除筛选条件。")
    else:
        options = {f"{row['date']} · {row['title'][:58]}": row for row in filtered}
        chosen_label = st.selectbox("选择文章", list(options.keys()))
        doc = options[chosen_label]
        st.subheader(doc["title"])
        st.caption(f"{doc['date']} · {doc['source']} · {doc['channel']} · {doc['category']}")
        st.write(doc.get("function_summary", ""))
        tags = " ".join(f"`{kw}`" for kw in doc.get("keywords", []))
        if tags:
            st.markdown(tags)
        markdown_path = ROOT / doc.get("markdown_file", "")
        if markdown_path.exists():
            body = markdown_path.read_text(encoding="utf-8")
            if body.startswith("---\n") and "\n---\n" in body:
                body = body.split("\n---\n", 1)[1]
            with st.expander("查看 Markdown 正文", expanded=True):
                st.markdown(body)
            st.download_button(
                "下载这篇 Markdown",
                data=body,
                file_name=f"{doc['doc_id']}.md",
                mime="text/markdown",
            )
        else:
            st.info("没有找到对应的 Markdown 文件，可显示抽取摘要。")
        st.link_button("打开原文链接", doc["url"])

# ---------------------------------------------------------------------------
# RAG 检索
# ---------------------------------------------------------------------------
elif page == "RAG 检索":
    st.subheader("基于 BM25 的检索增强问答")
    st.caption("检索完全在 Streamlit Cloud 服务器上完成，不依赖本地 Ollama 或外部 API。")

    with st.form("search_form"):
        query = st.text_input(
            "输入问题",
            value="最近有哪些 AI Agent / 智能体相关进展？",
            placeholder="例如：最近有哪些智能体进展？",
        )
        top_k = st.slider("返回片段数量", 3, 8, 5)
        submitted = st.form_submit_button("检索并整理回答")

    if submitted and query.strip():
        engine = get_engine()
        with st.spinner("正在检索语料…"):
            results = engine.search(query, top_k)
        st.markdown("<div class='answer'>" + extractive_answer(query, results).replace("\n", "<br>") + "</div>", unsafe_allow_html=True)
        st.write("")
        st.subheader("检索证据")
        for index, item in enumerate(results, 1):
            snippet = re.sub(r"\s+", " ", item.get("text", ""))[:360]
            st.markdown(
                f"""
                <div class="evidence">
                  <div class="meta">[{index}] {item.get('date', '')} · {item.get('category', '')} · 得分 {item.get('score', 0)} · {item.get('channel', '')}</div>
                  <div class="title">{item.get('title', '')}</div>
                  <div class="muted">{snippet}…</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.link_button("查看原文", item["url"])
        st.caption("提示：这是抽取式回答，不使用大模型编造内容；因此结论只引用检索到的原文片段。")

# ---------------------------------------------------------------------------
# 质量报告
# ---------------------------------------------------------------------------
elif page == "质量报告":
    st.subheader("数据质量报告")
    a, b, c, d = st.columns(4)
    a.metric("必填字段缺失", f"{quality.get('missing_cells', 0)} 个")
    b.metric("重复 URL", f"{quality.get('duplicate_urls', 0)}")
    c.metric("日期可解析", f"{quality.get('date_valid', 0)} / {len(docs)}")
    d.metric("Markdown 可用", f"{quality.get('markdown_ok', 0)} / {len(docs)}")
    st.caption(f"日期范围：{quality.get('date_range', ['—', '—'])[0]} ~ {quality.get('date_range', ['—', '—'])[1]}")

    if QUALITY_TXT.exists():
        st.subheader("quality_report.txt")
        st.code(QUALITY_TXT.read_text(encoding="utf-8"), language="text")
        st.download_button(
            "下载 quality_report.txt",
            data=QUALITY_TXT.read_bytes(),
            file_name="quality_report.txt",
            mime="text/plain",
        )
    if QUALITY_XLSX.exists():
        st.download_button(
            "下载 quality_report.xlsx",
            data=QUALITY_XLSX.read_bytes(),
            file_name="quality_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    st.subheader("文档明细")
    detail = pd.DataFrame(
        [
            {
                "doc_id": row.get("doc_id", ""),
                "日期": row.get("date", ""),
                "分类": row.get("category", ""),
                "标题": row.get("title", ""),
                "摘要": row.get("function_summary", ""),
                "关键词": "、".join(row.get("keywords", [])),
                "来源": row.get("channel", ""),
            }
            for row in docs
        ]
    )
    st.dataframe(detail, width="stretch", hide_index=True)
