# 知析 · AI 数据管道

一个基于 Streamlit 的 RAG 数据管道演示应用，适合部署到 **Streamlit Community Cloud**。

## 功能

- **数据概览**：20 篇机器之心 / 机器之心 SOTA模型文章、85 个 RAG 分块、质量评分 100/100。
- **文章浏览**：按分类、来源、标题关键词筛选；查看 Crawl4AI 清洗后的 Markdown 正文。
- **RAG 检索**：纯 Python BM25 检索 + 可解释的证据摘要，不依赖本地 Ollama 或外部 API。
- **质量报告**：展示 `quality_report.txt`，可下载 TXT / XLSX 报告。

## 本地运行

```powershell
cd "C:\Users\lh1212\Downloads\Documents\deepseek-harness\default-workspace\streamlit-demo"
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

## 部署到 Streamlit Community Cloud

1. 把本目录推送到 GitHub 仓库（`app.py`、`requirements.txt` 在仓库根目录）。
2. 打开 <https://share.streamlit.io>，使用 GitHub 账号登录。
3. 点击 **Create app** → **Deploy a public app from GitHub**。
4. 填写：
   - Repository：`<GitHub用户名>/<仓库名>`
   - Branch：`main`
   - Main file path：`app.py`
   - App URL：可自定义子域名，例如 `zhixi-rag-demo`
5. 在 **Advanced settings** 选择 Python 3.12（或 Cloud 当前支持的版本）。
6. 点击 **Deploy**，等待 1–3 分钟，最终地址形如：

```text
https://<自定义子域名>.streamlit.app
```

后续只需 `git push` 到 `main` 分支，Streamlit Community Cloud 会自动重新部署。

## 文件结构

```text
streamlit-demo/
├─ app.py                    # Streamlit 入口
├─ requirements.txt          # Cloud 安装依赖
├─ .streamlit/config.toml    # 页面主题
├─ data/
│  ├─ documents.jsonl        # 20 篇结构化元数据
│  ├─ chunks.jsonl           # 85 个 BM25 分块
│  ├─ quality_summary.json
│  ├─ quality_report.txt
│  └─ quality_report.xlsx
└─ markdown/                 # 20 篇清洗后的正文
```

## 说明

本应用只读取仓库内的静态数据，不在云端执行爬取，也不运行 Ollama；因此部署后不需要任何 API Key，访问速度稳定。数据仅用于课程学习。
