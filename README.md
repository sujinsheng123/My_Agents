# SimpleAgents

从零实现的轻量级 AI Agent 框架，**零 Agent 框架依赖**（无 LangChain、CrewAI 等）。

```
启动: uv run simpleagents → 浏览器打开 http://localhost:8091
CLI:  uv run simpleagents-cli
```

## 项目结构

```
SimpleAgents/
├── main.py                        # CLI 入口
├── core/                          # 核心层
│   ├── config.py                  #   从 .env 读取所有配置
│   ├── llm.py                     #   LLM 客户端（OpenAI 协议，支持 DeepSeek / MiMo）
│   ├── message.py                 #   Message 数据类（system/user/assistant/tool）
│   └── agent.py                   #   Agent 抽象基类
├── agents/                        # Agent 实现
│   ├── simple_agent.py            #   SimpleAgent：工具调用 + 记忆 + GSSC + 流式
│   └── react_agent.py             #   ReActAgent：完整 ReAct 循环
├── tools/                         # 工具系统
│   ├── base.py                    #   Tool ABC（name / description / execute / parameters_schema）
│   ├── registry.py                #   ToolRegistry（注册 / OpenAI schema 生成）
│   └── builtin/                   #   5 个内置工具
│       ├── rag_tool.py            #     文档检索：ingest（文件/文本）+ query（检索问答）
│       ├── search_tool.py         #     博查互联网搜索
│       ├── memory_tool.py         #     长期记忆：remember / recall / forget
│       ├── note_tool.py           #     轻量笔记
│       └── terminal_tool.py       #     只读终端（list/read/tree/find）
├── memory/                        # 记忆系统
│   ├── info_unit.py               #   InfoUnit（基本存储单元）+ ScoredUnit（检索结果）
│   ├── embedding.py               #   DashScope 向量化（OpenAI 兼容模式）
│   ├── manager.py                 #   MemoryManager 统一入口
│   ├── rag/                       #   RAG 子系统
│   │   ├── doc_unit.py            #     DocChunk（RAG 独立数据模型）
│   │   ├── document_processor.py  #     滑动窗口分块
│   │   ├── file_loader.py         #     文件加载（txt/md/pdf）
│   │   └── retriever.py           #     Qdrant 检索 + 上下文构建
│   ├── storage/                   #   4 个存储后端
│   │   ├── qdrant_store.py        #     Qdrant 向量数据库
│   │   ├── neo4j_store.py         #     Neo4j 图数据库
│   │   ├── sqlite_store.py        #     SQLite 本地存储（笔记 + KV）
│   │   └── history_store.py       #     用户对话历史持久化
│   └── types/                     #   4 种记忆类型
│       ├── working.py             #     工作记忆（内存）
│       ├── episodic.py            #     情节记忆（Qdrant + Neo4j）
│       ├── semantic.py            #     语义记忆（知识图谱）
│       └── perceptual.py          #     感知记忆（SQLite 日志）
├── context/                       # GSSC 上下文工程管线
│   ├── pipeline.py                #   Gather → Select → Structure → Compress 编排
│   ├── pipeline_item.py           #   PipelineItem（管线基本单位）
│   ├── gather.py                  #   多源汇集（记忆 + RAG + 笔记 + 历史）
│   ├── select.py                  #   综合打分（重要性 + 时间衰减 + 语义相似度）
│   ├── structure.py               #   Markdown 格式化
│   └── compress.py                #   Token 压缩
├── gui/                           # GUI 界面
│   ├── gradio_app.py              #   Gradio Web 界面（主力）
│   ├── textual_app.py             #   Textual 终端界面（备选）
│   ├── server.py                  #   FastAPI + SSE（备选）
│   └── static/                    #   前端资源
├── rag_docs/                      # RAG 文档存放目录
├── data/                          # 本地数据（SQLite、导出文件）
├── .env                           # 环境配置
└── pyproject.toml
```

## 快速开始

### 1. 安装

```bash
# 克隆后安装依赖
uv sync
```

### 2. 配置 .env

```env
# LLM（DeepSeek / MiMo 等 OpenAI 协议服务）
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=sk-xxx
LLM_MODEL_ID=deepseek-v4-pro

# Qdrant 向量数据库
QDRANT_URL=https://xxx.cloud.qdrant.io
QDRANT_API_KEY=xxx

# Neo4j 图数据库
NEO4J_URI=neo4j+s://xxx.databases.neo4j.io
NEO4J_USERNAME=xxx
NEO4J_PASSWORD=xxx

# Embedding（阿里云百炼 DashScope，走 OpenAI 兼容模式）
EMBED_API_KEY=sk-xxx
EMBED_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBED_MODEL_NAME=text-embedding-v3
QDRANT_VECTOR_SIZE=512

# 博查搜索
BOCHA_API_KEY=sk-xxx
BOCHA_BASE_URL=https://api.bocha.cn/v1/web-search
```

### 3. 启动

```bash
# Web GUI（推荐）
uv run simpleagents            # 浏览器打开 http://localhost:8091

# CLI
uv run simpleagents-cli
# 或
uv run python main.py
```

## 核心功能

### 5 个内置工具

| 工具 | 功能 | 存储后端 |
|------|------|---------|
| **RAG** | 文件上传 + 文档检索问答 | Qdrant |
| **Search** | 博查互联网搜索 | 外部 API |
| **Memory** | 长期记忆 remember/recall/forget | Qdrant + Neo4j + SQLite |
| **Note** | 轻量笔记管理 | SQLite |
| **Terminal** | 只读文件浏览 list/read/tree/find | 本地文件系统 |

### 记忆系统

4 种记忆类型，统一以 **InfoUnit** 存储，检索返回 **ScoredUnit**：

| 类型 | 存储 | 检索方式 | 用途 |
|------|------|---------|------|
| Episodic | Qdrant + Neo4j | 语义向量 | 事件、经历 |
| Semantic | Qdrant + Neo4j | 语义向量 | 知识、事实 |
| Working | 内存 | 遍历 | 临时上下文 |
| Perceptual | SQLite | 关键词 | 观测日志 |

**核心机制**：
- `importance`（0.0~1.0）— 重要性评分
- `weight()` — 综合权重 = importance × 时间衰减（7 天半衰）× 访问加成
- `user_name` — 用户隔离，独立存储和检索

### GSSC 上下文工程管线

```
Gather → Select → Structure → Compress
   ↓        ↓         ↓          ↓
汇集多源  综合打分  Markdown   Token截断
(记忆+RAG (重要性+  格式化     (超限裁剪)
+笔记+历史) 语义相关)
```

### 数据模型隔离

```
记忆系统 ← InfoUnit → ScoredUnit
RAG 系统 ← DocChunk
GSSC 管线 ← PipelineItem
笔记系统 ← SQLite Row
```

四种数据模型互不混用。

### 用户隔离

- 左侧输入用户名 + 点「确定」切换
- 切换时自动 LLM 摘要 → SQLite 保存旧用户历史
- 新用户历史自动从 SQLite 恢复
- `system` 用户可导出全部记忆

### 安全设计（TerminalTool）

- 路径沙箱：限制在项目根目录，`../../etc/passwd` 被拒绝
- 完全只读：无 create/write/delete 代码
- 30 秒超时自动终止

## 依赖

```
openai              # LLM + Embedding（OpenAI 协议）
python-dotenv       # .env 配置
qdrant-client       # 向量数据库
neo4j               # 图数据库
pymupdf             # PDF 解析
gradio              # Web GUI
fastapi + uvicorn   # 备选 GUI（server.py）
textual             # 备选终端 GUI
```

## 设计原则

- **零 Agent 框架依赖**：Agent 循环、工具调用、记忆管理全部自行实现
- **类型安全**：InfoUnit / ScoredUnit / PipelineItem / DocChunk 用 dataclass
- **外部服务容错**：Qdrant / Neo4j / DashScope 注册失败不阻塞启动
- **代码精简**：每个文件功能聚焦，不超过 200 行

## 打包与分发

### 开发运行

```bash
uv sync
uv run simpleagents       # Web GUI → http://localhost:8091
uv run simpleagents-cli   # CLI 终端对话
```

### 打包为独立 .exe（发给别人用）

PyInstaller 把代码 + 依赖 + Python 解释器打包成单个可执行文件，对方不需要装任何东西。

```bash
uv sync                                    # 确保 dev 依赖已安装
uv run pyinstaller --onefile --name simpleagents gui/gradio_app.py
# 产物: dist/simpleagents.exe  （150-300MB）
```

对方拿到后：

```
1. 双击 simpleagents.exe
2. 首次启动自动生成 .env 模板，程序退出并提示
3. 用记事本编辑 .env，填入自己的 API 密钥
4. 再次双击运行，浏览器打开即可使用
```

你的 `.env` 不会被打包进 .exe，不用担心 API key 泄露。PyInstaller 只会打包代码和依赖库。首次运行时会自动创建 `.env` 模板文件。

### 参数说明

| 参数 | 作用 |
|------|------|
| `--onefile` | 打包成单个 .exe，方便分发 |
| `--name simpleagents` | 输出文件名 |
| `gui/gradio_app.py` | 入口文件 |

### 想轻一点用 `--onedir`

```bash
uv run pyinstaller --onedir --name simpleagents gui/gradio_app.py
# 产物: dist/simpleagents/  （文件夹，含 simpleagents.exe）
# 比 --onefile 启动更快，但分发需打包整个文件夹
```
