import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"

if not ENV_FILE.exists():
    ENV_FILE.write_text(
        "# LLM 配置（DeepSeek / MiMo 等 OpenAI 协议服务）\n"
        "LLM_BASE_URL=https://api.deepseek.com\n"
        "LLM_API_KEY=sk-xxx\n"
        "LLM_MODEL_ID=deepseek-chat\n\n"
        "# Qdrant 向量数据库\n"
        "QDRANT_URL=http://localhost:6333\n"
        "QDRANT_API_KEY=\n\n"
        "# Neo4j 图数据库\n"
        "NEO4J_URI=bolt://localhost:7687\n"
        "NEO4J_USERNAME=neo4j\n"
        "NEO4J_PASSWORD=neo4j\n\n"
        "# Embedding（阿里云百炼 DashScope，OpenAI 兼容模式）\n"
        "EMBED_API_KEY=sk-xxx\n"
        "EMBED_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1\n"
        "EMBED_MODEL_NAME=text-embedding-v3\n"
        "QDRANT_VECTOR_SIZE=512\n\n"
        "# 博查搜索\n"
        "BOCHA_API_KEY=sk-xxx\n"
        "BOCHA_BASE_URL=https://api.bocha.cn/v1/web-search\n",
        encoding="utf-8",
    )
    print(f"[SimpleAgents] 已生成默认配置文件: {ENV_FILE}")
    print("  请编辑该文件填入你的 API 密钥后重新启动。")
    import sys
    sys.exit(0)

load_dotenv()

# ---------- 项目根目录 + 关键子目录 ----------
ROOT_DIR = Path(__file__).resolve().parent.parent
RAG_DOCS_DIR = ROOT_DIR / "rag_docs"
CONTEXT_DIR = ROOT_DIR / "context"
DATA_DIR = ROOT_DIR / "data"

# ---------- LLM ----------
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "deepseek-chat")

# ---------- Qdrant ----------
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

# ---------- Neo4j ----------
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j")

# ---------- Embedding（百炼 DashScope 兼容模式）----------
DASHSCOPE_API_KEY = os.getenv("EMBED_API_KEY", "")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "text-embedding-v3")
EMBED_DIMENSIONS = int(os.getenv("QDRANT_VECTOR_SIZE", "1024"))

# ---------- 博查搜索 ----------
BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "")
BOCHA_BASE_URL = os.getenv("BOCHA_BASE_URL", "https://api.bocha.cn/v1/web-search")
