from tools.base import Tool
from memory.rag.document_processor import DocumentProcessor
from memory.rag.retriever import Retriever
from memory.rag.file_loader import load_file
from memory.embedding import EmbeddingService
from core.llm import LLM


class RAGTool(Tool):
    """RAG 工具 — 文档摄入（文本 / 文件）+ 检索 + LLM 生成回答。"""

    name = "rag"
    description = (
        "文档知识库工具，两大功能：\n"
        "1. 导入文件 — 当用户说'导入''上传''读取''加载''存入'某个文件时，"
        "用 action='ingest' + file='文件名'。支持 .txt .md .pdf .py .json .csv。\n"
        "2. 检索问答 — 基于已导入的文档内容回答用户问题，用 action='query'。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["ingest", "query"],
                "description": "ingest=导入文件/摄入文档, query=基于文档检索问答",
            },
            "file": {
                "type": "string",
                "description": "要导入的文件名，如 'report.pdf'。用户说导入/上传/读取文件时使用此参数。文件请放在 rag_docs/ 目录下。",
            },
            "text": {
                "type": "string",
                "description": "要摄入的文档文本内容（用户直接粘贴文本时使用，与 file 二选一）",
            },
            "source": {
                "type": "string",
                "description": "文档来源名称（可选，file 模式默认用文件名）",
            },
            "question": {
                "type": "string",
                "description": "要回答的问题（query 时必填）",
            },
            "k": {
                "type": "integer",
                "description": "检索返回的文档块数，默认 5",
            },
        },
        "required": ["action"],
    }

    def __init__(self, embed: EmbeddingService | None = None):
        self.embed = embed or EmbeddingService()
        self.processor = DocumentProcessor()
        self.retriever = Retriever(self.embed)
        self.llm = LLM()

    def execute(self, **kwargs) -> str:
        action = kwargs.get("action", "query")
        if action == "ingest":
            return self._ingest(kwargs)
        elif action == "query":
            return self._query(
                kwargs.get("question", ""),
                kwargs.get("k", 5),
            )
        return f"未知操作: {action}"

    def _ingest(self, args: dict) -> str:
        file_path = args.get("file", "")
        text = args.get("text", "")
        source = args.get("source", "")

        # 文件模式
        if file_path:
            try:
                content, filename = load_file(file_path)
            except FileNotFoundError as e:
                return str(e)
            except ImportError as e:
                return str(e)
            except Exception as e:
                return f"读取文件失败: {e}"
            return self._do_ingest(content, source or filename)

        # 粘贴文本模式
        if not text.strip():
            return "请提供文档内容（text）或文件路径（file），二者至少提供一个。"
        return self._do_ingest(text, source or "manual")

    def _do_ingest(self, text: str, source: str) -> str:
        chunks = self.processor.process(text, source)
        if not chunks:
            return "文档分块后无有效内容。"
        return self.retriever.index(chunks, source)

    def _query(self, question: str, k: int = 5) -> str:
        if not question.strip():
            return "问题不能为空。"
        results = self.retriever.retrieve(question, k=k)
        if not results:
            return "知识库中没有找到相关文档。"
        context = self.retriever.build_context(results)

        resp = self.llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": "你是一个基于文档的问答助手。只根据提供的文档内容回答，不要编造。如果文档中没有相关信息，直接说'文档中未找到相关信息'。",
                },
                {
                    "role": "user",
                    "content": f"文档内容：\n\n{context}\n\n---\n\n问题：{question}\n\n请根据以上文档回答问题。",
                },
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content or ""
