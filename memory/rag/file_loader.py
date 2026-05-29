"""文件加载器 — 支持 txt / md / pdf / py / json / csv 等格式。
仅提供文件名（不含目录分隔符）时，自动从 rag_docs/ 目录查找。
"""

from pathlib import Path
import core.config as cfg

# 纯文本扩展名
TEXT_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv", ".xml", ".html", ".yaml", ".yml", ".log", ".rst"}


def resolve_path(file_path: str) -> Path:
    """解析文件路径。如果是纯文件名则到 rag_docs/ 下查找。"""
    path = Path(file_path)
    # 含目录分隔符或盘符 → 绝对/相对路径，直接用
    if path.is_absolute() or path.parent != Path("."):
        return path
    # 纯文件名 → 到 rag_docs/ 找
    rag_path = cfg.RAG_DOCS_DIR / path
    if rag_path.exists():
        return rag_path
    # rag_docs 下没有，回退当前目录
    if path.exists():
        return path
    # 都不存在时返回 rag_docs 下的路径，让后续抛出清晰的报错
    return rag_path


def load_file(file_path: str) -> tuple[str, str]:
    """读取文件，返回 (内容, 文件名)。PDF 需要 pymupdf。"""
    path = resolve_path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"文件不存在: {file_path}\n"
            f"  已搜索位置: {path}\n"
            f"  提示: 将文件放到 {cfg.RAG_DOCS_DIR} 目录下后只需输入文件名即可"
        )
    if not path.is_file():
        raise IsADirectoryError(f"路径是目录不是文件: {path}")

    suffix = path.suffix.lower()
    filename = path.name

    if suffix in TEXT_EXTENSIONS:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read(), filename

    elif suffix == ".pdf":
        return _load_pdf(str(path)), filename

    else:
        # 未知格式尝试当文本读
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read(), filename


def _load_pdf(file_path: str) -> str:
    try:
        import fitz  # pymupdf
    except ImportError:
        raise ImportError("读取 PDF 需要安装 pymupdf，请运行: uv add pymupdf")
    doc = fitz.open(file_path)
    pages = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text)
    doc.close()
    return "\n\n".join(pages)
