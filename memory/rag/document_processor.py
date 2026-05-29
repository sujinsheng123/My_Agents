def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """滑动窗口分块。按段落优先，超长按字符切。"""
    paragraphs = text.split("\n")
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if len(current) + len(p) <= chunk_size:
            current = (current + " " + p).strip()
        else:
            if current:
                chunks.append(current)
            if len(p) > chunk_size:
                for i in range(0, len(p), chunk_size - overlap):
                    chunks.append(p[i:i + chunk_size])
            else:
                current = p
    if current:
        chunks.append(current)
    return chunks


class DocumentProcessor:
    """文档处理器 — 分块 + 元数据提取。"""

    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def process(self, text: str, source: str = "unknown") -> list[dict]:
        chunks = chunk_text(text, self.chunk_size, self.overlap)
        return [
            {
                "text": chunk,
                "source": source,
                "chunk_index": i,
                "chunk_count": len(chunks),
            }
            for i, chunk in enumerate(chunks)
        ]
