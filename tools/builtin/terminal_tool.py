"""TerminalTool — 只读文件系统访问。沙箱限制在项目根目录，禁止写操作，30s 超时。"""

import os
import re
import time
import fnmatch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from tools.base import Tool
import core.config as cfg

# 安全边界
_SANDBOX_ROOT = cfg.ROOT_DIR.resolve()
# 输出限制
_MAX_OUTPUT_CHARS = 5000
# 超时
_TIMEOUT = 30
# 单文件最大读取行数
_MAX_READ_LINES = 200


def _is_safe(path: Path) -> bool:
    """检查路径是否在沙箱内，防止目录穿越攻击。"""
    try:
        resolved = path.resolve()
    except (OSError, ValueError):
        return False
    # resolved 必须以沙箱根目录开头
    try:
        resolved.relative_to(_SANDBOX_ROOT)
        return True
    except ValueError:
        return False


def _trim_output(text: str) -> str:
    """截断过长输出。"""
    if len(text) > _MAX_OUTPUT_CHARS:
        return text[:_MAX_OUTPUT_CHARS] + f"\n... (输出截断，共 {len(text)} 字符)"
    return text


class TerminalTool(Tool):
    """终端工具 — 只读文件系统访问。

    支持操作：
      list <dir>     — 列出目录内容
      read <file>    — 读取文件内容
      info <path>    — 查看文件/目录信息
      tree <dir>     — 目录树（深度 3）
      find <pattern> — 按名称搜索文件（支持 * 通配符）
    """

    name = "terminal"
    description = (
        "只读终端工具，用于浏览项目文件系统。"
        "支持操作: list(列出目录), read(读取文件), info(查看信息), "
        "tree(目录树), find(搜索文件)。"
        "仅限项目根目录内访问，禁止任何修改操作。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "read", "info", "tree", "find"],
                "description": "操作类型",
            },
            "path": {
                "type": "string",
                "description": "目标路径，相对于项目根目录或绝对路径（会自动限制在项目内）",
            },
            "pattern": {
                "type": "string",
                "description": "find 操作时的文件名匹配模式，支持 * 通配符，如 '*.py'",
            },
        },
        "required": ["action"],
    }

    def __init__(self):
        if not _SANDBOX_ROOT.exists():
            raise ValueError(f"沙箱根目录不存在: {_SANDBOX_ROOT}")

    def execute(self, **kwargs) -> str:
        action = kwargs.get("action", "list")
        path_str = kwargs.get("path", ".") or "."
        pattern = kwargs.get("pattern", "*")

        # 用线程池实现超时
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._run, action, path_str, pattern)
            try:
                return future.result(timeout=_TIMEOUT)
            except FuturesTimeoutError:
                return f"操作超时（>{_TIMEOUT}s），已自动终止。"

    def _run(self, action: str, path_str: str, pattern: str) -> str:
        target = self._resolve(path_str)
        if target is None:
            return f"路径不安全或不存在: {path_str}"

        if action == "list":
            return self._do_list(target)
        elif action == "read":
            return self._do_read(target)
        elif action == "info":
            return self._do_info(target)
        elif action == "tree":
            return self._do_tree(target)
        elif action == "find":
            return self._do_find(target, pattern)
        else:
            return f"未知操作: {action}。支持: list, read, info, tree, find"

    # === 路径解析 ===

    def _resolve(self, path_str: str) -> Path | None:
        p = Path(path_str)
        if not p.is_absolute():
            p = _SANDBOX_ROOT / p
        if not _is_safe(p):
            return None
        return p

    # === 操作实现 ===

    def _do_list(self, target: Path) -> str:
        if not target.exists():
            return f"路径不存在: {target}"
        if not target.is_dir():
            # 如果是文件，显示文件信息
            return self._do_info(target)
        try:
            entries = sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        except PermissionError:
            return f"权限不足: {target}"

        if not entries:
            return f"目录为空: {target}"

        lines = [f"目录: {target.relative_to(_SANDBOX_ROOT)}"]
        for e in entries[:100]:
            suffix = "/" if e.is_dir() else ""
            try:
                size = e.stat().st_size
            except OSError:
                size = 0
            lines.append(f"  {e.name}{suffix}  ({self._fmt_size(size)})")
        if len(entries) > 100:
            lines.append(f"  ... 还有 {len(entries) - 100} 项")
        return _trim_output("\n".join(lines))

    def _do_read(self, target: Path) -> str:
        if not target.exists():
            return f"文件不存在: {target}"
        if target.is_dir():
            return f"这是目录不是文件: {target}，用 action='list' 查看内容"
        # 拒绝二进制文件
        if self._is_binary(target):
            return f"无法读取二进制文件: {target.name}"

        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                lines_out = []
                for i, line in enumerate(f):
                    if i >= _MAX_READ_LINES:
                        lines_out.append(f"... (文件共更多行，只显示前 {_MAX_READ_LINES} 行)")
                        break
                    lines_out.append(line.rstrip("\n"))
        except Exception as e:
            return f"读取失败: {e}"

        header = f"文件: {target.relative_to(_SANDBOX_ROOT)} ({len(lines_out)} 行)"
        return _trim_output(header + "\n" + "\n".join(lines_out))

    def _do_info(self, target: Path) -> str:
        if not target.exists():
            return f"路径不存在: {target}"
        try:
            st = target.stat()
        except OSError as e:
            return f"无法获取信息: {e}"

        rel = target.relative_to(_SANDBOX_ROOT)
        kind = "目录" if target.is_dir() else "文件"
        mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
        lines = [
            f"类型: {kind}",
            f"路径: {rel}",
            f"大小: {self._fmt_size(st.st_size)}",
            f"修改时间: {mtime}",
        ]
        if target.is_dir():
            try:
                count = len(list(target.iterdir()))
                lines.append(f"子项数: {count}")
            except Exception:
                pass
        return "\n".join(lines)

    def _do_tree(self, target: Path, max_depth: int = 3) -> str:
        if not target.exists():
            return f"路径不存在: {target}"
        if not target.is_dir():
            return self._do_info(target)

        lines = [f"目录树: {target.relative_to(_SANDBOX_ROOT)}"]
        self._tree_walk(target, lines, "", max_depth)
        return _trim_output("\n".join(lines))

    def _tree_walk(self, path: Path, lines: list, prefix: str, depth: int):
        if depth <= 0:
            lines.append(f"{prefix}...")
            return
        try:
            entries = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        except PermissionError:
            lines.append(f"{prefix}[权限不足]")
            return
        for i, e in enumerate(entries[:30]):
            is_last = (i == len(entries[:30]) - 1)
            connector = "└── " if is_last else "├── "
            if e.is_dir():
                lines.append(f"{prefix}{connector}{e.name}/")
                self._tree_walk(e, lines, prefix + ("    " if is_last else "│   "), depth - 1)
            else:
                try:
                    size = self._fmt_size(e.stat().st_size)
                except OSError:
                    size = "?"
                lines.append(f"{prefix}{connector}{e.name} ({size})")

    def _do_find(self, target: Path, pattern: str) -> str:
        if not target.exists():
            return f"路径不存在: {target}"
        if not target.is_dir():
            target = target.parent

        matches = []
        for root, dirs, files in os.walk(str(target)):
            # 排除隐藏目录
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            for name in files:
                if fnmatch.fnmatch(name, pattern):
                    full = Path(root) / name
                    try:
                        rel = full.relative_to(_SANDBOX_ROOT)
                        size = self._fmt_size(full.stat().st_size)
                        matches.append(f"  {rel} ({size})")
                    except (ValueError, OSError):
                        pass
            if len(matches) > 50:
                matches.append(f"  ... 还有更多结果，只显示前 50 个")
                break

        if not matches:
            return f"未找到匹配 '{pattern}' 的文件"
        return _trim_output(f"搜索 '{pattern}' 的结果 ({len(matches)} 个):\n" + "\n".join(matches[:50]))

    # === 工具方法 ===

    @staticmethod
    def _fmt_size(size: int) -> str:
        for unit in ["B", "KB", "MB", "GB"]:
            if size < 1024:
                return f"{size:.1f}{unit}" if unit != "B" else f"{size}B"
            size /= 1024
        return f"{size:.1f}TB"

    @staticmethod
    def _is_binary(path: Path) -> bool:
        """简单检测二进制文件：读前 1024 字节看是否含 null。"""
        try:
            with open(path, "rb") as f:
                chunk = f.read(1024)
                return b"\x00" in chunk
        except Exception:
            return True
