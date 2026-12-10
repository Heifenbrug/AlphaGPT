"""Count lines of a Python tree: all lines, and code lines (no blank, comment or docstring lines).

    python tools/count_lines.py DIR [DIR ...]
"""
import ast
import io
import sys
import tokenize
from pathlib import Path


def code_lines(src: str) -> int:
    doc = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return -1
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
                    and isinstance(b[0].value.value, str):
                doc.update(range(b[0].lineno, b[0].end_lineno + 1))
    lines = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                        tokenize.ENDMARKER):
            continue
        for ln in range(tok.start[0], tok.end[0] + 1):
            if ln not in doc:
                lines.add(ln)
    return len(lines)


def main():
    for d in sys.argv[1:]:
        tot = code = 0
        rows = []
        for p in sorted(Path(d).rglob("*.py")):
            s = p.read_text(encoding="utf-8")
            n, c = len(s.splitlines()), code_lines(s)
            tot += n
            code += c
            rows.append((str(p.relative_to(d)), n, c))
        for r in rows:
            print(f"  {r[1]:6d} {r[2]:6d}  {r[0]}")
        print(f"{d}: {tot} lines, {code} code lines, {len(rows)} files")


if __name__ == "__main__":
    main()
