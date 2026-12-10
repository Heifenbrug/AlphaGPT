"""List functions/methods/classes in a tree that no file (the tree itself, the research tools, turbo,
tests, bench) refers to by name, except at their own definition."""
import ast, re, sys
from pathlib import Path
root = Path(sys.argv[1])
others = [Path(p) for p in sys.argv[2:]]
defs = []
for p in root.rglob("*.py"):
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            defs.append((node.name, p, node.lineno, node.end_lineno))
corpus = ""
for p in list(root.rglob("*.py")) + [q for o in others for q in (o.rglob("*.py") if o.is_dir() else [o])]:
    corpus += p.read_text(encoding="utf-8") + "\n"
dead = []
for name, p, a, b in defs:
    if name.startswith("__") and name.endswith("__"):
        continue
    n = len(re.findall(r"\b" + re.escape(name) + r"\b", corpus))
    if n <= 1:
        dead.append((b - a + 1, name, str(p.relative_to(root)), a))
for d in sorted(dead, key=lambda x: (x[2], x[3])):
    print(f"{d[0]:5d}  {d[2]}:{d[3]}  {d[1]}")
print("total dead lines", sum(d[0] for d in dead))
