import ast
import io
import re
import sys
import tokenize
from pathlib import Path

DIRECTIVE = re.compile(r"#\s*(noqa|type:|ty:|pyright:|pragma|fmt:|isort:)")


def uses_doc(tree: ast.Module) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "__doc__" for n in ast.walk(tree))


def docstring_nodes(tree: ast.Module) -> list[ast.Constant]:
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        first = node.body[0] if node.body else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            if isinstance(node, ast.Module) and uses_doc(tree):
                continue
            found.append(first.value)
    return found


def check(path: Path) -> list[str]:
    source = path.read_text()
    errors = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        if tok.start[0] == 1 and tok.string.startswith("#!"):
            continue
        if DIRECTIVE.match(tok.string):
            continue
        errors.append(f"{path}:{tok.start[0]}: comment")
    for node in docstring_nodes(ast.parse(source)):
        errors.append(f"{path}:{node.lineno}: docstring")
    return errors


def main(argv: list[str]) -> int:
    errors = [e for arg in argv for e in check(Path(arg))]
    print("\n".join(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
