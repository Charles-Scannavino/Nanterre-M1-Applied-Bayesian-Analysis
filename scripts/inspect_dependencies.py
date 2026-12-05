"""List static Python imports and R package references. Never execute research code."""
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.venv', 'venv', '__pycache__', '.ipynb_checkpoints'}
R_PACKAGE = re.compile(r'''\b(?:library|require|requireNamespace)\s*\(\s*["']?([A-Za-z][\w.]*)|\b([A-Za-z][\w.]*)::''')


def python_imports(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Notebook magics and incomplete cells may not be valid Python.
        return set(), False
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split('.')[0])
    return names, True


def r_packages(source):
    return {match.group(1) or match.group(2) for match in R_PACKAGE.finditer(source)}


def main():
    for path in sorted(ROOT.rglob('*')):
        rel = path.relative_to(ROOT)
        if any(part in SKIP for part in rel.parts) or not path.is_file() or path == Path(__file__).resolve():
            continue
        suffix = path.suffix.lower()
        if suffix not in {'.py', '.ipynb', '.r', '.rmd'}:
            continue
        imports, errors = set(), 0
        try:
            raw = path.read_text(encoding='utf-8-sig')
            if suffix == '.ipynb':
                notebook = json.loads(raw)
                language = notebook.get('metadata', {}).get('language_info', {}).get('name', 'python').lower()
                for cell in notebook.get('cells', []):
                    if cell.get('cell_type') != 'code':
                        continue
                    source = ''.join(cell.get('source', []))
                    if language == 'r':
                        imports.update(r_packages(source))
                    elif language == 'python':
                        names, ok = python_imports(source)
                        imports.update(names)
                        errors += not ok
                    else:
                        errors += 1
            elif suffix == '.py':
                imports, ok = python_imports(raw)
                errors += not ok
            else:
                imports = r_packages(raw)
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            print(f'{rel.as_posix()}: inspection failed ({type(exc).__name__})')
            continue
        print(f"{rel.as_posix()}: {', '.join(sorted(imports)) or '(none detected)'}")
        if errors:
            print(f'  {errors} code unit(s) not parsed; review manually.')
    print('Static inventory only: includes standard/local modules; no versions or installation instructions inferred.')


if __name__ == '__main__':
    main()
