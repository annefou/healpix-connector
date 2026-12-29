"""The API reference, generated when the site is built, covers all of the code."""

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_api_docs", ROOT / "scripts" / "build_api_docs.py")
docs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(docs)


def test_every_generated_page_is_in_the_site_contents():
    toc = (ROOT / "myst.yml").read_text()
    missing = [n for n in docs.pages() if f"file: docs/api/{n}" not in toc]
    assert not missing, f"add to the toc in myst.yml: {missing}"


def test_every_module_has_a_page():
    found = {".".join(p.relative_to(docs.SRC).with_suffix("").parts)
             for p in docs.SRC.rglob("*.py") if p.name != "__init__.py"}
    assert found == {m for ms in docs.GROUPS.values() for m in ms}


def test_everything_public_has_a_docstring():
    missing = []
    for p in docs.SRC.rglob("*.py"):
        tree = ast.parse(p.read_text())
        scopes = [tree] + [n for n in tree.body if isinstance(n, ast.ClassDef)]
        for scope in scopes:
            for n in scope.body:
                if (isinstance(n, (ast.FunctionDef, ast.ClassDef))
                        and not n.name.startswith("_") and not ast.get_docstring(n)):
                    missing.append(f"{p.name}:{n.name}")
    assert not missing
