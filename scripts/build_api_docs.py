"""Write the API reference (docs/api/*.md) from the docstrings.

The docstrings are the source of truth. The source is parsed, never imported, so
this needs only the standard library: no optional dependency has to be installed
for its module to be documented. The pages are not committed: every build of the
site runs this first.

    pixi run -e docs docs
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "healpix_connector"
OUT = ROOT / "docs" / "api"

#: Page order, grouped by what a reader is trying to do.
GROUPS = {
    "Regions and records": ["region", "connectors.gbif", "connectors.obis", "connectors.dwca",
                            "connectors._common", "traits", "cells"],
    "Environmental sources": ["sources.chelsa", "sources.emodnet", "sources.geotiff",
                              "sources.gridded", "sources.climatedt",
                              "sources.climatedt_monthly", "dggs_zarr"],
    "Matching and scale": ["sample", "cube", "cube_files", "richness", "binning", "resampling"],
    "Areas and reporting": ["sites", "indicators", "reporting", "ices"],
    "Conventions": ["conventions"],
}


def _markdown(doc: str | None) -> str:
    """A docstring as Markdown: Sphinx roles and double backticks become code."""
    text = inspect.cleandoc(doc or "")
    text = re.sub(r":\w+:`~?([^`]+)`", r"`\1`", text)
    return re.sub(r"``([^`]+)``", r"`\1`", text)


def _signature(node, prefix: str = "") -> str:
    args = ast.unparse(node.args)
    if prefix:  # a method: drop self/cls, which the caller never passes
        args = re.sub(r"^(self|cls)(, )?", "", args)
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"```python\n{prefix}{node.name}({args}){returns}\n```"


def _decorators(node) -> set[str]:
    return {ast.unparse(d) for d in node.decorator_list}


def _class(node) -> list[str]:
    out = [f"## `{node.name}`", _markdown(ast.get_docstring(node))]
    fields = [n for n in node.body if isinstance(n, ast.AnnAssign)
              and not ast.unparse(n.target).startswith("_")]
    if fields:
        out.append("**Fields**\n\n" + "\n".join(
            f"- `{ast.unparse(f.target)}`: `{ast.unparse(f.annotation)}`" for f in fields))
    for m in node.body:
        if not isinstance(m, ast.FunctionDef) or m.name.startswith("_"):
            continue
        out.append(f"### `{node.name}.{m.name}`")
        if _decorators(m) & {"property", "cached_property"}:
            out.append("*Property*" + (f", `{ast.unparse(m.returns)}`" if m.returns else ""))
        else:
            out.append(_signature(m, f"{node.name}."))
        out.append(_markdown(ast.get_docstring(m)))
    return out


def page(module: str) -> str:
    """The reference page of one module, as Markdown."""
    tree = ast.parse((SRC / (module.replace(".", "/") + ".py")).read_text())
    out = [f"# `healpix_connector.{module}`", _markdown(ast.get_docstring(tree))]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            out += _class(node)
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            out += [f"## `{node.name}`", _signature(node), _markdown(ast.get_docstring(node))]
    return "\n\n".join(x for x in out if x) + "\n"


def index() -> str:
    """The landing page: every module, with the first sentence of its docstring."""
    out = ["# API reference", "Generated from the docstrings by `scripts/build_api_docs.py`."]
    for group, modules in GROUPS.items():
        rows = []
        for m in modules:
            tree = ast.parse((SRC / (m.replace(".", "/") + ".py")).read_text())
            first = " ".join(_markdown(ast.get_docstring(tree)).split("\n\n")[0].split())
            rows.append(f"- [`{m}`]({filename(m)}): {first}")
        out += [f"## {group}", "\n".join(rows)]
    return "\n\n".join(out) + "\n"


def filename(module: str) -> str:
    return module.replace("._", ".").replace(".", "-") + ".md"


def pages() -> dict[str, str]:
    """Every page by file name."""
    out = {"api.md": index()}  # MyST takes the address from the file name: /api
    for modules in GROUPS.values():
        out.update({filename(m): page(m) for m in modules})
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in pages().items():
        (OUT / name).write_text(text)
    print(f"{len(pages())} pages in {OUT.relative_to(ROOT)}")
