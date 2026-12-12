"""Keep the README's Python examples in sync with the code.

The examples use top-level ``await`` and placeholders (URLs, functions), so they
are not run here; each block must compile, its imports must resolve, and every
``PACKAGE.<name>`` it uses must exist.
"""

import ast
import importlib
from pathlib import Path
import re

import pytest


PACKAGE = "tokonomics"
README = Path(__file__).parent.parent / "README.md"
FENCE = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
BLOCKS = FENCE.findall(README.read_text(encoding="utf-8"))


def test_readme_has_examples():
    """The README has Python examples to check."""
    assert BLOCKS


@pytest.mark.parametrize("code", BLOCKS, ids=[f"block{i}" for i in range(len(BLOCKS))])
def test_readme_example_references_exist(code: str):
    """A README block compiles and the names it uses exist."""
    tree = ast.parse(code)
    compile(code, "README.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                importlib.import_module(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name}"
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == PACKAGE
        ):
            assert hasattr(importlib.import_module(PACKAGE), node.attr), f"{PACKAGE}.{node.attr}"
