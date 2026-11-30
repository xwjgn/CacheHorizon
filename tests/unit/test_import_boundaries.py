"""Enforce the package dependency rules of docs/ARCHITECTURE.md section 2.

proj21_core may import only the standard library. proj21_storage may import the
standard library and proj21_core at module level, and torch only inside a
function, so importing it never requires torch. The two framework adapters must
not import each other. Packages that do not exist yet are skipped.
"""

import ast
from pathlib import Path
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[2] / "src"
STDLIB = frozenset(sys.stdlib_module_names)

# Allowed top-level modules as (at module level, inside a function).
ALLOWED = {
    "proj21_core": (STDLIB | {"proj21_core"}, STDLIB | {"proj21_core"}),
    "proj21_storage": (
        STDLIB | {"proj21_core", "proj21_storage"},
        STDLIB | {"proj21_core", "proj21_storage", "torch"},
    ),
}
FORBIDDEN = {
    "proj21_vllm": {"proj21_hf"},
    "proj21_hf": {"proj21_vllm", "vllm"},
}


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def absolute_imports(path: Path) -> list[tuple[str, int, bool]]:
    """Return (top-level module, line, inside_function) for absolute imports.

    Relative imports stay inside the package. Imports under
    ``if TYPE_CHECKING:`` never execute and are ignored.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []

    def visit(node: ast.AST, in_function: bool) -> None:
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            for child in node.orelse:
                visit(child, in_function)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name.split(".")[0], node.lineno, in_function))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.module.split(".")[0], node.lineno, in_function))
        inside = in_function or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.iter_child_nodes(node):
            visit(child, inside)

    visit(tree, False)
    return found


def violations(package_dir: Path, allowed=None, forbidden=frozenset()) -> list[str]:
    problems = []
    for path in sorted(package_dir.rglob("*.py")):
        for module, line, in_function in absolute_imports(path):
            bad = module in forbidden or (
                allowed is not None and module not in allowed[in_function]
            )
            if bad:
                where = path.relative_to(package_dir.parent).as_posix()
                problems.append(f"{where}:{line} imports {module}")
    return problems


class ImportBoundaries(unittest.TestCase):
    def package(self, name: str) -> Path:
        root = SRC / name
        if not root.is_dir():
            self.skipTest(f"{name} has not been created yet")
        return root

    def test_core_imports_only_the_standard_library(self):
        root = self.package("proj21_core")
        self.assertEqual(violations(root, allowed=ALLOWED["proj21_core"]), [])

    def test_storage_imports_torch_only_inside_functions(self):
        root = self.package("proj21_storage")
        self.assertEqual(violations(root, allowed=ALLOWED["proj21_storage"]), [])

    def test_vllm_adapter_does_not_import_hf_adapter(self):
        root = self.package("proj21_vllm")
        self.assertEqual(violations(root, forbidden=FORBIDDEN["proj21_vllm"]), [])

    def test_hf_adapter_does_not_import_vllm(self):
        root = self.package("proj21_hf")
        self.assertEqual(violations(root, forbidden=FORBIDDEN["proj21_hf"]), [])

    def test_checker_flags_violations_and_ignores_type_checking(self):
        source = (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import numpy\n"
            "import torch\n"
            "def lazy():\n"
            "    import torch\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "pkg"
            package.mkdir()
            (package / "mod.py").write_text(source, encoding="utf-8")
            core_rule = violations(package, allowed=ALLOWED["proj21_core"])
            storage_rule = violations(package, allowed=ALLOWED["proj21_storage"])
        self.assertEqual(core_rule, ["pkg/mod.py:4 imports torch", "pkg/mod.py:6 imports torch"])
        self.assertEqual(storage_rule, ["pkg/mod.py:4 imports torch"])


if __name__ == "__main__":
    unittest.main()
