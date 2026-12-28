"""Guards against unexpanded ``$HOME`` in Python path defaults.

Python does not expand shell variables, so ``Path("$HOME/runs")`` silently
creates a directory literally named ``$HOME`` under the working directory.
"""

import ast
from pathlib import Path
import unittest


BENCHMARK_ROOT = Path(__file__).resolve().parent.parent


def _literal_home_lines(source: str) -> list[int]:
  return [
      node.lineno
      for node in ast.walk(ast.parse(source))
      if isinstance(node, ast.Constant)
      and isinstance(node.value, str)
      and node.value.startswith("$HOME")
  ]


class HomePathLiteralsTest(unittest.TestCase):

  def test_detects_plain_and_formatted_literals(self):
    self.assertEqual(_literal_home_lines('p = "$HOME/runs"'), [1])
    self.assertEqual(_literal_home_lines('p = f"$HOME/{user}/runs"'), [1])
    self.assertEqual(_literal_home_lines('p = "~/runs"'), [])

  def test_no_python_path_starts_with_unexpanded_home(self):
    paths = [
        *BENCHMARK_ROOT.glob("*.py"),
        *(BENCHMARK_ROOT / "scripts").glob("*.py"),
        *(BENCHMARK_ROOT / "android_world").rglob("*.py"),
    ]
    offenders = [
        f"{path.relative_to(BENCHMARK_ROOT)}:{line}"
        for path in paths
        if not path.name.endswith("_test.py")
        for line in _literal_home_lines(path.read_text(encoding="utf-8"))
    ]
    self.assertEqual(offenders, [])


if __name__ == "__main__":
  unittest.main()
