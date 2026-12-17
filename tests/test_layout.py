"""在注册表合并同名文件之前，直接检查源码树中的配置。"""

import json
import unittest
from pathlib import Path

from ppg.core.pipeline import PRESETS

PACKAGE = Path(__file__).resolve().parents[1] / "ppg"


class Layout(unittest.TestCase):
    def test_presets_are_unique_and_discoverable(self):
        root = PACKAGE / "configs"
        seen = {}
        for path in sorted(root.rglob("*.json")):
            with self.subTest(path=path):
                self.assertIn(path.parent, {root / "papers", root / "experiments"})
                name = path.stem
                self.assertRegex(name, r"^[A-Za-z0-9_-]+$")
                self.assertEqual(json.loads(path.read_text(encoding="utf-8-sig"))["id"], name)
                self.assertNotIn(
                    name.casefold(), seen, f"Conflicting preset: {seen.get(name.casefold())}"
                )
                seen[name.casefold()] = path
                self.assertEqual(PRESETS.get(name), path)
        self.assertEqual(len(seen), len(PRESETS))

    def test_algorithm_files_belong_in_modules(self):
        root_files = {p.name for p in PACKAGE.glob("*.py")}
        self.assertEqual(root_files, {"__init__.py", "__main__.py"})
        for directory in (
            "core",
            "data",
            "preprocessing",
            "beat_detection",
            "extraction",
            "estimation",
            "quality",
            "fusion",
            "evaluation",
        ):
            with self.subTest(module=directory):
                self.assertTrue((PACKAGE / directory / "__init__.py").is_file())
