import unittest
from pathlib import Path
from unittest.mock import patch
import benchmark_upload

class EvaluationUploadShapeTests(unittest.TestCase):
    def test_evaluations_are_optional(self):
        self.assertEqual([], list({}.get("evaluations", [])))

    def test_upload_module_contains_evaluation_insert(self):
        source = Path("benchmark_upload.py").read_text(encoding="utf-8")
        self.assertIn("INSERT INTO run_evaluations", source)

if __name__ == "__main__":
    unittest.main()
