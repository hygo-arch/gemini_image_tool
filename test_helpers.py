"""Unit tests for local helpers. No network calls."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from types import SimpleNamespace

import gemini_api as api
import pricing
import providers
import state


class ModelAndConfigTests(unittest.TestCase):
    def test_normalize_model_name_strips_prefix(self):
        self.assertEqual(
            api.normalize_model_name("models/gemini-3-pro-image"),
            "gemini-3-pro-image",
        )
        self.assertEqual(api.normalize_model_name(""), api.DEFAULT_MODEL)

    def test_resolve_aspect_ratio_and_size(self):
        self.assertEqual(api.resolve_aspect_ratio("1:1"), ("1:1", "1:1"))
        self.assertEqual(
            api.resolve_aspect_ratio("nope"),
            (api.ASPECT_RATIO_AUTO, ""),
        )
        self.assertEqual(api.resolve_image_size("2K"), ("2K", "2K"))
        self.assertEqual(
            api.resolve_image_size(""),
            (api.IMAGE_SIZE_AUTO, ""),
        )

    def test_retry_policy(self):
        bad_key = SimpleNamespace(status_code=401)
        self.assertFalse(api.is_retryable_error(bad_key))  # type: ignore[arg-type]
        limited = SimpleNamespace(status_code=429)
        self.assertTrue(api.is_retryable_error(limited))  # type: ignore[arg-type]


class ProviderDetectTests(unittest.TestCase):
    def test_detect_prefixes(self):
        self.assertEqual(
            providers.detect_provider_by_prefix("AIzaSyDummyKeyForTestOnly123456"),
            providers.PROVIDER_GEMINI,
        )
        self.assertEqual(
            providers.detect_provider_by_prefix("sk-proj-dummy"),
            providers.PROVIDER_OPENAI,
        )
        self.assertEqual(
            providers.detect_provider_by_prefix("sk-ant-api03-dummy"),
            providers.PROVIDER_CLAUDE,
        )
        self.assertIsNone(providers.detect_provider_by_prefix("not-a-key"))
        self.assertIn("gemini-3.1-flash-image", providers.fallback_models("gemini"))
        self.assertIn("gpt-image-2.6-flare", providers.fallback_models("openai"))

    def test_cost_labels(self):
        self.assertIn("$0.067", pricing.cost_label("gemini", "gemini-3.1-flash-image", "1K"))
        self.assertIn("$", pricing.cost_label("openai", "gpt-image-2.6-flare", "1K"))
        self.assertIn("不能直接出图", pricing.cost_label("claude", "claude-sonnet-5-6"))


class CsvMigrationTests(unittest.TestCase):
    def test_migrate_mixed_legacy_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "generation_records.csv")
            with open(path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(state._OLD_CSV_FIELDS_13)
                writer.writerow(
                    [
                        "20260313_003116",
                        "gemini-3.1-flash-image-preview",
                        "old prompt",
                        "/tmp",
                        "/tmp/a.png",
                        "a.png",
                        "1",
                        "1",
                        "1",
                        "no",
                        "4",
                        "1",
                        "1.234",
                    ]
                )
                writer.writerow(
                    [
                        "20260718_010047",
                        "models/gemini-3-pro-image",
                        "new prompt",
                        "/tmp",
                        "/tmp/b.png",
                        "b.png",
                        "1",
                        "1",
                        "1",
                        "no",
                        "4",
                        "1",
                        "1:1",
                        "170.478",
                    ]
                )

            original = state.RECORDS_CSV
            try:
                state.RECORDS_CSV = path
                with state._csv_lock:
                    state._migrate_generation_records_locked()
                with open(path, encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
            finally:
                state.RECORDS_CSV = original

            self.assertEqual(list(rows[0].keys()), state.CSV_FIELDS)
            self.assertEqual(rows[0]["aspect_ratio"], "")
            self.assertEqual(rows[0]["request_elapsed_sec"], "1.234")
            self.assertEqual(rows[1]["aspect_ratio"], "1:1")
            self.assertEqual(rows[1]["image_size"], "")
            self.assertEqual(rows[1]["request_elapsed_sec"], "170.478")


if __name__ == "__main__":
    unittest.main()
