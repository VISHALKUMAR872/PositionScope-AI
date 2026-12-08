"""Stress and hardening tests: 8-worker SQLite WAL concurrency, TokenBucket, Retry-After, config, and CRUD."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.cli import ensure_builtin_dataset
from positionscope.config import AppConfig
from positionscope.experiments.runner import TokenBucketRateLimiter
from positionscope.persistence import Database, Repository
from positionscope.providers import OpenAICompatibleProvider, ProviderRateLimitError
from positionscope.schemas import ExperimentRunRecord, TestCaseResult


class TestHardeningAndStress(unittest.TestCase):
    def test_retry_after_header_parsed_on_429(self) -> None:
        prov = OpenAICompatibleProvider(api_base="https://api.example.com/v1", api_key="sk-test")
        resp = MagicMock()
        resp.status_code = 429
        resp.text = "rate limit"
        resp.headers = {"Retry-After": "1.5"}
        with patch("requests.post", return_value=resp):
            with self.assertRaises(ProviderRateLimitError) as ctx:
                prov.generate([{"role": "user", "content": "hi"}], model="m")
        self.assertEqual(ctx.exception.retry_after_seconds, 1.5)

    def test_token_bucket_rate_limiter_acquires_safely_across_threads(self) -> None:
        limiter = TokenBucketRateLimiter(requests_per_minute=6000.0)  # 100 req/sec -> fast test
        count = {"n": 0}
        lock = threading.Lock()

        def _work() -> None:
            for _ in range(5):
                limiter.acquire()
                with lock:
                    count["n"] += 1

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_work) for _ in range(4)]
            for f in futs:
                f.result()
        self.assertEqual(count["n"], 20)

        with self.assertRaises(ValueError):
            TokenBucketRateLimiter(0)

    def test_sqlite_wal_8_worker_concurrent_write_stress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "stress.db")
            repo = Repository(db)
            run = ExperimentRunRecord(
                run_id="run_stress_01",
                experiment_name="stress",
                dataset_id="ds_1",
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="m",
                total_planned=160,
            )
            repo.create_experiment_run(run)

            def _writer(worker_id: int) -> None:
                for i in range(20):
                    res = TestCaseResult(
                        result_id=f"w{worker_id}_r{i}",
                        run_id="run_stress_01",
                        case_id=f"c_{worker_id}_{i}",
                        provider="mock",
                        model="m",
                        evaluation_mode="controlled_oracle",
                        strategy="baseline_order",
                        context_length_chunks=5,
                        context_tokens=200,
                        question="q?",
                    )
                    repo.save_test_case_result(res)

            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(_writer, w) for w in range(8)]
                for f in futs:
                    f.result()

            saved = repo.get_results_for_run("run_stress_01", include_blobs=False)
            self.assertEqual(len(saved), 160)

    def test_config_cli_and_repository_crud_lifecycle(self) -> None:
        cfg = AppConfig.from_env()
        summary = cfg.safe_summary()
        self.assertIn("openai_api_key_configured", summary)
        self.assertNotIn("openai_api_key", summary)

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "crud.db")
            repo = Repository(db)
            ds_id = ensure_builtin_dataset(repo, seed=42, num_cases=5)
            self.assertEqual(ds_id, "synthetic_v1")

            counts = repo.get_dashboard_counts()
            self.assertEqual(counts["datasets"], 1)
            self.assertEqual(counts["documents"], 1)
            self.assertGreater(counts["chunks"], 0)

            self.assertTrue(repo.delete_dataset(ds_id))
            self.assertIsNone(repo.get_dataset(ds_id))
            docs = repo.list_documents()
            self.assertTrue(repo.delete_document(docs[0].document_id))

            db.clear_all_data()
            self.assertEqual(repo.get_dashboard_counts()["documents"], 0)


if __name__ == "__main__":
    unittest.main()
