"""Unit tests for SQLite persistence across restarts and resilient error recording."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.datasets import generate_synthetic_benchmark
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider
from positionscope.schemas import ExperimentConfig


class TestExperimentPersistence(unittest.TestCase):
    def test_persists_across_restart_and_records_per_call_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_positionscope.db"

            # First "session": seed data and run experiment where call #2 fails
            db1 = Database(db_path)
            repo1 = Repository(db1)
            doc, chunks, ds, cases = generate_synthetic_benchmark(
                dataset_id="synth_test", num_cases=3, seed=42
            )
            repo1.save_document(doc, chunks)
            repo1.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            cfg = ExperimentConfig(
                experiment_name="persistence_test",
                dataset_id="synth_test",
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5],
                position_bins=[0, 50],
                strategies=["baseline_order"],
                max_cases=3,
                random_seed=42,
            )
            # Fail call #2 only; the other 5 calls must still complete and persist!
            provider = MockLLMProvider(fail_on_call_indices={2})
            runner = ExperimentRunner(repo1, provider)
            run_rec, results = runner.run(cfg)

            self.assertEqual(run_rec.status, "completed")
            self.assertEqual(len(results), 6)
            self.assertEqual(run_rec.error_count, 1)

            # Second "session" (simulating application restart)
            db2 = Database(db_path)
            repo2 = Repository(db2)
            loaded_run = repo2.get_experiment_run(run_rec.run_id)
            self.assertIsNotNone(loaded_run)
            assert loaded_run is not None
            self.assertEqual(loaded_run.experiment_name, "persistence_test")
            self.assertEqual(loaded_run.completed_count, 6)
            self.assertEqual(loaded_run.error_count, 1)

            loaded_results = repo2.get_results_for_run(run_rec.run_id)
            self.assertEqual(len(loaded_results), 6)
            err_rows = [r for r in loaded_results if r.status == "error"]
            ok_rows = [r for r in loaded_results if r.status == "completed"]
            self.assertEqual(len(err_rows), 1)
            self.assertEqual(len(ok_rows), 5)
            self.assertEqual(err_rows[0].error_type, "simulated_error")


if __name__ == "__main__":
    unittest.main()
