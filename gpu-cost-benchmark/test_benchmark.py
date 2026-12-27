"""Run from the vessl-cloud-cookbook checkout with Python 3.12 and aiohttp installed.
    python gpu-cost-benchmark/test_benchmark.py -v
Uses only bundled CSVs, mocked responses and temporary files. Tests assert expected behavior.
"""
import asyncio
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

recipe = Path(__file__).resolve().parent
sys.path[:0] = [str(recipe / "batch-job"), str(recipe / "analysis")]
import bench_client as bench
import compute_cost as cost


class BenchmarkChecks(unittest.TestCase):
    def test_custom_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "cost.csv"
            with patch.object(cost, "COST_CSV", output), redirect_stdout(io.StringIO()), \
                 patch.dict(os.environ, COST_INDEX_A100="200"):
                cost.main()
            with output.open() as f:
                rows = list(csv.DictReader(f))
        for scope in ("inference_peak", "training"):
            row = next(r for r in rows if r["hardware"] == "A100" and r["scope"] == scope)
            self.assertEqual(float(row["relative_index_vs_A100"]), 100, scope)

    def run_window(self, prompts, duration=1):
        now = 0

        async def request(*args):
            nonlocal now
            now += 3 if now == 0 else duration
            return dict(ok=True, ttft=0.1, tpot_mean=0.1, completion_tokens=10)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
             patch.object(bench, "PORTS", [8000]), \
             patch.object(bench, "time", SimpleNamespace(monotonic=lambda: now)), \
             patch.object(bench, "fetch_metrics", AsyncMock(return_value={})), \
             patch.object(bench, "one_request", request):
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(prompts))
            return asyncio.run(bench.run_bench("mock", 1, 1, 4, path, "test", Path(tmp)))

    def test_full_measurement_after_warmup(self):
        result = self.run_window([{"prompt": "Hi", "expected_output_len": 10}])
        self.assertEqual(result["throughput_out_tok_per_s"], 10)
        self.assertEqual(result["measure_wall_s"], 4)

    def test_final_request_counts_towards_elapsed_time(self):
        result = self.run_window([{"prompt": "Hi", "expected_output_len": 10}], duration=3)
        self.assertEqual(result["measure_wall_s"], 6)
        self.assertAlmostEqual(result["throughput_out_tok_per_s"], 20 / 6)
        self.assertAlmostEqual(result["per_port_tps_mean"], 20 / 6)
        self.assertAlmostEqual(result["throughput_req_per_s"], 2 / 6)

    def test_bad_inputs(self):
        for prompts in ([], [{}], [{"prompt": "Hi", "expected_output_len": "1"}]):
            with self.subTest(prompts=prompts), self.assertRaises(ValueError):
                self.run_window(prompts)

    def test_missing_output_length_is_reported(self):
        with self.assertRaises((ValueError, KeyError)):
            self.run_window([{"prompt": "Hi"}])

    def test_content_and_usage_in_same_event(self):
        async def events():
            yield b'data: {"choices":[{"delta":{"content":"Hi"}}],"usage":{"completion_tokens":2}}\n'
            yield b'data: [DONE]\n'

        session = MagicMock()
        session.post.return_value.__aenter__.return_value = SimpleNamespace(
            status=200, content=events())
        result = asyncio.run(bench.one_request(session, 8000, "mock", "Hi", 10))
        self.assertTrue(result["ok"])
        self.assertEqual(result["completion_tokens"], 2)

    def test_empty_delta_is_not_a_token(self):
        async def events():
            yield b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n'
            yield b'data: {"choices":[],"usage":{"completion_tokens":0}}\n'
            yield b'data: [DONE]\n'

        session = MagicMock()
        session.post.return_value.__aenter__.return_value = SimpleNamespace(
            status=200, content=events())
        result = asyncio.run(bench.one_request(session, 8000, "mock", "Hi", 10))
        self.assertFalse(result["ok"], result)


if __name__ == "__main__":
    unittest.main()
