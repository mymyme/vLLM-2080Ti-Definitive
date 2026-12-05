# SPDX-License-Identifier: Apache-2.0
import __future__
import ast
from collections import defaultdict
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "docker/sm75/cilai-meter/request_snapshot.py"
spec = importlib.util.spec_from_file_location("request_snapshot", MODULE)
snapshots = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = snapshots
spec.loader.exec_module(snapshots)


class Clock:
    now = 10.0

    def monotonic(self):
        return self.now

    def wall(self):
        return 1796450000 + self.now


class Request:
    def __init__(self, total=100, cached=0, image=False):
        self.request_id = "private-request-id"
        self.num_prompt_tokens = total
        self.sampling_params = N(num_logprobs=None)
        self.num_computed_tokens = cached
        self.num_in_flight_tokens = 0
        self.num_stale_output_tokens = 0
        self.num_output_tokens = 0
        self.num_output_placeholders = 0
        self.num_nans_in_logits = 0
        self.mm_features = [N(modality="image", data="private-image")] if image else []
        self.finished = False
        self.status = "running"
        self.drop_stale_output = False
        self.client_index = 0
        self.stop_reason = None
        self.trace_headers = {"private": "trace"}
        self.spec_decode_metrics = None
        self.prefill_stats = None
        self.pooling_params = None
        self.use_structured_output = False
        self.has_encoder_inputs = False

    @property
    def num_tokens(self):
        return self.num_prompt_tokens + self.num_output_tokens

    def is_finished(self):
        return self.finished

    def take_prefill_stats(self):
        return None

    def take_events(self):
        return []

    def append_output_token_ids(self, token):
        self.num_output_tokens += 1


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "requests.json"
        self.clock = Clock()
        self.view = snapshots.RequestSnapshots(self.path, "new/model", self.clock.monotonic, self.clock.wall)

    def rows(self, *requests):
        self.view.capture(requests, force=True)
        return self.view.snapshot()["requests"]

    def test_chunked_prefill_counts_completed_positions_and_verified_cache(self):
        req = Request(16000, 2048, image=True)
        self.view.admit(req, 2048, 0)
        req.num_computed_tokens = 10240
        req.num_in_flight_tokens = 8192
        waiting, = self.rows(req)
        self.assertEqual((waiting["done"], waiting["computed"], waiting["remaining"]), (2048, 0, 13952))
        req.num_in_flight_tokens = 4096
        self.view.complete(req, 0, self.clock.now)
        row, = self.rows(req)
        self.assertEqual((row["done"], row["cached"], row["computed"]), (6144, 2048, 4096))
        self.assertEqual(row["phase"], "prefill")
        self.assertTrue(row["image"])
        self.assertNotIn("decode_tps", row)
        self.assertNotIn("private", json.dumps(row))

    def test_audio_and_video_are_not_reported_as_images(self):
        req = Request()
        req.mm_features = [N(modality="audio"), N(modality="video")]
        self.view.admit(req, 0, 0)
        row, = self.rows(req)
        self.assertFalse(row["image"])

    def test_current_progress_excludes_inflight_but_not_stale_share_twice(self):
        req = Request(100, 70)
        self.view.admit(req, 40, 0)
        req.num_in_flight_tokens = 50
        req.num_stale_output_tokens = 30
        row, = self.rows(req)
        self.assertEqual((row["done"], row["computed"]), (50, 10))

    def test_remote_cache_pending_rollback_and_later_streaming_admission(self):
        req = Request(100, 60)
        self.view.admit(req, 20, 40)
        before, = self.rows(req)
        self.assertEqual((before["done"], before["cached"]), (20, 20))
        self.view.complete(req, 0, self.clock.now)
        delivered, = self.rows(req)
        self.assertEqual((delivered["done"], delivered["cached"]), (60, 60))
        req.num_computed_tokens = 16
        self.view.cache_invalidated(req)
        req.num_computed_tokens = 32
        after, = self.rows(req)
        self.assertEqual((after["done"], after["cached"], after["computed"]), (32, 16, 16))
        self.view.cache_ready(req)
        req.num_prompt_tokens = 120
        req.num_computed_tokens = 46
        self.view.admit(req, None, 0)
        continued, = self.rows(req)
        self.assertEqual((continued["done"], continued["cached"], continued["computed"]), (46, 32, 14))

    def test_competing_requests_measure_their_own_effective_decode_rate(self):
        first, second = Request(40, 40), Request(80, 80)
        for req in (first, second):
            self.view.admit(req, 0, 0)
            self.view.complete(req, 1, 10.0)
            req.num_output_tokens = 1
        self.view.complete(first, 4, 10.5)
        self.view.complete(second, 2, 10.5)
        first.num_output_tokens += 4
        second.num_output_tokens += 2
        self.clock.now = 11.0
        fast, slow = self.rows(first, second)
        self.assertEqual((fast["decode_tps"], slow["decode_tps"]), (4.0, 2.0))
        self.assertNotEqual(fast["slot"], slow["slot"])
        self.clock.now = 16.0
        self.assertEqual([row["decode_tps"] for row in self.view.snapshot()["requests"]], [0.0, 0.0])

    def test_first_token_excluded_and_subsequent_bursts_are_not_truncated(self):
        req = Request(10, 10)
        self.view.admit(req, 0, 0)
        self.view.complete(req, 3, 10.0)
        for step in range(1, 2001):
            self.view.complete(req, 1, 10.0 + step / 1000)
        self.clock.now = 12.25
        row, = self.rows(req)
        self.assertEqual(row["decode_tps"], round(2002 / 2.25, 3))

    def test_preemption_resets_decode_rate_and_preserves_request_slot(self):
        req = Request(100, 100)
        self.view.admit(req, 50, 0)
        self.view.complete(req, 1, 10.0)
        old, = self.rows(req)
        self.view.preempt(req)
        self.assertEqual(self.rows(), [])
        req.num_computed_tokens = 8
        self.view.admit(req, 8, 0)
        new, = self.rows(req)
        self.assertEqual((new["phase"], new["done"], new["cached"], new["slot"]),
                         ("prefill", 8, 8, old["slot"]))
        self.assertNotIn("decode_tps", new)

    def test_snapshot_bounds_and_excludes_finished_or_pooling_requests(self):
        running = [Request() for _ in range(75)]
        for req in running:
            self.view.admit(req, 0, 0)
        running[0].finished = True
        running[1].sampling_params = None
        rows = self.rows(*running)
        self.assertEqual(len(rows), 64)
        self.assertEqual(rows[0]["slot"], 3)

    def test_writer_atomically_publishes_private_file_and_idle_heartbeat(self):
        req = Request(20, 8)
        self.view.admit(req, 8, 0)
        self.rows(req)
        self.view.start()
        self.addCleanup(self.view.close)
        end = time.monotonic()+3
        while not self.path.exists() and time.monotonic()<end:
            time.sleep(.01)
        data = json.loads(self.path.read_text())
        self.assertEqual(set(data), {"at","model","requests"})
        self.assertEqual(data["model"], "new/model")
        self.assertEqual(data["requests"][0]["done"], 8)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.rows()
        self.clock.now += 1
        while time.monotonic()<end:
            data = json.loads(self.path.read_text())
            if not data["requests"]:
                break
            time.sleep(.01)
        self.assertEqual(data["requests"], [])
        self.assertEqual(data["at"], self.clock.wall())

    def test_opt_in_protection_and_single_writer(self):
        with patch.dict(os.environ, {snapshots.ENV_PATH: ""}):
            self.assertIsNone(snapshots.maybe_start("new/model", 1, 1))
        with patch.dict(os.environ, {snapshots.ENV_PATH: str(self.path)}):
            for model,dp,sampling in (("new/model",2,1),("new/model",1,0),("/weights/model",1,1)):
                with self.assertRaises(ValueError):
                    snapshots.maybe_start(model,dp,sampling)
            self.path.parent.chmod(0o755)
            with self.assertRaises(ValueError):
                snapshots.maybe_start("new/model",1,1)
            self.path.parent.chmod(0o700)
        with (self.path.parent / (self.path.name+".lock")).open("w") as lease:
            snapshots.fcntl.flock(lease, snapshots.fcntl.LOCK_EX | snapshots.fcntl.LOCK_NB)
            with self.assertLogs("request_snapshot", level="WARNING"):
                self.view._publish()
        self.assertFalse(self.path.exists())


@unittest.skipUnless(os.getenv("CILAI_SCHEDULER_FIXTURE"), "requires a verified patched vLLM scheduler")
class SchedulerHookTests(unittest.TestCase):
    def test_real_scheduler_uses_returned_output_and_counts_accepted_speculation(self):
        source = Path(os.environ["CILAI_SCHEDULER_FIXTURE"])
        tree = ast.parse(source.read_bytes())
        scheduler = next(cls for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "Scheduler")
        names = {"_update_after_schedule", "update_from_output", "_update_request_with_output"}
        methods = ast.Module(body=[method for method in scheduler.body
                                   if isinstance(method, ast.FunctionDef) and method.name in names],
                             type_ignores=[])
        scope = dict(defaultdict=defaultdict, EngineCoreOutputs=N, EngineCoreOutput=N,
                     RequestStatus=N(RUNNING="running", FINISHED_ERROR="error"), check_stop=lambda *_:False)
        exec(compile(methods, str(source), "exec", flags=__future__.annotations.compiler_flag), scope)

        req = Request(12, 4)
        clock = Clock()
        obs = snapshots.RequestSnapshots("unused", "replacement-model", clock.monotonic, clock.wall)
        obs.admit(req, 4, 0)
        scheduler = N(_cilai_request_snapshots=obs, requests={req.request_id:req}, running=[req],
                      defer_block_free=False, _inflight_prefills=set(), perf_metrics=None,
                      num_sampled_tokens_per_step=1, num_spec_tokens=3, is_mm_encoder_only=False,
                      vllm_config=N(watermark_config=False), return_sampling_mask=False,
                      max_model_len=100, finished_req_ids_dict=None,
                      grammar_compile_error_reqs={}, encoder_cache_mismatch_reqs=set(),
                      recompute_kv_load_failures=True, connector=None, ec_connector=None,
                      aux_output_connector=None, make_stats=lambda *args,**kwargs:None,
                      make_spec_decoding_stats=lambda *args,**kwargs:None,
                      structured_output_manager=N(accept_tokens=lambda *_:True),
                      kv_cache_manager=N(take_events=lambda:None,cache_blocks=lambda *_:None))
        scheduler._update_request_with_output = lambda *args,**kwargs:scope["_update_request_with_output"](scheduler,*args,**kwargs)

        def scheduled(count,speculation=()):
            step = N(num_scheduled_tokens={req.request_id:count},
                     scheduled_spec_decode_tokens={req.request_id:speculation},
                     num_invalid_spec_tokens=None, has_structured_output_requests=False)
            scope["_update_after_schedule"](scheduler,step)
            obs.capture(scheduler.running, force=True)
            return step

        def returned(step,token_ids):
            result = N(sampled_token_ids=[token_ids],req_ids=[req.request_id],logprobs=None,
                       prompt_logprobs_dict={},prompt_token_id_logprobs_dict={},pooler_output=None,
                       num_nans_in_logits=None,kv_connector_output=None,ec_connector_output=None,
                       cudagraph_stats=None)
            return scope["update_from_output"](scheduler,step,result)

        prefill = scheduled(4)
        self.assertEqual(obs.snapshot()["requests"][0]["done"],4)
        clock.now=10.5
        returned(prefill,[])
        row,=obs.snapshot()["requests"]
        self.assertEqual((row["phase"],row["done"],row["cached"]),("prefill",8,4))
        final_chunk=scheduled(4)
        self.assertEqual(obs.snapshot()["requests"][0]["done"],8)
        clock.now=11.0
        returned(final_chunk,[90])
        row,=obs.snapshot()["requests"]
        self.assertEqual((row["phase"],row["done"],row["generated"]),("decode",12,1))
        verify=scheduled(4,[91,92,93])
        clock.now=12.0
        returned(verify,[91,52])
        clock.now=13.0
        row,=obs.snapshot()["requests"]
        self.assertEqual((row["generated"],row["decode_tps"]),(3,1.0))
        self.assertEqual(req.num_computed_tokens,14)

        abandoned=scheduled(1)
        obs.preempt(req)
        req.num_stale_output_tokens=req.num_in_flight_tokens
        req.num_computed_tokens=0
        self.assertEqual(req.num_stale_output_tokens,1)
        clock.now=14.0
        returned(abandoned,[53])
        row,=obs.snapshot()["requests"]
        self.assertEqual((row["phase"],row["done"],row["generated"]),("prefill",0,4))
        self.assertNotIn("decode_tps",row)


if __name__ == "__main__":
    unittest.main()
