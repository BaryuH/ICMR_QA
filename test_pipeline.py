from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, closing, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import requests

from checkpoint import backup_checkpoint, open_checkpoint, worker_lock
from generate import init_database, process_entity, records
from model import Gateway, GatewayError, GatewayRejected, TASKS


def response(body, media="application/json", status=200):
    result = requests.Response()
    result.status_code = status
    result.headers["Content-Type"] = media
    result.raw = BytesIO(body.encode())
    return result


class GatewayTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.gateway = stack.enter_context(closing(Gateway("http://localhost", "test", 2, 2, Event())))
        stack.enter_context(redirect_stdout(StringIO()))
        self.errors = stack.enter_context(redirect_stderr(StringIO()))
        self.wait = stack.enter_context(patch.object(self.gateway.stop, "wait", return_value=False))
        self.post = stack.enter_context(patch.object(self.gateway.session, "post"))

    def ask(self):
        return self.gateway.ask("model", "high", "prompt", "image", lambda items: items, "img P3")

    def test_sse_ignores_reasoning_and_joins_only_answer_deltas(self):
        self.post.return_value = response(
            ': heartbeat\n\ndata: {"choices":[{"delta":{"reasoning_content":"not output"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"[{"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"}]"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{}}\n\ndata: [DONE]\n\n', "text/event-stream; charset=utf-8")
        self.assertEqual(self.ask(), [{}])

    def test_retry_identifies_gateway_error_without_logging_sensitive_body(self):
        modes = []
        replies = iter([
            response('{"error":{"type":"server_error","code":"upstream_timeout","message":"secret"}}'),
            response('{"choices":[{"message":{"content":"[{}]"}}]}'),
        ])

        def send(url, **kwargs):
            modes.append(kwargs["json"]["stream"])
            return next(replies)

        self.post.side_effect = send
        self.assertEqual(self.ask(), [{}])
        self.assertEqual(modes, [True, False])
        self.assertIn("upstream_timeout", self.errors.getvalue())
        self.assertNotIn("secret", self.errors.getvalue())

    def test_bad_envelopes_have_distinct_diagnostics(self):
        self.gateway.attempts = 1
        for body, reason in [("", "Empty response body"), ("<html>secret", "Non-JSON"),
                             ('{"choices":[]}', "empty choices"), ('{"choices":[{}]}', "Missing chat message")]:
            with self.subTest(body=body):
                self.post.return_value = response(body)
                with self.assertRaisesRegex(GatewayError, reason) as caught:
                    self.ask()
                self.assertNotIn("secret", str(caught.exception))

    def test_non_streaming_endpoint_can_recover_without_changing_the_prompt(self):
        self.post.side_effect = [response('{"error":{"message":"stream not supported"}}', status=400),
                                 response('{"choices":[{"message":{"content":"[{}]"}}]}')]
        self.assertEqual(self.ask(), [{}])
        self.assertIn("Gateway rejected streaming", self.errors.getvalue())

    def test_truncated_output_is_never_saved_as_an_empty_batch(self):
        self.post.side_effect = [
            response('data: {"choices":[{"delta":{"content":"[]"}}]}\n\n', "text/event-stream"),
            response('{"choices":[{"message":{"content":"[]"},"finish_reason":"length"}]}'),
        ]
        with self.assertRaisesRegex(GatewayError, "finish_reason=length"):
            self.ask()
        self.assertIn("ended before completion", self.errors.getvalue())

    def test_interrupt_during_backoff_never_resends_request(self):
        self.post.return_value = response("", status=503)
        self.wait.return_value = True
        with self.assertRaises(CancelledError):
            self.ask()
        self.assertEqual(self.post.call_count, 1)

    def test_rate_limit_honors_retry_after_but_permission_error_stops(self):
        limited = response("", status=429)
        limited.headers["Retry-After"] = "5"
        self.post.side_effect = [limited, response("", status=403)]
        with self.assertRaisesRegex(GatewayRejected, "HTTP 403"):
            self.ask()
        self.wait.assert_called_once_with(5)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.worker = Path(stack.enter_context(TemporaryDirectory())) / "worker-01"
        self.worker.mkdir()
        self.source = stack.enter_context(closing(sqlite3.connect(self.worker / "checkpoint.sqlite3")))
        self.local = stack.enter_context(closing(sqlite3.connect(":memory:")))
        init_database(self.source, "assignment")
        init_database(self.local, "assignment")

    @staticmethod
    def add(db, image, verified=None, generated='[{"target":"a"}]'):
        db.execute("INSERT INTO batches VALUES ('e', ?, 'P1', 'hash', ?, ?)", (image, generated, verified))

    def test_live_backup_excludes_uncommitted_work_and_reopens_on_another_machine(self):
        with self.source:
            self.add(self.source, "a")
        self.add(self.source, "b")
        path, count = backup_checkpoint(self.worker)
        self.source.rollback()
        self.assertEqual(count, 1)
        init_database(self.local, "assignment", path)
        self.assertEqual([r["qa_id"] for r in records(self.local)], ["a-P1-01"])
        with open_checkpoint(path) as snapshot:
            self.assertEqual(snapshot.execute("PRAGMA integrity_check").fetchone(), ("ok",))

    def test_merge_only_fills_gaps_in_both_generation_and_verification(self):
        verdict = '[{"item_index":1,"reasoning_type":null,"verdict":"PASS"}]'
        with self.source, self.local:
            self.add(self.source, "a")
            self.add(self.source, "b", verdict)
            self.add(self.source, "c")
            self.add(self.local, "a", verdict)
            self.add(self.local, "b")
            self.add(self.local, "d")
        path, _ = backup_checkpoint(self.worker)
        self.assertEqual(init_database(self.local, "assignment", path), 2)
        self.assertEqual(init_database(self.local, "assignment", path), 0)
        self.assertEqual(self.local.execute("SELECT image_id, verified FROM batches ORDER BY image_id").fetchall(),
                         [("a", verdict), ("b", verdict), ("c", None), ("d", None)])

    def test_conflict_rolls_back_earlier_rows_and_keeps_local_answers(self):
        with self.source, self.local:
            self.add(self.source, "a")
            self.add(self.source, "b", generated='[{"target":"other"}]')
            self.add(self.local, "b")
        path, _ = backup_checkpoint(self.worker)
        with self.assertRaisesRegex(ValueError, "conflict"):
            init_database(self.local, "assignment", path)
        self.assertEqual([(r["qa_id"], r["target"]) for r in records(self.local)], [("b-P1-01", "a")])

    def test_wrong_worker_does_not_pin_settings_in_new_directory(self):
        path, _ = backup_checkpoint(self.worker)
        with closing(sqlite3.connect(":memory:")) as fresh:
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                init_database(fresh, "wrong assignment", path)
            init_database(fresh, "assignment", path)
            self.assertEqual(fresh.execute("SELECT value FROM settings").fetchone(), ("assignment",))

    def test_second_writer_is_blocked_until_first_worker_exits(self):
        with worker_lock(self.worker):
            with self.assertRaisesRegex(ValueError, "Another process"):
                with worker_lock(self.worker):
                    self.fail("Concurrent worker acquired the same assignment")
        with worker_lock(self.worker), self.local:
            self.add(self.local, "resumed")
        self.assertEqual(next(records(self.local))["qa_id"], "resumed-P1-01")


class ResumeTests(unittest.TestCase):
    def test_parallel_prompts_defer_only_dependent_images_and_reuse_targets(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(TemporaryDirectory())
        path = Path(directory) / "checkpoint.sqlite3"
        db = stack.enter_context(closing(sqlite3.connect(path)))
        init_database(db, "test")
        data = SimpleNamespace(entities={"e": {"entity_id": "e", "entity_name": "name"}},
                               images={"e": ["a", "b", "c"]}, image=lambda image_id: image_id.encode())
        prompts = {"P1": "{entity_name} {image_id} {kb} {num_generated}",
                   "P2": "{entity_name} {image_id} {kb} {num_questions} {used_targets}",
                   "P3": "{entity_name} {image_id} {kb} {num_questions} {used_targets}"}
        parallel = Barrier(3, timeout=3)
        calls = {prompt: [] for prompt in TASKS}

        def ask(model, effort, message, image, validate, label):
            image_id, prompt = label.split()
            if image_id == "a":
                parallel.wait()
            calls[prompt].append(image_id)
            if label == "b P3" and calls[prompt].count("b") == 1:
                raise GatewayError("bad response")
            if prompt != "P1":
                expected = [prompt + prev for prev in "abc"[:"abc".index(image_id)]]
                self.assertEqual(json.loads(message.split(" ", 4)[4]), expected)
            return [{"target": prompt + image_id}]

        gateways = {p: SimpleNamespace(ask=ask) for p in TASKS}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
        stack.enter_context(patch("generate.image_url", return_value="data:image/png;base64,AA=="))
        errors = stack.enter_context(redirect_stderr(StringIO()))
        stack.enter_context(redirect_stdout(StringIO()))
        args = data, "e", [], path, gateways, prompts, pool
        self.assertEqual(process_entity(*args, verify=False, stop=Event()), 1)
        self.assertEqual(calls, {"P1": list("abc"), "P2": list("abc"), "P3": list("ab")})
        self.assertIn("deferred 1", errors.getvalue())
        self.assertEqual(process_entity(*args, verify=False, stop=Event()), 0)
        self.assertEqual(calls, {"P1": list("abc"), "P2": list("abc"), "P3": list("abbc")})
        self.assertEqual([r["target"] for r in records(db)], [p + image for image in "abc" for p in TASKS])
