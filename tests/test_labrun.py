"""Tests for the toolkit, stdlib only.

    python3 -m unittest discover -s tests -v

Every test that talks to a server talks to a mock in this file, so the suite
runs with no model, no GPU, and no network. The point is not coverage. The
point is that a receipt is written, its hash can be checked with sha256sum,
and a server that sends no usage block fails loudly instead of guessing.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import labrun


class Handler(BaseHTTPRequestHandler):
    # HTTP/1.0 so the connection closes when the response ends; chunked keep-alive
    # in a test mock is a source of resets that have nothing to do with the code
    protocol_version = "HTTP/1.0"
    send_usage = True

    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        prompt = "".join(m.get("content", "") for m in req.get("messages", []))
        ptok = max(1, int(len(prompt) / 3.6))
        ctok = min(req.get("max_tokens", 8), 8)

        events = [{"choices": [{"delta": {"content": "tok "}}]} for _ in range(ctok)]
        if self.send_usage:
            events.append({"choices": [], "usage": {"prompt_tokens": ptok, "completion_tokens": ctok,
                                                    "total_tokens": ptok + ctok,
                                                    "prompt_tokens_details": {"cached_tokens": 0}}})
        body = "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body.encode())))
        self.end_headers()
        self.wfile.write(body.encode())
        self.wfile.flush()


def serve(send_usage=True):
    handler = type("H", (Handler,), {"send_usage": send_usage})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def load_receipt(outdir):
    name = [f for f in os.listdir(outdir) if f.endswith(".json")][0]
    path = os.path.join(outdir, name)
    with open(path, encoding="utf-8") as fh:
        return name, json.load(fh)


def run(args, outdir):
    env = dict(os.environ)
    env.pop("LABRUN_API_KEY", None)
    return subprocess.run([sys.executable, os.path.join(ROOT, "labrun.py"), "--out", outdir] + args,
                          cwd=ROOT, capture_output=True, text=True, timeout=300, env=env)


class FillerTest(unittest.TestCase):
    def test_contexts_do_not_share_a_prefix(self):
        a = labrun.filler(4096, 4096 * 64 + 1, 1.86)
        b = labrun.filler(8192, 8192 * 64 + 1, 1.86)
        self.assertFalse(b.startswith(a), "a longer prompt must not begin with a shorter one")

    def test_repeats_do_not_share_a_prefix(self):
        a = labrun.filler(4096, 4096 * 64 + 1, 1.86)
        b = labrun.filler(4096, 4096 * 64 + 2, 1.86)
        self.assertFalse(b.startswith(a), "repeats must differ from the first line")


class ReceiptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.base = serve(True)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_receipt_is_written_and_hash_matches_the_file(self):
        with tempfile.TemporaryDirectory() as out:
            r = run(["--base-url", self.base, "--model", "mock", "--contexts", "512",
                     "--max-tokens", "8", "--label", "t"], out)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            name, receipt = load_receipt(out)
            self.assertEqual(len([f for f in os.listdir(out) if f.endswith(".json")]), 1)
            log_path = os.path.join(out, name.replace(".json", ".jsonl"))
            import hashlib
            with open(log_path, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            self.assertEqual(digest, receipt["log_sha256"],
                             "sha256sum of the log must equal the recorded hash")
            self.assertTrue(receipt["runs"][0].get("decode_tps") is not None)

    def test_concurrency_run_completes(self):
        with tempfile.TemporaryDirectory() as out:
            r = run(["--base-url", self.base, "--model", "mock", "--contexts", "512",
                     "--concurrency", "1", "2", "--max-tokens", "8", "--label", "c"], out)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            _, receipt = load_receipt(out)
            self.assertEqual(len(receipt["concurrency"]), 2)
            self.assertIn("aggregate_tps", receipt["concurrency"][0])

    def test_cached_tokens_are_recorded(self):
        with tempfile.TemporaryDirectory() as out:
            r = run(["--base-url", self.base, "--model", "mock", "--contexts", "512",
                     "--max-tokens", "8", "--label", "k"], out)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            _, receipt = load_receipt(out)
            self.assertEqual(receipt["runs"][0]["cached_tokens"], 0)


class MissingUsageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.base = serve(False)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_server_without_usage_fails_loudly(self):
        with tempfile.TemporaryDirectory() as out:
            r = run(["--base-url", self.base, "--model", "mock", "--contexts", "512",
                     "--max-tokens", "8", "--label", "m"], out)
            self.assertNotEqual(r.returncode, 0, "a missing usage block must not be papered over")
            self.assertIn("usage", r.stderr.lower())

    def test_allow_estimate_opts_in_and_says_so(self):
        with tempfile.TemporaryDirectory() as out:
            r = run(["--base-url", self.base, "--model", "mock", "--contexts", "512",
                     "--max-tokens", "8", "--label", "e", "--allow-estimate"], out)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            _, receipt = load_receipt(out)
            self.assertEqual(receipt["runs"][0]["prompt_tokens_source"], "estimate")


if __name__ == "__main__":
    unittest.main()
