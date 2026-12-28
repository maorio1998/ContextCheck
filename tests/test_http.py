"""End-to-end smoke test using an ephemeral loopback port and an offline model."""

from http.client import HTTPConnection
import json
import tempfile
import threading
import unittest

from app import Handler, Engine, LoopbackServer


class ApiTests(unittest.TestCase):
    def test_offline_client(self):
        with (
            tempfile.TemporaryDirectory() as d,
            LoopbackServer(("127.0.0.1", 0), Handler) as server,
        ):
            server.engine = Engine(d)
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:

                def request(path, data=None, status=200):
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    conn.request(
                        "POST" if data else "GET",
                        path,
                        json.dumps(data) if data else None,
                        headers={"X-Context-Check": "1", "Content-Type": "application/json"},
                    )
                    response = conn.getresponse()
                    raw = response.read()
                    conn.close()
                    self.assertEqual(response.status, status)
                    return json.loads(raw) if path.startswith("/api") else raw

                for url in ["/", "/style.css", "/app.js", "/icon.svg"]:
                    self.assertTrue(request(url))
                for profile, count in zip(["monitor", "quick", "full", "stress"], [4, 12, 20, 4]):
                    self.assertEqual(len(request("/api/cases?profile=" + profile)), count)
                for query, profile, version, count in (
                    ("?profile=challenge&seed=42", "challenge", "2.0.0", 12),
                    ("", "complete", "3.0.0", 81),
                    ("?profile=repeat&seed=246", "repeat", "3.0.0", 243),
                ):
                    paper = request("/api/paper" + query)
                    self.assertEqual((paper["profile"], paper["version"]), (profile, version))
                    self.assertEqual(len(paper["questions"]), count)
                    for item in paper["questions"]:
                        self.assertEqual(set(item), {"id", "title", "messages", "category", "max_tokens"})
                    ids = [paper["questions"][0]["id"]]
                    if profile == "complete":
                        ids = ["prism_causal", "horizon_reactor"]
                    for cid in ids:
                        submission = dict(
                            profile=profile, version=version, seed=paper["seed"], id=cid, answer="incorrect"
                        )
                        request("/api/grade", dict(submission, version="1.0.0"), status=400)
                        wrong = request("/api/grade", submission)
                        self.assertFalse(wrong["pass"])
                        expected = wrong["expected"]
                        submission["answer"] = expected if isinstance(expected, str) else json.dumps(expected)
                        self.assertTrue(request("/api/grade", submission)["pass"])
                self.assertFalse(request("/api/state")["runs"])
                demo = request("/api/save", dict(name="local", model="test", provider="demo"))
                job = request("/api/run", dict(ids=[demo["id"]], profile="quick"))
                server.engine.process()
                r = request("/api/run?id=" + str(job["ids"][0]))
                self.assertEqual((r["passed"], r["total"]), (9, 12))
                self.assertEqual(request("/api/state")["runs"][0]["id"], r["id"])
            finally:
                server.shutdown()
                thread.join()
                server.engine.close()
