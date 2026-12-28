"""Provider contract checks using synthetic wire fixtures. No sockets or keys."""

import io
import json
from unittest import TestCase
from unittest.mock import patch

from cc import providers as p


class Response(io.BytesIO):
    def __init__(self, data, status=200, mime="application/json"):
        super().__init__(data if isinstance(data, bytes) else json.dumps(data).encode())
        self.status, self.mime = status, mime

    def getheader(self, name, default):
        return self.mime


class ProviderTests(TestCase):
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]

    def setUp(self):
        connect = patch.object(p, "HTTPSConnection")
        self.addCleanup(connect.stop)
        self.conn = connect.start().return_value
        self.config = {
            "base_url": "https://unit.invalid/v1/",
            "api_key": "sensitive",
            "model": "test-model",
            "provider": "openai",
        }

    def submit(self, response, **options):
        self.conn.getresponse.return_value = response
        result = p.call(dict(self.config, **options), self.messages, 1234)
        _, self.path, raw, self.headers = self.conn.request.call_args.args
        self.body = json.loads(raw)
        self.assertNotIn("sensitive", self.path)
        self.assertNotIn(b"sensitive", raw)
        return result

    def test_chat(self):
        wire = {
            "choices": [{"message": {"content": "答复 sensitive"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 20,
                "prompt_cache_hit_tokens": 5,
                "completion_tokens": 18,
                "completion_tokens_details": {"reasoning_tokens": 9},
            },
        }
        r = self.submit(Response(wire), token_param="max_completion_tokens")
        self.assertEqual(self.path, "/v1/chat/completions")
        self.assertEqual(self.headers["Authorization"], "Bearer sensitive")
        self.assertEqual(self.body["max_completion_tokens"], 1234)
        self.assertNotIn("max_tokens", self.body)
        self.assertNotIn("temperature", self.body)
        self.assertEqual(r["text"], "答复 [redacted]")
        self.assertEqual((r["first_ms"], r["reasoning_tokens"], r["cached_tokens"]), (None, 9, 5))

    def test_stream(self):
        lines = [
            b": hello",
            b'data: {"choices":[{"delta":{"reasoning_content":"private"}}]}',
            b'data: {"choices":[{"delta":{"content":"a"}}]}',
            b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}]}',
            b'data: {"choices":[],"usage":{"prompt_tokens":40,"prompt_tokens_details":{"cached_tokens":9}}}',
            b"data: [DONE]",
        ]
        r = self.submit(
            Response(b"\r\n\r\n".join(lines), mime="text/event-stream; charset=utf-8"), stream=True
        )
        self.assertTrue(self.body["stream_options"]["include_usage"])
        self.assertEqual(r["text"], "ab")
        self.assertEqual((r["prompt_tokens"], r["cached_tokens"]), (40, 9))
        self.assertGreaterEqual(r["latency_ms"], r["first_ms"])

    def test_no_fake_first_token(self):
        wire = b'data: {"choices":[{"delta":{"reasoning":"private"},"finish_reason":"length"}]}\n\ndata: [DONE]'
        r = self.submit(Response(wire, mime="text/event-stream"), stream=True)
        self.assertEqual((r["text"], r["finish_reason"], r["first_ms"]), ("", "length", None))

    def test_responses(self):
        wire = {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {"type": "reasoning"},
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "x"},
                        {"type": "output_text", "text": "y"},
                    ],
                },
            ],
            "usage": {
                "input_tokens": 9,
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 5},
            },
        }
        r = self.submit(Response(wire), provider="responses", stream=True)
        self.assertEqual(self.path, "/v1/responses")
        self.assertEqual(self.body["max_output_tokens"], 1234)
        self.assertFalse(self.body["store"])
        self.assertEqual((r["text"], r["reasoning_tokens"], r["finish_reason"]), ("xy", 5, "length"))

    def test_anthropic(self):
        wire = {
            "stop_reason": "end_turn",
            "content": [{"type": "thinking"}, {"type": "text", "text": "done"}],
            "usage": {"input_tokens": 5, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 3},
        }
        r = self.submit(Response(wire), provider="anthropic", temperature=0)
        self.assertEqual(self.path, "/v1/messages")
        self.assertEqual(self.headers["x-api-key"], "sensitive")
        self.assertEqual(self.body["system"], "sys")
        self.assertEqual(self.body["messages"], self.messages[1:])
        self.assertEqual(
            (r["text"], r["prompt_tokens"], r["cached_tokens"], r["finish_reason"]),
            ("done", 10, 3, "stop"),
        )

    def test_gemini(self):
        wire = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": "ignore", "thought": True}, {"text": "ok"}]},
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 23,
                "thoughtsTokenCount": 5,
                "candidatesTokenCount": 2,
            },
        }
        r = self.submit(Response(wire), provider="gemini", temperature=0)
        self.assertEqual(self.path, "/v1/models/test-model:generateContent")
        self.assertEqual(self.headers["x-goog-api-key"], "sensitive")
        self.assertEqual(self.body["generationConfig"], {"maxOutputTokens": 1234, "temperature": 0})
        self.assertEqual((r["text"], r["completion_tokens"], r["reasoning_tokens"]), ("ok", 7, 5))
        r = self.submit(Response({"promptFeedback": {"blockReason": "SAFETY"}}), provider="gemini")
        self.assertEqual(r["finish_reason"], "filtered")

    def test_http_status_no_redirect_or_retry(self):
        for status, expected in [
            (302, "http"),
            (401, "auth"),
            (429, "rate_limit"),
            (500, "http"),
            (504, "timeout"),
        ]:
            with self.subTest(status=status), self.assertRaises(p.ProviderError) as err:
                self.submit(Response(b"sensitive details", status=status))
            self.assertEqual(err.exception.kind, expected)
            self.assertNotIn("sensitive", str(err.exception))
        self.assertEqual(self.conn.request.call_count, 5)

    def test_invalid_or_truncated(self):
        for response in [
            Response(b"{"),
            Response({}),
            Response({"error": "sensitive"}),
            Response(b'data: {"choices":[{"delta":{"content":"ok"}}]}', mime="text/event-stream"),
        ]:
            with self.assertRaises(p.ProviderError) as err:
                self.submit(response)
            self.assertEqual(err.exception.kind, "protocol")
            self.assertNotIn("sensitive", str(err.exception))

    def test_socket_errors(self):
        for failure, kind in [
            (TimeoutError(), "timeout"),
            (ConnectionResetError("sensitive"), "network"),
        ]:
            self.conn.request.side_effect = failure
            with self.assertRaises(p.ProviderError) as err:
                self.submit(Response({}))
            self.assertEqual(err.exception.kind, kind)
            self.assertNotIn("sensitive", str(err.exception))

    def test_invalid_addresses(self):
        for url in [
            "ftp://host",
            "http://",
            "https://host?key=sensitive",
            "https://host#foo",
            "https://user:pass@host",
            "https://host:65536",
            "https://x\r\nheader",
            "http://outside",
        ]:
            with self.subTest(url=url), self.assertRaises(p.ProviderError) as err:
                self.submit(Response({}), base_url=url)
            self.assertEqual(err.exception.kind, "config")
        self.conn.request.assert_not_called()
