# Copyright (c) Panocular AI.
"""A deterministic stand-in for an OpenAI-compatible endpoint (stdlib only).

Serves POST /v1/chat/completions (streamed or not) on 127.0.0.1 and appends one JSON
line per request to --log: method, path, headers (Authorization cut to its scheme, plus
the token's first 4 characters as ``_token_prefix``) and the body.

Replies, from the last user message:
  "What is A + B?"  -> A+B, except A % 3 == 0 -> A+B+1 (wrong on purpose)
  contains FLAKY    -> HTTP 500 for the first --flaky-failures such requests, then normal;
                       with --fail-cycle N, also 500 except for every Nth such request
  contains SLOW     -> sleeps --slow seconds, then answers
  contains TRUNC    -> answers with finish_reason "length"
  tools get_weight/submit_total present -> plays examples/rl_tool_agent's parcel loop
Every chat completion first waits --delay seconds.
"""

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
ARGS = None
FLAKY_SEEN = [0]
TO_KG = {"kg": 1.0, "g": 0.001, "lb": 0.4536}


def log(entry):
    with LOCK, open(ARGS.log, "a") as f:
        f.write(json.dumps(entry) + "\n")


def text_of(content):
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content or [] if isinstance(p, dict))


def parcel_turn(messages):
    """One turn of the parcel agent: look every parcel up, then submit the total."""
    user = next(text_of(m["content"]) for m in messages if m["role"] == "user")
    ids = re.findall(r"P-\d{4}", user)
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if not results:
        return None, [("get_weight", {"parcel_id": pid}) for pid in ids]
    if not any(r.get("status") == "recorded" for r in results):
        total = sum(r["weight"] * TO_KG[r["unit"]] for r in results if "weight" in r)
        return None, [("submit_total", {"total_kg": round(total, 3)})]
    return "Submitted the total.", []


def answer(body):
    """(status, content, tool_calls, finish_reason)."""
    messages = body.get("messages", [])
    tools = {t.get("function", {}).get("name") for t in body.get("tools") or []}
    if {"get_weight", "submit_total"} <= tools:
        content, calls = parcel_turn(messages)
        tool_calls = [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls)
        ]
        return 200, content, tool_calls, "tool_calls" if tool_calls else "stop"
    last = text_of(next((m["content"] for m in reversed(messages) if m["role"] == "user"), ""))
    if "FLAKY" in last:
        with LOCK:
            FLAKY_SEEN[0] += 1
            failing = (FLAKY_SEEN[0] <= ARGS.flaky_failures
                       or bool(ARGS.fail_cycle and FLAKY_SEEN[0] % ARGS.fail_cycle))
        if failing:
            return 500, "stand-in endpoint: forced 500", [], None
    if "SLOW" in last:
        time.sleep(ARGS.slow)
    m = re.search(r"What is (\d+) \+ (\d+)\?", last)
    if not m:
        return 200, "I do not know.", [], "stop"
    a, b = int(m[1]), int(m[2])
    value = a + b + (1 if a % 3 == 0 else 0)
    return 200, f"The answer is {value}", [], "length" if "TRUNC" in last else "stop"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _log(self, body):
        headers = dict(self.headers.items())
        for k in list(headers):
            if k.lower() == "authorization":
                scheme, _, token = headers[k].partition(" ")
                headers[k] = scheme + " <redacted>"
                headers["_token_prefix"] = token[:4]
        log({"t": time.time(), "method": self.command, "path": self.path,
             "headers": headers, "body": body})

    def _json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._log(None)
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            body = {"_raw": raw.decode(errors="replace")}
        self._log(body)
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        time.sleep(ARGS.delay)
        status, content, tool_calls, finish = answer(body)
        if status != 200:
            return self._json(status, {"error": {"message": content, "type": "stub"}})
        model = body.get("model", "")
        prompt_tokens = sum(len(text_of(m.get("content")).split()) for m in body.get("messages", []))
        completion_tokens = len((content or "").split()) + 5 * len(tool_calls)
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                 "total_tokens": prompt_tokens + completion_tokens}
        cid, created = f"chatcmpl-stub{int(time.time() * 1000)}", int(time.time())
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if not body.get("stream"):
            return self._json(200, {"id": cid, "object": "chat.completion", "created": created,
                                    "model": model, "usage": usage, "choices": [
                                        {"index": 0, "message": message, "finish_reason": finish}]})
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()

        def chunk(delta, finish_reason=None):
            obj = {"id": cid, "object": "chat.completion.chunk", "created": created,
                   "model": model, "choices": [{"index": 0, "delta": delta,
                                                "finish_reason": finish_reason}]}
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        chunk({"role": "assistant", "content": ""})
        for word in (content or "").split(" "):
            if word:
                chunk({"content": word + " "})
        for i, tc in enumerate(tool_calls):
            chunk({"tool_calls": [{"index": i, **tc}]})
        chunk({}, finish)
        if (body.get("stream_options") or {}).get("include_usage"):
            obj = {"id": cid, "object": "chat.completion.chunk", "created": created,
                   "model": model, "choices": [], "usage": usage}
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass  # a client that hung up mid-reply (an interrupted run) is not news


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--delay", type=float, default=0.0)
    p.add_argument("--slow", type=float, default=5.0)
    p.add_argument("--flaky-failures", type=int, default=3)
    p.add_argument("--fail-cycle", type=int, default=0)
    ARGS = p.parse_args()
    Server(("127.0.0.1", ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
