"""A stand-in model provider, and real requests through a running FCC to reach it.

serve PORT           : an OpenAI-compatible provider that echoes, on 127.0.0.1.
check PORT DESKTOP   : every wire API of FCC, both ports, tools, concurrency.

Standard library only; it is started with a Python that FCC does not use.
"""

import concurrent.futures
import http.server
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

MODEL = "test-model"
DIRECT = f"llamacpp/{MODEL}"


# --- the provider -------------------------------------------------------------


def text_of(content):
    if isinstance(content, str):
        return content
    return "\n".join(
        part.get("text", "") for part in content or [] if isinstance(part, dict)
    )


def answer(body):
    """The message a model would send back: an echo, or a call of a tool."""

    last = body["messages"][-1]
    text = text_of(last.get("content"))
    tools = {
        tool["function"]["name"]: tool["function"] for tool in body.get("tools") or []
    }
    if last["role"] == "tool":
        return {"content": f"the tool said: {text}"}
    if "E2E-WEATHER" in text and "get_weather" in tools:
        return {"call": ("get_weather", {"city": "Hà Nội", "days": 3})}
    if "E2E-WRITE " in text and "Write" in tools:
        path, _, rest = text.split("E2E-WRITE ", 1)[1].partition(" ")
        return {"call": ("Write", {"file_path": path, "content": rest.split("\n")[0]})}
    return {"content": f"echo: {text}"}


def chunks(body, reply):
    base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": MODEL}

    def chunk(delta, finish=None):
        return {
            **base,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    yield chunk({"role": "assistant", "content": ""})
    if "call" in reply:
        name, arguments = reply["call"]
        text = json.dumps(arguments, ensure_ascii=False)
        yield chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                    }
                ]
            }
        )
        middle = len(text) // 2
        for part in (text[:middle], text[middle:]):
            yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": part}}]})
        yield chunk({}, "tool_calls")
    else:
        text = reply["content"]
        for start in range(0, len(text), 40):
            yield chunk({"content": text[start : start + 40]})
        yield chunk({}, "stop")
    yield {
        **base,
        "choices": [],
        "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
    }


class Provider(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send_json(
            {"object": "list", "data": [{"id": MODEL, "object": "model", "created": 1}]}
        )

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = answer(body)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for item in chunks(body, reply):
                data = json.dumps(item, ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.close_connection = True
            return
        message = {"role": "assistant", "content": reply.get("content")}
        if "call" in reply:
            name, arguments = reply["call"]
            message["tool_calls"] = [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        self.send_json(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if "call" in reply else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 5,
                    "total_tokens": 12,
                },
            }
        )


def serve(port):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Provider)
    print(f"provider on {port}", flush=True)
    server.serve_forever()


# --- the requests -------------------------------------------------------------

HEADERS = {
    "Content-Type": "application/json",
    "anthropic-version": "2023-06-01",
    "User-Agent": "fcc-e2e",
}


def call(port, path, body=None, timeout=120):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers=HEADERS,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def ask(port, path, body):
    status, text = call(port, path, body)
    assert status == 200, f"HTTP {status}: {text[:300]}"
    return json.loads(text)


def events(port, path, body):
    status, text = call(port, path, body)
    assert status == 200, f"HTTP {status}: {text[:300]}"
    found = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(
            line[5:].lstrip() for line in block.split("\n") if line.startswith("data:")
        )
        if data and data != "[DONE]":
            found.append(json.loads(data))
    assert found, f"no events: {text[:300]}"
    return found


def user(text):
    return [{"role": "user", "content": text}]


def messages(model, text, **more):
    return {"model": model, "max_tokens": 200, "messages": user(text), **more}


def nonce():
    return f"nonce-{uuid.uuid4().hex[:12]}-Tiếng Việt"


def expect(condition, value):
    assert condition, json.dumps(value, ensure_ascii=False)[:400]


def messages_json(port, model):
    word = nonce()
    reply = ask(port, "/v1/messages", messages(model, word))
    text = "".join(block.get("text", "") for block in reply["content"])
    expect(word in text and reply["stop_reason"] == "end_turn", reply)


def messages_stream(port, model):
    word = nonce()
    found = events(port, "/v1/messages", messages(model, word, stream=True))
    kinds = [event["type"] for event in found]
    text = "".join(
        event["delta"].get("text", "")
        for event in found
        if event["type"] == "content_block_delta"
    )
    expect(
        word in text and kinds[0] == "message_start" and kinds[-1] == "message_stop",
        {"kinds": kinds, "text": text},
    )


WEATHER = {
    "name": "get_weather",
    "description": "The weather of a city",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}


def messages_tool(port, model, stream):
    body = messages(model, "E2E-WEATHER please", tools=[WEATHER], stream=stream)
    if stream:
        found = events(port, "/v1/messages", body)
        starts = [
            event["content_block"]
            for event in found
            if event["type"] == "content_block_start"
            and event["content_block"]["type"] == "tool_use"
        ]
        expect(len(starts) == 1, found)
        block = {
            **starts[0],
            "input": json.loads(
                "".join(
                    event["delta"].get("partial_json", "")
                    for event in found
                    if event["type"] == "content_block_delta"
                )
            ),
        }
        stop = [e for e in found if e["type"] == "message_delta"][-1]["delta"]
        reason = stop["stop_reason"]
    else:
        reply = ask(port, "/v1/messages", body)
        (block,) = [b for b in reply["content"] if b["type"] == "tool_use"]
        reason = reply["stop_reason"]
    expect(
        block["name"] == "get_weather"
        and block["input"] == {"city": "Hà Nội", "days": 3}
        and reason == "tool_use",
        {"block": block, "reason": reason},
    )
    word = nonce()
    answered = ask(
        port,
        "/v1/messages",
        {
            "model": model,
            "max_tokens": 200,
            "tools": [WEATHER],
            "messages": [
                *user("E2E-WEATHER please"),
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": block["id"],
                            "name": block["name"],
                            "input": block["input"],
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": word,
                        }
                    ],
                },
            ],
        },
    )
    text = "".join(b.get("text", "") for b in answered["content"])
    expect("the tool said" in text and word in text, answered)


def count_tokens(port, model):
    body = {"model": model, "messages": user("one two three four five")}
    reply = ask(port, "/v1/messages/count_tokens", body)
    expect(reply["input_tokens"] > 3, reply)


def inline_system(port, model):
    body = messages(model, "hello")
    body["messages"].append({"role": "system", "content": "be brief"})
    status, text = call(port, "/v1/messages", body)
    expect(status == 400 and "mid_conversation_system_not_supported" in text, text)


def responses_json(port):
    # By design: Codex and the other Responses clients always stream.
    body = {"model": DIRECT, "input": "hello", "stream": False}
    status, text = call(port, "/v1/responses", body)
    expect(status == 400 and "supports streaming only" in text, text)


def responses_stream(port):
    word = nonce()
    body = {
        "model": DIRECT,
        "stream": True,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": word}]}],
    }
    found = events(port, "/v1/responses", body)
    text = "".join(
        event.get("delta", "")
        for event in found
        if event["type"] == "response.output_text.delta"
    )
    expect(word in text and found[-1]["type"] == "response.completed", found[-1])


def chat_json(port):
    word = nonce()
    reply = ask(port, "/v1/chat/completions", {"model": DIRECT, "messages": user(word)})
    expect(word in reply["choices"][0]["message"]["content"], reply)


def chat_stream(port):
    word = nonce()
    found = events(
        port,
        "/v1/chat/completions",
        {"model": DIRECT, "messages": user(word), "stream": True},
    )
    text = "".join(
        choice["delta"].get("content") or ""
        for event in found
        for choice in event["choices"]
    )
    expect(word in text, text)


def gemini_text(reply):
    return "".join(
        part.get("text", "")
        for candidate in reply.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
    )


def gemini_json(port):
    word = nonce()
    body = {"contents": [{"role": "user", "parts": [{"text": word}]}]}
    reply = ask(port, f"/v1beta/models/{DIRECT}:generateContent", body)
    expect(word in gemini_text(reply), reply)


def gemini_stream(port):
    word = nonce()
    body = {"contents": [{"role": "user", "parts": [{"text": word}]}]}
    found = events(port, f"/v1beta/models/{DIRECT}:streamGenerateContent?alt=sse", body)
    expect(word in "".join(map(gemini_text, found)), found)


def desktop_model(port):
    listed = ask(port, "/v1/models", None)["data"]
    ids = [model["id"] for model in listed]
    expect(bool(ids), listed)
    return ids


def both_ports_at_once(port, desktop, model, desktop_id):
    """Ordinary traffic across both ports once failed between event loops."""

    failures = []

    def one(number):
        try:
            if number % 2:
                messages_stream(desktop, desktop_id)
            else:
                messages_stream(port, model)
        except Exception as error:
            failures.append(f"{number}: {error}")

    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        list(pool.map(one, range(48)))
    expect(not failures, failures[:3])


def admin(port):
    status, text = call(port, "/admin")
    expect(status == 200 and "<html" in text.lower(), text[:200])
    state = ask(port, "/admin/api/status", None)
    expect(state["status"] == "running", state)


def check(port, desktop):
    failures = 0

    def run(name, function, *arguments):
        nonlocal failures
        begun = time.monotonic()
        try:
            function(*arguments)
        except Exception as error:
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}", flush=True)
        else:
            print(f"PASS {name} ({time.monotonic() - begun:.1f} s)", flush=True)

    # The provider was unreachable until now; FCC may still be holding requests.
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            messages_json(port, "claude-sonnet-4-5")
            break
        except Exception as error:
            print(f"waiting: {error}"[:200], flush=True)
            time.sleep(3)
    claude = "claude-sonnet-4-5"
    run("messages", messages_json, port, claude)
    run("messages, stream", messages_stream, port, claude)
    run("messages, direct model", messages_stream, port, DIRECT)
    run("messages, [1m] variant", messages_stream, port, f"{claude}[1m]")
    run("messages, tool", messages_tool, port, claude, False)
    run("messages, tool, stream", messages_tool, port, claude, True)
    run("count tokens", count_tokens, port, claude)
    run("inline system turn is refused", inline_system, port, claude)
    run("responses without streaming are refused", responses_json, port)
    run("responses, stream", responses_stream, port)
    run("chat completions", chat_json, port)
    run("chat completions, stream", chat_stream, port)
    run("gemini", gemini_json, port)
    run("gemini, stream", gemini_stream, port)
    run("admin", admin, port)
    if desktop:
        ids = []
        run("desktop port, models", lambda: ids.extend(desktop_model(desktop)))
        if ids:
            run("desktop port, messages", messages_json, desktop, ids[0])
            run("desktop port, stream", messages_stream, desktop, ids[0])
            run("desktop port, tool, stream", messages_tool, desktop, ids[0], True)
            run("both ports at once", both_ports_at_once, port, desktop, claude, ids[0])
    print(f"probe: {failures} failed", flush=True)
    return failures


def main():
    command, *rest = sys.argv[1:]
    if command == "serve":
        serve(int(rest[0]))
        return 0
    if command == "selftest":
        # The provider alone: the requests below need FCC.
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        chat_json(server.server_address[1])
        chat_stream(server.server_address[1])
        server.shutdown()
        print("selftest ok")
        return 0
    return 1 if check(int(rest[0]), int(rest[1])) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
