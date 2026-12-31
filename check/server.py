"""Tries a running server: usage: server.py [URL] [MODEL ...]. With models, it also changes to each of them and asks it something."""
import json, sys, time, urllib.request, urllib.error, socket, threading
url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8116"
bad = 0
def check(what, ok, more=""):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", what, more, flush=True)
def ask(path, body=None, raw=None):
    data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    try: return 200, json.load(urllib.request.urlopen(urllib.request.Request(url + path, data), timeout=300))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def stream(body):
    text, thought, calls, end = "", "", [], None
    for line in urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body | {"stream": True, "stream_options": {"include_usage": True}}).encode()), timeout=300):
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:])
        for c in d["choices"]:
            text += c["delta"].get("content") or ""; thought += c["delta"].get("reasoning_content") or ""; end = c["finish_reason"] or end
            for piece in c["delta"].get("tool_calls", []):
                if "id" in piece: calls.append(piece)
                else: calls[piece["index"]]["function"]["arguments"] += piece["function"]["arguments"]
        last = d
    return text, thought, calls, end, last
quiet = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "presence_penalty": 0, "max_tokens": 60}
say = lambda *t: [{"role": "user" if i % 2 == 0 else "assistant", "content": x} for i, x in enumerate(t)]

for what, path, body, raw, code in [("not JSON", "/v1/chat/completions", None, b"{nope", 400), ("no messages", "/v1/chat/completions", {}, None, 400), ("unknown model", "/v1/chat/completions", {"model": "x"}, None, 404),
        ("unknown path", "/v1/nothing", {}, None, 404), ("temperature out of range", "/v1/chat/completions", {"messages": say("a"), "temperature": 900}, None, 400), ("a picture", "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, None, 400),
        ("too long", "/v1/chat/completions", {"messages": say("word " * 500000)}, None, 400)]:
    got = ask(path, body, raw)
    check(what, got[0] == code and "error" in got[1], got[1]["error"]["message"][:90])

fact = "Remember: the code of the blue door is 7431. " + "The sea is calm today and the birds are flying low. " * 60
first = stream({"messages": say(fact + "Say only: understood.")} | quiet)
check("streamed answer", first[3] == "stop" and first[0], repr(first[0]))
talk = say(fact + "Say only: understood.", first[0], "Which code has the blue door? Describe the weather too.")
again = ask("/v1/chat/completions", {"messages": talk} | quiet)[1]
known = again["usage"]["prompt_tokens_details"]["cached_tokens"]
check("continues without reading all again", known > 600, f"knew {known} of {again['usage']['prompt_tokens']}")
same = ask("/v1/chat/completions", {"messages": talk} | quiet)[1]
check("the same request again", same["usage"]["prompt_tokens_details"]["cached_tokens"] == again["usage"]["prompt_tokens"] - 1 and same["choices"] == again["choices"])
other = ask("/v1/chat/completions", {"messages": say("Hi")} | quiet)[1]
check("another conversation starts empty", other["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, repr(other["choices"][0]["message"]["content"]))
fresh = ask("/v1/chat/completions", {"messages": talk} | quiet)[1]
a, b = again["choices"][0]["message"]["content"], fresh["choices"][0]["message"]["content"]
check("the answer after continuing is right", "7431" in a and "7431" in b and fresh["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, f"same words as when read afresh: {a == b}; {a!r}")
tools = [{"type": "function", "function": {"name": "bash", "description": "Run a command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command", "timeout"]}}}]
t = [{"role": "user", "content": "List the files in /tmp with the bash tool, with a timeout of 5."}]
_, thought, calls, end, last = stream({"messages": t, "tools": tools, "temperature": 0, "presence_penalty": 0, "max_tokens": 600})
f = calls[0]["function"] if calls else {"arguments": "{}"}
check("thinks and calls a tool", bool(thought) and end == "tool_calls" and json.loads(f["arguments"]).get("timeout") == 5, json.dumps(f))
if calls:
    t += [{"role": "assistant", "content": "", "reasoning_content": thought, "tool_calls": calls}, {"role": "tool", "tool_call_id": calls[0]["id"], "content": "apple.txt\npear.txt"}]
    text, _, _, end, last = stream({"messages": t, "tools": tools, "temperature": 0, "presence_penalty": 0, "max_tokens": 600})
    check("uses what the tool said", "pear" in text and end == "stop", f"{text!r}, knew {last['usage']['prompt_tokens_details']['cached_tokens']} of {last['usage']['prompt_tokens']}")
check("a conversation that must not be saved goes on, and can be forgotten", ask("/v1/chat/completions", {"messages": talk, "save": False} | quiet)[0] == 200
    and ask("/v1/chat/completions", {"messages": talk, "save": False} | quiet)[1]["usage"]["prompt_tokens_details"]["cached_tokens"] == again["usage"]["prompt_tokens"] - 1
    and ask("/v1/chat/forget", {"messages": talk} | quiet) == (200, {"success": True, "conversations": 0, "pictures": 0}) and ask("/v1/chat/completions", {"messages": talk, "save": 1})[0] == 400
    and ask("/v1/chat/completions", {"messages": talk, "prompt_cache_key": 5})[0] == 400)
check("stops at max_tokens", stream({"messages": say("Count to one hundred."), "max_tokens": 5})[3] == "length")
body = json.dumps({"messages": say("Write a story of a thousand words."), "stream": True}).encode()
s = socket.create_connection((url.split("/")[2].split(":")[0], int(url.rsplit(":", 1)[1])))
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
while b"content" not in s.recv(4096): pass
time.sleep(1); busy = ask("/slots")[1][0]["is_processing"]; s.close(); time.sleep(1)
check("stops when nobody listens", busy and not ask("/slots")[1][0]["is_processing"])
for name in sys.argv[2:]:
    start = time.time()
    code, got = ask("/v1/chat/completions", {"model": name, "messages": say("What is the capital of Australia, and which river runs through Vienna? One sentence.")} | quiet)
    state = [m["id"] for m in ask("/v1/models")[1]["data"] if m["status"]["value"] == "loaded"]
    text = got["choices"][0]["message"]["content"] if code == 200 else str(got)
    check(name, "Canberra" in text and "Danube" in text and state == [name], f"{time.time() - start:.1f} s, {text!r}")
check("unloads", ask("/models/unload?wait=1", {"model": sys.argv[-1] if len(sys.argv) > 2 else None})[0] == 200 and all(m["status"]["value"] == "unloaded" for m in ask("/v1/models")[1]["data"]))
sys.exit(bad > 0)
