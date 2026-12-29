"""Whether long conversations come back from disk as they were. usage: talks.py URL FOLDER [TOKENS] [save | load]
`save` reads a long text and asks about it; `load`, after a restart of the server, asks the same and compares. The answers lie in /tmp/talks-check.json."""
import json, pathlib, sys, time, urllib.request
url, folder, tokens, what = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
text = "\n\n".join(p.read_text(errors="replace") for p in sorted(pathlib.Path(folder).rglob("*.md")))[:int(tokens * 3.6)]
def ask(messages, most=120):
    body = {"messages": messages, "max_tokens": most, "temperature": 0, "presence_penalty": 0, "chat_template_kwargs": {"enable_thinking": False}}
    start = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode()), timeout=1200))
    u = r["usage"]
    knew = u["prompt_tokens_details"]["cached_tokens"]
    print(f"  {u['prompt_tokens']} tokens, {knew} known, {r['timings']['prompt_ms'] / 1000:.1f} s until the first word, {time.time() - start:.1f} s in all", flush=True)
    return r["choices"][0]["message"]["content"], u["prompt_tokens"] - knew
one = [{"role": "user", "content": text + "\n\nWhat is the text above about? Use about 80 words."}]
if what == "save":
    first, _ = ask(one)
    json.dump([first], open("/tmp/talks-check.json", "w"))
    sys.exit()
[first] = json.load(open("/tmp/talks-check.json"))
again, new = ask(one)
print("ok " if new < 5 and again == first else "BAD", "the same question gives the same words after a restart")
ask([{"role": "user", "content": "Say hi."}], 5)
two = one + [{"role": "assistant", "content": first}, {"role": "user", "content": "Which part of it is about pictures?"}]
_, new = ask(two)
print("ok " if new < 400 else "BAD", "a question in between costs no reading again")
again, new = ask(one)
print("ok " if new < 5 and again == first else "BAD", "going back to the first question gives the same words")
_, new = ask(one[:0] + [{"role": "user", "content": one[0]["content"] + " Mention pictures."}])
print("ok " if new < 6000 else "NOTE", f"a changed end of a long message: {new} tokens read")
