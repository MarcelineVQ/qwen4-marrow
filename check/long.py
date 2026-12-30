"""Hides facts in a long text and asks a running server for them. usage: long.py FOLDER_WITH_MARKDOWN TOKENS [URL] [MODEL] [--fresh]
With --fresh everything is read, even if the conversation is on disk: for changes to how the engine reads. Then it asks for three longer answers in the same conversation, which should only read what is new."""
import json, pathlib, sys, time, urllib.error, urllib.request
fresh = "--fresh" in sys.argv
if fresh: sys.argv.remove("--fresh")
folder, tokens = sys.argv[1], int(sys.argv[2])
url = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8116"
text = "\n\n".join(p.read_text(errors="replace") for p in sorted(pathlib.Path(folder).rglob("*.md")))
size = int(tokens * 3.6)
def ask(messages, most):
    body = {"messages": messages, "max_tokens": most, "temperature": 0, "presence_penalty": 0, "cache_prompt": not (fresh and len(messages) == 1), "chat_template_kwargs": {"enable_thinking": False}} | ({"model": sys.argv[4]} if len(sys.argv) > 4 else {})
    start = time.time()
    try: r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode()), timeout=1200))
    except urllib.error.HTTPError as e: sys.exit(e.read().decode())
    u, t = r["usage"], r["timings"]
    print(f"{u['prompt_tokens']} tokens, {u['prompt_tokens_details'].get('cached_tokens', 0)} known: read in {t['prompt_ms'] / 1000:.1f} s, wrote {u['completion_tokens']} at {t['predicted_per_second']:.1f} a second, {time.time() - start:.1f} s in all", flush=True)
    return r["choices"][0]["message"]["content"]
facts = [(0.03, "The keeper of the lighthouse is called Odile Brask.", "Brask"), (0.5, "The door code of the archive is 7431.", "7431"), (0.93, "The ferry to Varnholm leaves at 06:52.", "06:52")]
assert len(text) >= size, f"only {len(text)} characters there"
text = text[:size]
for at, fact, _ in reversed(facts):
    i = text.index("\n", int(size * at)); text = text[:i] + f"\n\n{fact}\n\n" + text[i:]
talk = [{"role": "user", "content": text + "\n\nThree facts in the text above have nothing to do with the rest: the lighthouse keeper's name, the archive's door code, and when the ferry to Varnholm leaves. What are they?"}]
said = ask(talk, 200)
found = [word in said for *_, word in facts]
print("found:", found, repr(said[:300]))
for wish in ("Now write about 600 words on what the text is about.", "Write a small program in the language of the text that counts how often each word comes up in a file, with comments.", "Write a short story about the lighthouse keeper, about 600 words."):
    talk += [{"role": "assistant", "content": said}, {"role": "user", "content": wish}]
    said = ask(talk, 900)
    print(repr(said[:200]), flush=True)
sys.exit(not all(found))
