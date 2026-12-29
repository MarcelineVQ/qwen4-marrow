"""How fast the server writes when it repeats text of the conversation: check/edit.py FILE [URL] [MODEL]

It asks for FILE with a name changed, for a part of it word for word, and for a new text, which has nothing to copy."""
import hashlib, json, sys, urllib.request
url, model = (sys.argv[2:] + ["http://127.0.0.1:8116"])[0], (sys.argv[3:] + ["Qwen4-35B-A3B-Blood"])[0]
code = open(sys.argv[1]).read()[:7000]
for what, ask in [("edit", "Rename the variable `text` to `source` everywhere in this file, change nothing else, and give the whole file:\n\n" + code),
                  ("repeat", "Repeat the first 40 lines of this file word for word:\n\n" + code),
                  ("new", "Write a story of about 200 words about a clockmaker.")]:
    body = {"model": model, "messages": [{"role": "user", "content": ask}], "temperature": 0, "presence_penalty": 0, "max_tokens": 1200, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    words = r["choices"][0]["message"]["content"]
    print(f"{what}: wrote {r['usage']['completion_tokens']} at {r['timings']['predicted_per_second']} a second, words {hashlib.sha256(words.encode()).hexdigest()[:8]}", flush=True)
