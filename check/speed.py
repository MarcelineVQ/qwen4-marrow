"""How fast the server writes in a long conversation: check/speed.py FOLDER TOKENS [URL] [MODEL]

It reads about TOKENS tokens of the text files in FOLDER, and then answers three more questions, each after the answer before it."""
import json, os, sys, urllib.request
folder, want = sys.argv[1], int(sys.argv[2])
url, model = (sys.argv[3:] + ["http://127.0.0.1:8116"])[0], (sys.argv[4:] + ["Qwen4-35B-A3B-Blood"])[0]
text = ""
for at, _, files in sorted(os.walk(folder)):
    for f in sorted(files):
        if f.endswith((".md", ".blood")) and len(text) < want * 3.3: text += open(os.path.join(at, f), errors="replace").read()
talk = [{"role": "user", "content": text[:int(want * 3.3)] + "\n\nName the three packages above that you find most useful."}]
for more in ["Write a Python function that reads a CSV file and returns the sum of each numeric column, with comments and a small test.",
             "Now tell a story of about 250 words about a lighthouse keeper who learns to program.",
             "Summarize what the text at the start is about, in a list of about ten points.", None]:
    body = {"model": model, "messages": talk, "temperature": 0, "presence_penalty": 0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    t, words = r["timings"], r["choices"][0]["message"]["content"]
    print(f"read {t['prompt_n']} in {t['prompt_ms'] / 1000:.1f} s, wrote {r['usage']['completion_tokens']} at {t['predicted_per_second']} a second: {words[:50]!r}", flush=True)
    talk += [{"role": "assistant", "content": words}, {"role": "user", "content": more}]
