#!/usr/bin/env python3
"""What happens after a program shortened a conversation, through a running server with a conversation folder of its own: after.py URL MODEL PICTURE.png.
A long beginning (the first time not known, if the folder is empty) stays, all after it is new, and pictures from before come again. The second and third time the beginning and the pictures must not
be read or looked at again, and the answers must be right and the same as when everything is read again."""
import base64, json, pathlib, sys, time, urllib.request
url, model, picture = sys.argv[1], sys.argv[2], base64.b64encode(open(sys.argv[3], "rb").read()).decode()
here = pathlib.Path(__file__).resolve().parent.parent
rules = "You help with this program. Its text:\n" + (here / "model.blood").read_text()[:42000]
bad = 0

def ask(about, code, pictures=2, cache=True):
    content = [{"type": "text", "text": f"Summary of our work so far: {about} " + (here / about).read_text()[:9000] + f"\nThe code word is {code}."}]
    content += [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}}] * pictures
    content.append({"type": "text", "text": "What is the code word, and which number stands after the word 'line' in the first line of the picture? Answer with just the two: WORD, NUMBER."})
    body = {"model": model, "temperature": 0, "max_tokens": 160, "cache_prompt": cache, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": rules}, {"role": "user", "content": content}]}
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode()), timeout=300))
    knew, all_, text = r["usage"]["prompt_tokens_details"]["cached_tokens"], r["usage"]["prompt_tokens"], r["choices"][0]["message"]["content"]
    print(f"{time.time() - t:6.1f} s, knew {knew} of {all_}: {text!r}", flush=True)
    return time.time() - t, knew, text

def check(what, ok):
    global bad
    bad += not ok; print("ok " if ok else "BAD", what, flush=True)

one = ask("serve.blood", "MAPLE")
two = ask("talks.blood", "BIRCH")
three = ask("prompt.blood", "CEDAR")
again = ask("prompt.blood", "CEDAR", cache=False)
check("the right words and numbers", all(w in a[2] and "0" in a[2] for a, w in ((one, "MAPLE"), (two, "BIRCH"), (three, "CEDAR"), (again, "CEDAR"))))
check("the third knew the beginning", three[1] > 8192)
check("the same answer as when all is read again", three[2] == again[2])
sys.exit(bad > 0)
