"""A long conversation of many turns to replay: speed and words after a change, without reading it all again.

check/replay.py make FOLDER TEXTS [URL] [MODEL]   has a running server answer 13 tasks, each after about 8,000 tokens of the texts in TEXTS (~118,000 in all)
check/replay.py look BEFORE AFTER                 compares what two runs of `qwen4-marrow MODEL PROGRAMS --replay FOLDER words` printed

The first --replay reads the conversation and saves a start for each answer in FOLDER (about 4 GB); later ones take only the time of the answers."""
import json, os, sys, urllib.request
ASKS = ["Name the three packages above that you find most useful, and say why.",
    "Write a Python function that reads a CSV file and returns the sum of each numeric column, with comments and a small test.",
    "Which functions in this last part can fail, and with what errors?",
    "Tell a story of about 200 words about a lighthouse keeper who learns to program.",
    "Natalia sold 48 clips in April, and half as many in May. In June she sold 15 more than in April and May together, and a third of June's clips came back. How many did she sell in all, without those that came back? Think step by step.",
    "Summarize this last part in ten points.",
    "Write a test in the style of the code above for one of the functions in this last part.",
    "Explain to a beginner what one function of your choice in this part does.",
    "A train leaves at 9:40 and drives 210 km at 84 km/h, waits 25 minutes, and drives 96 km at 64 km/h. When does it arrive? Think step by step.",
    "Do you see a possible bug or a weak place in this last part? Explain it.",
    "Write a short, friendly email that tells a team about the packages that you saw so far.",
    "Write a Python class for a least-recently-used cache with get and put, and explain how it works.",
    "What did we talk about in this conversation so far? List all tasks that I gave you."]
EACH = 27000

def make(folder, texts, url="http://127.0.0.1:8116", model="Qwen4-35B-A3B-Blood"):
    if os.path.exists(os.path.join(folder, "room")): sys.exit(f"{folder} already has a conversation with its starts")
    def post(path, body):
        body = json.dumps({"model": model, "chat_template_kwargs": {"enable_thinking": False}, **body}).encode()
        return json.load(urllib.request.urlopen(urllib.request.Request(url + path, body, {"Content-Type": "application/json"}), timeout=900))
    text, talk, turns = "", [], []
    for at, _, files in sorted(os.walk(texts)):
        for f in sorted(files):
            if f.endswith((".md", ".blood")) and len(text) < len(ASKS) * EACH: text += open(os.path.join(at, f), errors="replace").read()
    for i, ask in enumerate(ASKS):
        talk.append({"role": "user", "content": text[i * EACH:(i + 1) * EACH] + "\n\n" + ask})
        prompt = post("/apply-template", {"messages": talk})["tokens"]
        r = post("/v1/chat/completions", {"messages": talk, "temperature": 0, "presence_penalty": 0, "max_tokens": 300})
        talk.append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
        turns.append((prompt, r["usage"]["completion_tokens"] - 1))
        print(f"turn {i + 1}: {len(prompt)} tokens, answer {turns[-1][1]}", flush=True)
    ids = post("/apply-template", {"messages": talk + [{"role": "user", "content": "Thanks"}]})["tokens"]
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "turns"), "w") as out:
        for prompt, n in turns:
            # Earlier answers can look a little different to the model than when it wrote them.
            same = next((k for k, (a, b) in enumerate(zip(prompt, ids)) if a != b), len(prompt))
            out.write(f"{same} {n}\n")
    # The same as messages, for other engines.
    with open(os.path.join(folder, "talk.json"), "w") as out: json.dump(talk, out)
    with open(os.path.join(folder, "ids"), "w") as out: out.write(",".join(map(str, ids[:same + n])))

def look(before, after):
    a, b = ([l.split() for l in open(f)] for f in (before, after))
    if [x[:2] for x in a] != [x[:2] for x in b]: sys.exit("these are not the same turns")
    for t in sorted({x[0] for x in a}, key=int) + [None]:
        both = [(x, y) for x, y in zip(a, b) if t in (None, x[0])]
        changed = sum(x[2] != y[2] for x, y in both)
        loss = f", {sum(float(x[3]) - float(y[3]) for x, y in both) / len(both):+.4f} worse at the saved words" if len(a[0]) > 3 and len(b[0]) > 3 else ""
        print(f"{'turn ' + t if t else 'all'}: {changed} of {len(both)} words would be another one ({100 * changed / len(both):.1f}%){loss}")

if len(sys.argv) > 3 and sys.argv[1] == "make": make(*sys.argv[2:])
elif len(sys.argv) == 4 and sys.argv[1] == "look": look(*sys.argv[2:])
else: sys.exit(__doc__)
