"""Everything a change to the engine has to pass, in one command: check/change.py FOLDER BEFORE AFTER [--rounds N] [--only words,speed,server]
BEFORE and AFTER are folders of the project, each with its build/. The card must be free.

words   Once through a long real coding conversation, as the server writes, with guesses. For each measured word: which one would be next, and how likely
        the real one is. One run shows whether the results are the same to the last digit (and if not, whether they got worse, and at what), how fast it
        reads and writes at each length, and that reads of all small sizes work, as the text is cut so. What BEFORE did is kept for the next time.
speed   Both in turns, a few answers of that conversation from saved starts: gains of 1% show. It stops after three rounds or more if the answer is clear. Each round must give the same words again.
server  The unit tests, answers and errors of the server, and a conversation that comes back from disk. If the words differ, also facts hidden in a long text.

FOLDER has `long` and `short`, each with `ids` and `turns` as for --replay, `long/kinds.json` with what each measured word is, and `md` with long texts."""
import collections, hashlib, json, math, os, pathlib, re, shutil, statistics as st, subprocess, sys, time, urllib.request

from rounds import name as length, rounds as by_length

args = sys.argv[1:]
def option(name, other):
    if name not in args: return other
    i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
rounds, only = int(option("--rounds", 6)), option("--only", "words,speed,server").split(",")
if len(args) != 3: sys.exit(__doc__)
data, before, after = (pathlib.Path(a).resolve() for a in args)
# The list isn't in git, so a second folder of the project may not have one.
models = next((t / "models.toml" for t in (after, before, pathlib.Path(__file__).resolve().parents[1]) if (t / "models.toml").exists()), None)
if not models: sys.exit("no models.toml in AFTER or BEFORE")
model = re.search(r'^model *= *"([^"]+)"', models.read_text(), re.M)[1]
bad = []
def say(ok, what):
    print(("ok   " if ok else "BAD  ") + what, flush=True)
    if not ok: bad.append(what)

def replay(tree, folder, how, *turns):
    r = subprocess.run([tree / "build/qwen4-marrow", model, tree / "build/kernels.fatbin", "--replay", folder, how, *turns], capture_output=True, text=True)
    if r.returncode or "\nall: " not in r.stderr: sys.exit(f"{tree.name} failed: {r.stderr[-600:]}")
    return r.stdout, r.stderr

def number(tree):
    h = hashlib.sha256()
    for f in (tree / "build/qwen4-marrow", tree / "build/kernels.fatbin", data / "long/ids", data / "long/turns"): h.update(f.read_bytes())
    return h.hexdigest()[:16]

def long_run(tree):
    kept = data / "results" / number(tree); kept.mkdir(parents=True, exist_ok=True)
    if not (kept / "err").exists():
        out, err = replay(tree, data / "long", "real")
        (kept / "words").write_text(out); (kept / "err").write_text(err)
    return (kept / "words").read_text(), (kept / "err").read_text()

def speeds(err):
    """Words a second by length, and what reads of 1,000 tokens and more took."""
    write, read, end = collections.defaultdict(lambda: [0, 0.0]), [0, 0.0], 0
    for at, ms, n, v in re.findall(r"^turn \d+ at (\d+): ready in (\d+) ms.*?, (\d+) words at ([\d.]+)", err, re.M):
        at, n = int(at), int(n)
        for k in (at // 50000, "all"): write[k][0] += n; write[k][1] += n / float(v)
        if at - end >= 1000: read[0] += at - end; read[1] += int(ms) / 1000
        end = at + n
    return {k: a / b for k, (a, b) in write.items()}, read[0] / read[1]

def words():
    (a, ea), (b, eb) = long_run(before), long_run(after)
    A, B = ([l.split() for l in t.splitlines()] for t in (a, b))
    # The card's scores have about 7 digits. A change in the 12th is only from how --replay makes a chance of them, such as another `exp` in Blood.
    alike = lambda x, y: x[:3] == y[:3] and abs(float(x[3]) - float(y[3])) < 1e-12
    same, rounded = len(A) == len(B) and all(map(alike, A, B)), sum(x != y for x, y in zip(A, B))
    kinds = [(p, k) for p, ks in enumerate(json.loads((data / "long/kinds.json").read_text())) for k in ks]
    if [x[:2] for x in A] != [x[:2] for x in B] or len(kinds) != len(A): sys.exit("the two went through different texts")
    say(same, f"{len(A):,} words: " + ("the same results to the last digit" + (f" ({rounded} chances rounded in another way)" if rounded else "") if same else "the results are NOT the same"))
    if not same:
        rows = collections.defaultdict(list)
        for x, y, (p, k) in zip(A, B, kinds):
            for to in (k, "all"): rows[to].append((p, float(x[3]), float(y[3]), x[1] == x[2], y[1] == y[2], x[2] != y[2]))
        first = next(i for i, (x, y) in enumerate(zip(A, B)) if not alike(x, y))
        print(f"     first difference at measured word {first}, in part {A[first][0]}")
        for k, r in rows.items():
            parts = collections.defaultdict(lambda: [0.0, 0])
            for x in r: parts[x[0]][0] += x[2] - x[1]; parts[x[0]][1] += 1
            d = sum(v for v, _ in parts.values()) / len(r)
            # Words of one part go together, so the parts are what is counted. A few of them say nothing.
            e = 2 * math.sqrt(sum((v - d * n) ** 2 for v, n in parts.values())) / len(r)
            print(f"     {k:12} {len(r):6} words, the real one is first {100 * st.mean(x[3] for x in r):.2f}% -> {100 * st.mean(x[4] for x in r):.2f}%, "
                  f"log chance {d:+.4f} (give or take {e:.4f}){'  WORSE' if d + e < 0 and len(parts) >= 10 else ''}, another one first in {100 * st.mean(x[5] for x in r):.2f}%")
            if k == "all": say(d + e >= 0, "not worse at the real words")
    rooms = [(re.findall(r"^room for (\d+) experts", e, re.M) or ["?"])[0] for e in (ea, eb)]
    print(f"     experts that fitted on the card: {rooms[0]} and {rooms[1]}" + ("" if rooms[0] == rooms[1] != "?" else ". NOT ALIKE or not known, so the speeds below say little"))
    (wa, ra), (wb, rb) = speeds(ea), speeds(eb)
    print("     one run each: writing " + ", ".join(f"{'all' if k == 'all' else f'{k * 50}-{k * 50 + 50}K'} {wa[k]:.0f} -> {wb[k]:.0f}" for k in wa) + f"; reading {ra:.0f} -> {rb:.0f} tokens a second")
    # Whether a change in speed comes from better guesses or from cheaper rounds.
    x, y = by_length(ea), by_length(eb)
    for k in x: print(f"     {length(k):9} words a round {x[k][0]:.2f} -> {y[k][0]:.2f}, a round {x[k][2]:.1f} -> {y[k][2]:.1f} ms, experts fetched a round {x[k][3]:.1f} -> {y[k][3]:.1f}")
    return same

def gains(a, b): return [100 * (y[0] / x[0] - 1) for x, y in zip(a, b)]

def unsure(d):
    """How far off the mean may be, in 95 of 100 cases. Few runs say little about how much they differ, so the factor is larger for them (Student's t)."""
    return {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}.get(len(d), 2.4) * st.stdev(d) / len(d) ** .5 if len(d) > 1 else 99

def speed():
    if not (data / "short/room").exists():
        print("     saving the starts, once"); replay(before, data / "short", "words")
    got, seen = {before: [], after: []}, {before: set(), after: set()}
    for r in range(rounds + 1):
        for t in ((before, after) if r % 2 else (after, before)):
            out, err = replay(t, data / "short", "real")
            seen[t].add(hashlib.sha256(out.encode()).hexdigest())
            ready = sum(int(x) for x in re.findall(r"ready in (\d+) ms", err))
            if r: got[t].append((float(re.search(r"^all: .* at ([\d.]+)", err, re.M)[1]), ready))
        d = gains(got[before], got[after])
        if r >= 3 and abs(st.mean(d)) > unsure(d): break
    say(all(len(s) == 1 for s in seen.values()), f"each version gave the same results in all {len(d) + 1} runs")
    e = unsure(d)
    print(f"     writing {st.mean(x[0] for x in got[before]):.1f} -> {st.mean(x[0] for x in got[after]):.1f} words a second: {st.mean(d):+.2f}% (give or take {e:.2f}), faster in {sum(x > 0 for x in d)} of {len(d)}")
    say(st.mean(d) + e >= 0, "not slower at writing")

def server(same):
    env = os.environ | {"BLOOD_JOBS": "2"}
    r = subprocess.run(["blood", "test"], cwd=after, env=env, capture_output=True, text=True); say(r.returncode == 0, "unit tests: " + (r.stdout + r.stderr).strip().splitlines()[-1])
    talks, url = data / "talks", "http://127.0.0.1:8117"
    shutil.rmtree(talks, ignore_errors=True)
    def ask(path, body=None): return urllib.request.urlopen(urllib.request.Request(url + path, body), timeout=90).read()
    def start():
        p = subprocess.Popen([after / "build/qwen4-marrow", "--serve", models, after / "build/kernels.fatbin", "8117", "1800", talks], stdout=subprocess.DEVNULL, stderr=open(data / "server.log", "a"))
        for _ in range(80):
            try: ask("/health"); return p
            except OSError: time.sleep(0.25)
        p.kill(); sys.exit("the server doesn't start")
    def run(name, *more):
        r = subprocess.run([sys.executable, after / "check" / name, *map(str, more)], capture_output=True, text=True)
        wrong = [l for l in (r.stdout + r.stderr).splitlines() if not l.startswith("ok")]
        say(r.returncode == 0, f"{name} {' '.join(str(m) for m in more[2:])}" + ("" if r.returncode == 0 else ": " + " | ".join(wrong)[:600]))
    p = start()
    try:
        run("server.py", url)
        if not same:
            for n in (20000, 100000): run("long.py", data / "md", n, url)
        run("talks.py", url, data / "md", 40000, "save")
        # Unloading waits until the conversation is saved.
        ask("/models/unload?wait=1", b"{}"); p.terminate(); p.wait(); p = start()
        run("talks.py", url, data / "md", 40000, "load")
        ask("/models/unload?wait=1", b"{}")
    finally: p.terminate(); p.wait(); shutil.rmtree(talks, ignore_errors=True)

same = False
for name in ("words", "speed", "server"):
    if name in only:
        at = time.time(); print(f"== {name}", flush=True)
        if name == "words": same = words()
        elif name == "speed": speed()
        else: server(same)
        print(f"     took {time.time() - at:.0f} s", flush=True)
print("PASSED" if not bad else f"{len(bad)} BAD: " + "; ".join(bad))
sys.exit(bool(bad))
