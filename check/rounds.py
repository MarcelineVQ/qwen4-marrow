"""Why writing is as fast as it is: words a round and what a round costs, by the length of the conversation. usage: check/rounds.py LOG ...
LOG is what the server or --replay wrote to its error output. A round checks the next word and the guesses after it in one pass; words a second = words a round / its time."""
import collections, re, sys

SERVER = re.compile(r"read (\d+) tokens in \d+ ms and knew (\d+), wrote (\d+) at ([\d.]+) a second \((\d+) of (\d+) guesses right, (\d+) experts brought")
REPLAY = re.compile(r"^turn \d+ at (\d+): ready in .*?, (\d+) words at ([\d.]+) a second.*?, (\d+) experts brought, (\d+) of (\d+) guesses right", re.M)

def rounds(log):
    """For each 50,000 tokens of length, and "all": words a round, tokens checked a round, milliseconds a round, experts fetched a round, words."""
    answers = [(int(n) + int(k), int(w), float(v), int(r), int(g), int(e)) for n, k, w, v, r, g, e in SERVER.findall(log)]
    answers += [(int(at), int(w), float(v), int(r), int(g), int(e)) for at, w, v, e, r, g in REPLAY.findall(log)]
    sums = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0])
    for at, words, speed, right, guessed, fetched in answers:
        if not words or not speed: continue
        for k in (at // 50000, "all"):
            for i, x in enumerate((words, words / speed, right, guessed, fetched)): sums[k][i] += x
    out = {}
    for k in sorted(sums, key=lambda k: (k == "all", 0 if k == "all" else k)):
        words, seconds, right, guessed, fetched = sums[k]; n = max(words - right, 1)
        out[k] = (words / n, 1 + guessed / n, 1000 * seconds / n, fetched / n, words)
    return out

def name(k): return "all" if k == "all" else f"{k * 50}-{k * 50 + 50}K"

if __name__ == "__main__":
    # Two answers with 100 words, 60 of them guessed right, in 1 second each: 40 rounds of 25 ms.
    t = rounds("x: read 9 tokens in 5 ms and knew 1, wrote 100 at 100.0 a second (60 of 80 guesses right, 120 experts brought, all\n"
               "turn 1 at 60000: ready in 5 ms (0 experts placed), 100 words at 100.0 a second, 3 would be another one, 120 experts brought, 60 of 80 guesses right\n")
    assert t[0] == t[1] == (2.5, 3.0, 25.0, 3.0, 100) and t["all"] == (2.5, 3.0, 25.0, 3.0, 200)
    if len(sys.argv) < 2: sys.exit(__doc__)
    for f in sys.argv[1:]:
        print(f"{f}\n| Conversation | Words a second | Words a round | Checked a round | A round, ms | Experts fetched a round | Words |\n|---|---|---|---|---|---|---|")
        for k, (w, c, ms, e, n) in rounds(open(f, errors="replace").read()).items(): print(f"| {name(k)} | {1000 * w / ms:.0f} | {w:.2f} | {c:.2f} | {ms:.1f} | {e:.1f} | {n:,} |")
