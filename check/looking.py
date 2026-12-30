#!/usr/bin/env python3
"""Several pictures in one request, through a running server: looking.py URL MODEL. There must be a sign of life after each picture, the answer must
know their colours in order, and a request that is given up between two pictures must not harm the next one."""
import base64, http.client, json, struct, sys, urllib.parse, zlib
url, model = urllib.parse.urlparse(sys.argv[1]), sys.argv[2]

def png(colour, side=512):
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + bytes(colour) * side) * side
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")

def ask(colours):
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(c)).decode()}} for c in colours]
    content.append({"type": "text", "text": "Name the colour of each picture, in order. Only the colours."})
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": model, "stream": True, "temperature": 0, "max_tokens": 60, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": content}]}), {"Content-Type": "application/json"})
    return c, c.getresponse()

def whole(colours, names, looks=None):
    c, r = ask(colours); signs, text = 0, ""
    for line in r:
        if line.startswith(b": looking"): signs += 1
        if line.startswith(b"data: {"):
            for choice in json.loads(line[6:]).get("choices", []): text += choice["delta"].get("content") or ""
    at = [text.lower().find(n) for n in names]
    ok = signs == (len(colours) if looks is None else looks) and -1 not in at and at == sorted(at)
    print("ok " if ok else "BAD", signs, "signs of life for", len(colours), "pictures;", repr(text)); return ok

red, blue, green = (220, 20, 20), (20, 40, 220), (20, 170, 40)
good = whole([red, blue, green], ["red", "blue", "green"])
c, r = ask([green, red, blue, red, green, blue])
while not r.readline().startswith(b": looking"): pass
r.close(); c.close()  # given up after the first picture
# These were all looked at just now, so it needn't look again.
sys.exit(0 if whole([blue, green, red], ["blue", "green", "red"], 0) and good else 1)
