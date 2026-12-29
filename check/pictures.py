#!/usr/bin/env python3
"""Checks what the engine makes of a picture against the same sums done here in 32 bits, as transformers' qwen4_moe does them.

  python3 check/pictures.py PICTURE_PART.gguf PICTURE [MOST_TOKENS]     from the project's folder, after ./build.sh

Needs numpy and Pillow, and minutes for a big picture. Prints how far apart the vectors are."""
import math, struct, subprocess, sys, tempfile, os
import numpy as np
from PIL import Image

def gguf(path):
    f = open(path, 'rb')
    u = lambda c: struct.unpack('<' + c, f.read(struct.calcsize(c)))[0]
    text = lambda: f.read(u('Q')).decode('utf8', 'replace')
    kinds = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def value(t):
        if t == 8: return text()
        if t == 9:
            e, n = u('I'), u('Q')
            return [value(e) for _ in range(n)]
        return u(kinds[t])
    f.read(8); count, keys = u('Q'), u('Q')
    info = {}
    for _ in range(keys):
        k = text(); info[k] = value(u('I'))
    all = {}
    for _ in range(count):
        name = text(); dims = [u('Q') for _ in range(u('I'))]; kind = u('I'); all[name] = (dims[::-1], kind, u('Q'))
    align = info.get('general.alignment', 32)
    base = (f.tell() + align - 1) // align * align
    raw = np.memmap(path, np.uint8, 'r')
    def get(name):
        dims, kind, at = all[name]
        n = math.prod(dims)
        if kind == 0: return np.frombuffer(raw[base + at:base + at + 4 * n], np.float32).reshape(dims)
        assert kind == 30, kind
        return (np.frombuffer(raw[base + at:base + at + 2 * n], np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(dims)
    return get

def sized(w, h, most):
    a, b = max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)
    if a * b > most:
        by = math.sqrt(w * h / most); a, b = max(32, int(w / by / 32) * 32), max(32, int(h / by / 32) * 32)
    elif a * b < 65536:
        by = math.sqrt(65536 / (w * h)); a, b = math.ceil(w * by / 32) * 32, math.ceil(h * by / 32) * 32
    return a, b

def level(x, w, b): return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6) * w + b

def see(get, path, most):
    from scipy.special import erf
    im = Image.open(path).convert('RGBA'); white = Image.new('RGBA', im.size, 'white'); white.alpha_composite(im); im = white.convert('RGB')
    w, h = sized(*im.size, most)
    x = np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255 * 2 - 1
    H, W = h // 16, w // 16
    order = [(r + i, c + j) for r in range(0, H, 2) for c in range(0, W, 2) for i in range(2) for j in range(2)]
    x = np.stack([x[r * 16:r * 16 + 16, c * 16:c * 16 + 16].transpose(2, 0, 1).ravel() for r, c in order])
    k = (get('v.patch_embd.weight') + get('v.patch_embd.weight.1')).reshape(1152, 768)
    x = x @ k.T + get('v.patch_embd.bias')
    at, table = np.array(order), get('v.position_embd.weight').reshape(48, 48, 1152)
    y, z = at[:, 0] * 47 / (H - 1), at[:, 1] * 47 / (W - 1)
    y0, z0 = y.astype(int), z.astype(int); y1, z1 = np.minimum(y0 + 1, 47), np.minimum(z0 + 1, 47); y, z = (y - y0)[:, None], (z - z0)[:, None]
    x = (x + (table[y0, z0] * (1 - z) + table[y0, z1] * z) * (1 - y) + (table[y1, z0] * (1 - z) + table[y1, z1] * z) * y).astype(np.float32)
    f = 1e4 ** (-np.arange(18) / 18)
    angle = np.concatenate([at[:, :1] * f, at[:, 1:] * f], 1); angle = np.concatenate([angle, angle], 1)[:, None]
    c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    turn = lambda v: v * c + np.concatenate([-v[..., 36:], v[..., :36]], -1) * s
    n = len(x)
    for l in range(27):
        g = lambda name: get(f'v.blk.{l}.{name}')
        q = level(x, g('ln1.weight'), g('ln1.bias')) @ g('attn_qkv.weight').T + g('attn_qkv.bias')
        q, k, v = q.reshape(n, 3, 16, 72).transpose(1, 0, 2, 3); q, k = turn(q), turn(k)
        out = np.empty((n, 16, 72), np.float32)
        for i in range(16):
            a = q[:, i] @ k[:, i].T / math.sqrt(72); a = np.exp(a - a.max(1, keepdims=True)); out[:, i] = a / a.sum(1, keepdims=True) @ v[:, i]
        x = x + out.reshape(n, 1152) @ g('attn_out.weight').T + g('attn_out.bias')
        a = level(x, g('ln2.weight'), g('ln2.bias')) @ g('ffn_up.weight').T + g('ffn_up.bias')
        a = 0.5 * a * (1 + np.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a ** 3)))
        x = x + a @ g('ffn_down.weight').T + g('ffn_down.bias')
    x = level(x, get('v.post_ln.weight'), get('v.post_ln.bias')).reshape(n // 4, 4608) @ get('mm.0.weight').T + get('mm.0.bias')
    return (0.5 * x * (1 + erf(x / math.sqrt(2)))).astype(np.float32) @ get('mm.2.weight').T + get('mm.2.bias'), (W // 2, H // 2)

if __name__ == '__main__':
    part, picture, most = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4096
    want, size = see(gguf(part), picture, most * 1024)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'out')
        print(subprocess.run(['build/qwen4-marrow', '--see', part, 'build/kernels.fatbin', picture, out, str(most)], check=True, capture_output=True, text=True).stderr.strip())
        got = np.fromfile(out, np.float32).reshape(-1, 2048)
    assert got.shape == want.shape, (got.shape, want.shape)
    far = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
    same = (got * want).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(want, axis=1)
    print(f'{size[0]} x {size[1]} = {len(want)} tokens; apart by {np.median(far):.2%} in the middle, {far.max():.2%} at most; {(same < 0.999).sum()} less than 99.9% alike, the least {same.min():.4f}')
    # A few small vectors depend a lot on rounding: 16-bit numbers as the model has them (bf16) move 7% of a photo's below 99.9%, one of them to 69%.
    sys.exit(0 if np.median(far) < 0.005 and (same < 0.999).mean() < 0.04 else 1)
