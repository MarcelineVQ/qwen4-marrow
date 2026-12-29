"""Qwen4 in plain NumPy, slow and exact, to check the engine against. It follows transformers' modeling_qwen4_exp.py.
usage: reference.py PART1.gguf PART2.gguf TOKEN,TOKEN,... [TRACE [BLOCKS [FIRST-LAST]]]
TRACE is what `qwen4 ... COUNT TRACE` wrote. With layers FIRST to LAST, every half layer starts from the engine's own numbers instead of
these, and what it adds is compared; then several of these can run at the same time."""
import sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

T = {t.name: t for f in sys.argv[1:3] for t in GGUFReader(f).tensors}
KV = GGUFReader(sys.argv[1]).fields
ids = [int(x) for x in sys.argv[3].split(',')]
n = len(ids)

def W(name, part=None):
    t = T[name]
    d = t.data if part is None else t.data[part]
    k = t.tensor_type.name
    if k == 'F32': return np.asarray(d, np.float32)
    return dequantize(d, t.tensor_type).astype(np.float32)

sig = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sig(x)
def rms(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w

def hc(st, b, inject=True):
    x = rms(st, W(b + '_norm.weight').reshape(4, 2048))
    both = x.reshape(n, 8192) @ W(b + ('_down_inject' if inject else '_down') + '.weight').T
    up = silu(both[:, :256] / 4) @ W(b + '_up.weight').T
    return (x * sig(up).reshape(n, 4, 2048)).mean(1), 2 * sig(both[:, 256:] / 4)

def rope(x, at=None):  # [n, heads, dim], the first 64 numbers turn
    a = (np.arange(n) if at is None else at)[:, None] * 1e7 ** (-np.arange(32) / 32)
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    y = x.copy()
    y[..., :32] = x[..., :32] * c - x[..., 32:64] * s
    y[..., 32:64] = x[..., 32:64] * c + x[..., :32] * s
    return y

def linear(x, b):
    m = x @ W(b + 'attn_qkv_gate.weight').T
    ba = x @ W(b + 'ssm_beta_alpha.weight').T
    pad = np.vstack([np.zeros((3, 8192), np.float32), m[:, :8192]])
    w = W(b + 'ssm_conv1d.weight')
    c = silu(sum(pad[i:i + n] * w[:, i] for i in range(4)))
    q, k, v = c[:, :2048].reshape(n, 16, 128), c[:, 2048:4096].reshape(n, 16, 128), c[:, 4096:].reshape(n, 32, 128)
    q, k = (z / np.sqrt((z * z).sum(-1, keepdims=True) + 1e-6) for z in (q, k))
    q, k = np.tile(q, (1, 2, 1)) / 128 ** .5, np.tile(k, (1, 2, 1))
    g = np.exp(W(b + 'ssm_a') * np.logaddexp(0, ba[:, 32:] + W(b + 'ssm_dt.bias')))
    beta, S, out = sig(ba[:, :32]), np.zeros((32, 128, 128), np.float32), np.zeros((n, 32, 128), np.float32)
    for t in range(n):
        S = S * g[t][:, None, None]
        S = S + k[t][:, :, None] * ((v[t] - np.einsum('hkv,hk->hv', S, k[t])) * beta[t][:, None])[:, None]
        out[t] = np.einsum('hkv,hk->hv', S, q[t])
    out = rms(out, W(b + 'ssm_norm.weight')) * sig(m[:, 8192:]).reshape(n, 32, 128)
    return out.reshape(n, 4096) @ W(b + 'ssm_out.weight').T

def attention(x, b):
    qg = (x @ W(b + 'attn_q.weight').T).reshape(n, 16, 512)
    q = rope(rms(qg[..., :256], W(b + 'attn_q_norm.weight')))
    k = rope(rms((x @ W(b + 'attn_k.weight').T).reshape(n, 2, 256), W(b + 'attn_k_norm.weight'))).repeat(8, 1)
    v = (x @ W(b + 'attn_v.weight').T).reshape(n, 2, 256).repeat(8, 1)
    s = np.einsum('qhd,khd->hqk', q, k) / 16 + np.triu(np.full((n, n), -np.inf), 1)
    whole = n // 4
    if whole > blocks:
        iq = rope(rms((x @ W(b + 'indexer.q_proj.weight').T).reshape(n, 4, 128), W(b + 'indexer.q_norm.weight')))
        ik = (x @ W(b + 'indexer.k_proj.weight').T)[:whole * 4].reshape(whole, 4, 128).mean(1)
        ik = rope(rms(ik, W(b + 'indexer.k_norm.weight'))[:, None], np.arange(whole) * 4)[:, 0]
        fit = np.maximum(np.einsum('qhd,kd->qhk', iq, ik), 0).sum(1)
        for t in range(n):
            seen = (t + 1) // 4
            for block in np.argsort(-fit[t, :seen], kind='stable')[blocks:]: s[:, t, block * 4:block * 4 + 4] = -np.inf
    p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    return (np.einsum('hqk,khd->qhd', p, v) * sig(qg[..., 256:])).reshape(n, 4096).astype(np.float32) @ W(b + 'attn_output.weight').T

def moe(x, b):
    s = x @ W(b + 'ffn_gate_inp.weight').T
    top = np.argsort(-s, -1, kind='stable')[:, :8]
    p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    y = (silu(x @ W(b + 'ffn_gate_shexp.weight').T) * (x @ W(b + 'ffn_up_shexp.weight').T)) @ W(b + 'ffn_down_shexp.weight').T
    y = y * sig(x @ W(b + 'ffn_gate_inp_shexp.weight').reshape(-1))[:, None]
    for e in np.unique(top):
        t = np.where((top == e).any(-1))[0]
        G, U, D = (W(b + f'ffn_{z}_exps.weight', e) for z in ('gate', 'up', 'down'))
        y[t] += (silu(x[t] @ G.T) * (x[t] @ U.T)) @ D.T * (p[t, e] / p[t[:, None], top[t]].sum(-1))[:, None]
    return y

def recall(st, b):
    get = lambda k: [int(v) for v in KV['qwen4exp.ple.' + k].contents()]
    f, sizes, offs, end = get('layer_multipliers'), get('head_vocab_sizes'), get('head_offsets'), int(KV['qwen4exp.ple.eos_token_id'].contents())
    h, rows = [end, end] + ids, []
    for i in range(2, n + 2):
        one = h[i - 1]; two = end if one == end else h[i - 2]
        a = (h[i] * f[0]) ^ (one * f[1]); c = a ^ (two * f[2])
        rows += [(a if j < 8 else c) % sizes[j] + offs[j] for j in range(16)]
    e = np.stack([W('per_layer_token_embd.weight', slice(r, r + 1))[0] for r in rows]).reshape(n, 2048)
    N = lambda x, k: rms(x.reshape(n, 4, 2048), W(b + k).reshape(4, 2048))
    key, query, val = N(e @ W(b + 'ple_key.weight').T, 'ple_norm_key.weight'), N(st, 'ple_norm_query.weight'), e @ W(b + 'ple_value.weight').T
    g = (key * query).sum(-1) / 2048 ** .5
    y = val[:, None] * sig(np.sqrt(np.maximum(abs(g), 1e-6)) * np.sign(g))[..., None]
    pad = np.vstack([np.zeros((9, 8192), np.float32), N(y, 'ple_norm_conv.weight').reshape(n, 8192)])
    w = W(b + 'ple_conv1d.weight').reshape(8192, 4)
    return y + silu(sum(pad[3 * i:3 * i + n] * w[:, i] for i in range(4))).reshape(n, 4, 2048)

trace = np.memmap(sys.argv[4], np.float32, 'r') if len(sys.argv) > 4 else None
blocks = int(sys.argv[5]) if len(sys.argv) > 5 else 512
first, last = map(int, sys.argv[6].split('-')) if len(sys.argv) > 6 else (0, 39)
forced = len(sys.argv) > 6
def compare(name, before, ours, at):
    if trace is None: return ours
    t = np.array(trace[at:at + ours.size]).reshape(ours.shape)
    print(f'{name:12} relative difference {np.linalg.norm(t - ours) / np.linalg.norm(ours - before if forced else ours):.2e}', flush=True)
    return t if forced else ours

emb = np.stack([W('token_embd.weight', slice(i, i + 1))[0] for i in ids])
st = np.repeat(emb[:, None], 4, 1)
size = st.size
if first: st = np.array(trace[(2 * first - 1) * size:2 * first * size]).reshape(st.shape)
for l in range(first, last + 1):
    old = st
    b = f'blk.{l}.'
    if l == 1: st = st + recall(st, b)
    x, share = hc(st, b + 'hc_attn')
    st = st + (attention if l % 4 == 3 else linear)(x, b)[:, None] * share[..., None]
    old = st = compare(f'{l} attention', old, st.astype(np.float32), 2 * l * size)
    x, share = hc(st, b + 'hc_ffn')
    st = (st + moe(x, b)[:, None] * share[..., None]).astype(np.float32)
    st = compare(f'{l} experts', old, st, (2 * l + 1) * size)
if last < 39: sys.exit()
x, _ = hc(st, 'output_hc', False)
logits = np.concatenate([x[-1] @ W('output.weight', slice(r, r + 8192)).T for r in range(0, 248320, 8192)]).astype(np.float64)
lp = logits - logits.max(); lp -= np.log(np.exp(lp).sum())
print('reference', ' '.join(f'{i}:{lp[i]:.4f}' for i in np.argsort(-lp)[:5]))
