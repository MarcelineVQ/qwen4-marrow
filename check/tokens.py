"""Compares our tokenizer with the model's own on text files and on odd made-up text. Needs the package `tokenizers`.
usage: tokens.py MODEL.gguf TOKENIZER.json FILE..."""
import random, subprocess, sys
from tokenizers import Tokenizer
model = sys.argv[1]
own = Tokenizer.from_file(sys.argv[2])
if hasattr(own, 'compile'): own = own.compile()
random.seed(1)
odd = ["'s", "'LL", "'re", "'", ' ', '  ', '\n', '\r\n', '\t', '\u00a0', '\u3000', '\u0085', '1', '٣', '½', 'a', 'Ab', 'é', 'e\u0301', '\u0301', 'ß', '中文', 'こんにちは', '한국어', 'नमस्ते',
       'مرحبا', 'שלום', '🙂', '👩\u200d💻', '🇨🇦', '.', '...', '==', '{', '});', '"', '_', '-', '—', '\u200b', '\u0000', '<', '<|', '<|im_end|>', '<think>', 'the', 'ing', 'X' * 40, '𝔸', '\U000e0041']
texts = {'odd %d' % i: ''.join(random.choices(odd, k=20000)) for i in range(40)}
texts['any character'] = ''.join(chr(c) for c in (random.randrange(0x30000) for _ in range(60000)) if not 0xD800 <= c < 0xE000)
for f in sys.argv[3:]: texts[f] = open(f, encoding='utf8', newline='').read()
total = bad = 0
for what, text in texts.items():
    r = subprocess.run(['build/qwen4-marrow', model, '--tokens'], input=text.encode(), capture_output=True)
    if r.returncode: print(what, 'failed:', r.stderr.decode()[:300]); bad += 1; continue
    ours = [int(x) for x in r.stdout.split(b',')]
    theirs = own.encode(text).ids
    total += len(ours)
    if ours != theirs:
        bad += 1; i = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        print(what, 'differs at token', i, 'ours', ours[i-2:i+6], 'theirs', theirs[i-2:i+6])
    else: print('same', len(ours), what[-50:], r.stderr.decode().split(',')[0], r.stderr.decode().split(' tokens in ')[-1].strip())
print(total, 'tokens,', bad, 'of', len(texts), 'texts differ'); sys.exit(bad > 0)
