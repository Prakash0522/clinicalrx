"""clinical Rx - evaluation of the final model on its held-out test set (run while vLLM serves it on port 8012).
  * Rebuilds the exact held-out conversations that train_v5.py set aside (same seed 42).
  * Reports held-out loss and perplexity from train_v5.log.
  * For each held-out conversation, gives the model the whole dialogue up to the final report,
    lets it write the report, and compares it with the reference report: ROUGE-1/2/L and BLEU-4.
  * Compares the fine-tuned v5 adapter with the plain base model.
Usage:  python eval_final.py   (results -> eval_final_results.json and eval_final_outputs.jsonl)
"""
import json, re, math, random, sys, collections
from concurrent.futures import ThreadPoolExecutor

DATA, LOG, SEED, MAX_TOK = 'Final_Dataset_combined6.jsonl', 'train_ddx6.log', 42, 700
MODELS = {'clinical Rx (fine-tuned)': 'clinical-rx-ddx6'}
DRY = '--dry' in sys.argv
if len(sys.argv) > 1 and not sys.argv[1].startswith('--'): DATA = sys.argv[1]

# ---- same split as train_v5.py: shuffle with seed 42, first 1% (min 100) is held out ----
rows = [json.loads(l)['messages'] for l in open(DATA) if l.strip()]
random.seed(SEED)
order = list(range(len(rows)))
random.shuffle(order)
n_test = max(100, len(rows) // 100)
test = [rows[i] for i in order[:n_test]]
print(f'Held-out test set: {len(test)} of {len(rows)} conversations (never used for training)')

# ---- metrics (plain Python, lowercase word tokens) ----
tok = lambda s: re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())
def ngrams(w, n): return collections.Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
def rouge_n(c, r, n):
    a, b = ngrams(c, n), ngrams(r, n); o = sum((a & b).values())
    if not o: return 0.0
    p, q = o / max(sum(a.values()), 1), o / max(sum(b.values()), 1); return 2 * p * q / (p + q)
def rouge_l(c, r):
    if not c or not r: return 0.0
    prev = [0] * (len(r) + 1)
    for x in c:
        cur = [0]
        for j, y in enumerate(r): cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    l = prev[-1]
    if not l: return 0.0
    p, q = l / len(c), l / len(r); return 2 * p * q / (p + q)
def corpus_bleu(cands, refs):
    match, total, clen, rlen = [0] * 4, [0] * 4, 0, 0
    for c, r in zip(cands, refs):
        clen += len(c); rlen += len(r)
        for n in range(1, 5):
            a, b = ngrams(c, n), ngrams(r, n); match[n - 1] += sum((a & b).values()); total[n - 1] += max(sum(a.values()), 0)
    if min(match) == 0: return 0.0
    logp = sum(math.log(m / t) for m, t in zip(match, total)) / 4
    bp = 1.0 if clen > rlen else math.exp(1 - rlen / max(clen, 1))
    return 100 * bp * math.exp(logp)

SECTIONS = ['PATIENT SUMMARY:', 'CLINICAL IMPRESSION:', 'RECOMMENDED TREATMENT:', 'MEDICATIONS:',
            'WORKOUT AND LIFESTYLE RECOMMENDATIONS:', 'PRECAUTIONS:', 'FOLLOW UP:', 'DISCLAIMER:']

# ---- generation ----
if not DRY:
    from openai import OpenAI
    client = OpenAI(base_url='http://localhost:8012/v1', api_key='none')
def generate(model, msgs):
    if DRY: return msgs[-1]['content']
    r = client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=MAX_TOK)
    return r.choices[0].message.content.strip()

results, outputs = {}, []
refs = [m[-1]['content'] for m in test]
for label, model in MODELS.items():
    with ThreadPoolExecutor(32) as ex:
        cands = list(ex.map(lambda m: generate(model, m[:-1]), test))
    C, R = [tok(x) for x in cands], [tok(x) for x in refs]
    res = {
        'ROUGE-1 F1': 100 * sum(rouge_n(c, r, 1) for c, r in zip(C, R)) / len(C),
        'ROUGE-2 F1': 100 * sum(rouge_n(c, r, 2) for c, r in zip(C, R)) / len(C),
        'ROUGE-L F1': 100 * sum(rouge_l(c, r) for c, r in zip(C, R)) / len(C),
        'BLEU-4 (corpus)': corpus_bleu(C, R),
        'Reports with all 8 sections': sum(all(s in x for s in SECTIONS) for x in cands),
        'Reports naming medications (not "no medications")': sum(('MEDICATIONS:' in x and 'no specific medication' not in x.lower()) for x in cands),
        'Clinical impression matches reference condition': 0,
    }
    for c, ref in zip(cands, refs):
        m = re.search(r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given', ref)
        if m and m.group(1).strip().lower() in c.lower(): res['Clinical impression matches reference condition'] += 1
    results[label] = res
    for i, (m, c) in enumerate(zip(test, cands)): outputs.append({'model': label, 'test_id': i, 'generated': c, 'reference': m[-1]['content']})

# ---- held-out loss / perplexity from the training log ----
loss = {}
try:
    for line in open(LOG):
        a = re.search(r'Held-out loss before training: ([\d.]+)', line)
        b = re.search(r'epoch (\d+) done \| held-out loss ([\d.]+)', line)
        if a: loss['before training'] = float(a.group(1))
        if b: loss[f'after epoch {b.group(1)}'] = float(b.group(2))
except FileNotFoundError:
    pass

print('\n=== Held-out loss and perplexity (assistant tokens only) ===')
for k, v in loss.items(): print(f'  {k:20s} loss {v:.4f}   perplexity {math.exp(v):.2f}')
print(f'\n=== Report generation on {len(test)} held-out conversations ===')
keys = list(next(iter(results.values())).keys())
for k in keys:
    print(f'  {k:52s}' + ''.join(f'{lab[:28]:>30s}: {results[lab][k]:7.2f}' if isinstance(results[lab][k], float) else f'{lab[:28]:>30s}: {results[lab][k]:4d} of {len(test)}' for lab in results))
json.dump({'test_size': len(test), 'loss': loss, 'results': results}, open('eval_final_results.json', 'w'), indent=2)
with open('eval_final_outputs.jsonl', 'w') as f:
    for o in outputs: f.write(json.dumps(o, ensure_ascii=False) + '\n')
print('\nSaved: eval_final_results.json, eval_final_outputs.jsonl')
