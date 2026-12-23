"""Rebuild train_v5.py's micro-batches for the ddx6 run and test candidate --tokens_per_batch / --accum values.
Reads only; writes results/batch_rebuild.json (refuses to overwrite)."""
import json, math, random, sys, time, statistics
from multiprocessing import Pool

PAPER = '/home/pmallikanti/ClinicalRx_final_Paper/'
DATA = PAPER + 'Final_Dataset_DDX.jsonl'
TOK = '/home/pmallikanti/dr_ai/hf_cache/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2'
OUT = PAPER + 'results/batch_rebuild.json'
MAX_LEN, SEED, EPOCHS = 2048, 42, 2.0
LOG = {'examples': 41482, 'train': 41068, 'held_out': 414, 'tokens_total': 35125183, 'median': 860, 'max': 1118,
       'cut': 0, 'trained_tokens': 16167205, 'total_steps': 2242, 'steps_per_epoch': 1121}

tok = None
def init():
    global tok
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)

def encode(msgs):  # same as train_v5.py lines 38-50
    chat = lambda m, gen=False: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=gen)
    full = chat(msgs); spans = []
    for i, m in enumerate(msgs):
        if m['role'] == 'assistant':
            s, e = len(chat(msgs[:i], gen=True)), len(chat(msgs[:i + 1]))
            assert full.startswith(chat(msgs[:i + 1])), 'chat template is not prefix-stable'
            spans.append((s, e))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    n_lab = sum(1 for o in offs[:MAX_LEN] if any(s <= o[0] < e for s, e in spans))
    return min(len(ids), MAX_LEN), n_lab, len(ids) > MAX_LEN

def n_batches(lengths, tpb):  # same as train_v5.py batches(), lines 76-87 (count only)
    out, cur, mx = 0, 0, 0
    for L in sorted(lengths):
        if cur and max(mx, L) * (cur + 1) > tpb:
            out += 1; cur, mx = 0, 0
        cur += 1; mx = max(mx, L)
    return out + (1 if cur else 0)

if __name__ == '__main__':
    t0 = time.time()
    rows = [json.loads(l)['messages'] for l in open(DATA, encoding='utf-8') if l.strip()]
    with Pool(48, initializer=init) as p:
        enc = p.map(encode, rows, chunksize=200)
    random.seed(SEED)
    random.shuffle(enc)                       # train_v5.py line 57: random.shuffle(data)
    n_eval = max(100, len(enc) // 100)
    train = enc[n_eval:]
    lens = sorted(e[0] for e in enc)
    check = {'examples': len(enc), 'train': len(train), 'held_out': n_eval, 'tokens_total': sum(lens),
             'median': lens[len(lens) // 2], 'max': lens[-1], 'cut': sum(e[2] for e in enc),
             'trained_tokens': sum(e[1] for e in enc)}
    tl = [e[0] for e in train]
    cands = []
    for tpb in (4096, 8192, 12288, 16384, 24576, 32768):
        M = n_batches(tl, tpb)
        for accum in (1, 2, 4, 8):
            spe = math.ceil(M / accum); total = max(1, int(spe * EPOCHS)); per_pass = M // accum
            passes, done = [], 0
            while done < total:
                k = min(per_pass, total - done) if per_pass else total; passes.append(k); done += k
            cands.append({'tokens_per_batch': tpb, 'accum': accum, 'micro_batches_per_pass': M,
                          'steps_per_epoch': spe, 'total_steps': total, 'steps_in_each_pass': passes,
                          'matches_log': spe == LOG['steps_per_epoch'] and total == LOG['total_steps']})
    match = [c for c in cands if c['matches_log']]
    res = {
        'question': 'Which --tokens_per_batch / --accum reproduce the step counts in train_ddx6.log?',
        'answer': match,
        'reproduction_check_vs_train_ddx6.log': {k: {'rebuilt': check[k], 'log': LOG[k], 'same': check[k] == LOG[k]} for k in check},
        'defaults_in_train_v5.py (16384 / 2)': next(c for c in cands if c['tokens_per_batch'] == 16384 and c['accum'] == 2),
        'all_candidates_tested': cands,
        'how': ['Data: Final_Dataset_DDX.jsonl (41,482 conversations; reproduces the 414 held-out references used in evaluation).',
                'Tokenizer: the Meta-Llama-3-8B-Instruct tokenizer and chat template from the local HF cache (snapshot 8afb486c), as train_v5.py loads it.',
                'Each conversation encoded as in train_v5.py encode() (lines 38-50), cut at 2,048 tokens; trained tokens = tokens inside assistant replies.',
                'random.seed(42) then random.shuffle of the encoded list (train_v5.py lines 30 and 57); first max(100, n//100) = 414 held out (lines 60-61).',
                'Micro-batches counted with the same greedy rule as batches() (lines 76-87): sort by length, start a new batch when max length x batch size would exceed tokens_per_batch.',
                'steps_per_epoch = ceil(micro-batches / accum), total = int(steps_per_epoch x 2.0) (lines 111-112); each data pass gives floor(micro-batches / accum) optimizer steps (line 141), so passes continue until the total is reached (line 134).',
                'This is a reconstruction: no file records the actual command; a match shows the setting is consistent with the log, not that it was the command used.'],
        'seconds': round(time.time() - t0)}
    with open(OUT, 'x') as f:
        json.dump(res, f, indent=2)
    print(json.dumps({'answer': match, 'check': res['reproduction_check_vs_train_ddx6.log'],
                      'defaults': res['defaults_in_train_v5.py (16384 / 2)'], 'seconds': res['seconds']}, indent=1))
