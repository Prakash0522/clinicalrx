"""Step 2 (run on the GPU server while vLLM is running on port 8012):
fills MEDICATIONS (and general-sentence treatments) in Final_Dataset_v5_clean.jsonl
using the base Llama-3-8B-Instruct model. Writes Final_Dataset_v5.jsonl.
Safe to stop and re-run: answers are saved in v5_cache.json as it goes."""
import json, re, os, sys, threading, collections
from concurrent.futures import ThreadPoolExecutor, as_completed

SRC, OUT, CACHE = 'Final_Dataset_v5_clean.jsonl', 'Final_Dataset_v5.jsonl', 'v5_cache.json'
MODEL = 'meta-llama/Meta-Llama-3-8B-Instruct'
DRY = '--dry' in sys.argv          # test run without the model
NO_MED = 'No specific medications identified for this condition in current records'
GENERAL_TX = ('Management depends on the underlying cause and severity; complete a direct '
              'clinical assessment and consider specialist referral where appropriate.')

MED_SYS = ("You write short reference notes for Nurse Practitioners. Reply with ONE sentence that starts "
           "with 'Consider' and names 2-3 commonly used medication classes with examples for the condition, "
           "and what each is for. Do not give doses. If the condition is usually treated without medication "
           "(for example surgery, glasses, physical therapy or counseling), reply with one sentence that starts "
           "with 'No routine medication is typically indicated;' followed by the usual treatment. Plain text only.")
TX_SYS = ("You write short reference notes for Nurse Practitioners. In 1-2 sentences, describe the usual "
          "first-line management of the condition and when to refer to a specialist or emergency care. "
          "Do not name doses. Plain text only.")

if not DRY:
    from openai import OpenAI
    client = OpenAI(base_url='http://localhost:8012/v1', api_key='none')

cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
lock = threading.Lock()

def first_sentences(t, n):
    t = ' '.join(t.replace('\n', ' ').split()).strip().strip('"')
    parts = re.split(r'(?<=[.!?])\s+', t)
    return ' '.join(parts[:n]).strip()

def ask(kind, cond, symptoms):
    key = f'{kind}|{cond}'
    if key in cache: return cache[key]
    if DRY:
        ans = f'Consider TEST medication for {cond}.' if kind == 'med' else f'TEST treatment for {cond}.'
    else:
        ans = ''
        for temp in (0.2, 0.6):
            r = client.chat.completions.create(
                model=MODEL, temperature=temp, max_tokens=160,
                messages=[{'role': 'system', 'content': MED_SYS if kind == 'med' else TX_SYS},
                          {'role': 'user', 'content': f'Condition: {cond}\nPresenting symptoms: {symptoms}'}])
            text = r.choices[0].message.content
            if kind == 'med':
                text = first_sentences(text, 1)
                if text.startswith('Consider') or text.startswith('No routine medication'):
                    ans = text; break
            else:
                text = first_sentences(text, 2)
                if len(text) > 30:
                    ans = text; break
    with lock:
        cache[key] = ans
    return ans

rows = [json.loads(l) for l in open(SRC) if l.strip()]
jobs = {}
for d in rows:
    r = d['messages'][-1]['content']
    c = re.search(r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given', r)
    s = re.search(r'presenting with (.*?), with symptom onset', r)
    if not c: continue
    cond, sym = c.group(1).strip(), (s.group(1) if s else '')
    if NO_MED in r: jobs.setdefault(('med', cond), sym)
    if GENERAL_TX in r: jobs.setdefault(('tx', cond), sym)

todo = [k for k in jobs if f'{k[0]}|{k[1]}' not in cache]
print(f'Examples: {len(rows)}   model requests needed: {len(todo)} (already saved: {len(jobs) - len(todo)})')
done = 0
with ThreadPoolExecutor(max_workers=48) as ex:
    futs = [ex.submit(ask, k[0], k[1], jobs[k]) for k in todo]
    for f in as_completed(futs):
        f.result(); done += 1
        if done % 500 == 0 or done == len(todo):
            print(f'  {done}/{len(todo)} done')
            with lock: json.dump(cache, open(CACHE, 'w'))
json.dump(cache, open(CACHE, 'w'))

stats = collections.Counter()
with open(OUT, 'w') as f:
    for d in rows:
        r = d['messages'][-1]['content']
        c = re.search(r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given', r)
        cond = c.group(1).strip() if c else None
        if cond and NO_MED in r:
            med = cache.get(f'med|{cond}', '')
            if med:
                r = re.sub(r'MEDICATIONS:.*?(?=\n\s*\nWORKOUT AND LIFESTYLE|\Z)', lambda m: 'MEDICATIONS: ' + med, r, count=1, flags=re.S)
                stats['medications_filled'] += 1
            else:
                stats['medications_still_missing'] += 1
        if cond and GENERAL_TX in r:
            tx = cache.get(f'tx|{cond}', '')
            if tx:
                r = r.replace(GENERAL_TX, tx, 1); stats['treatment_filled'] += 1
        d['messages'][-1]['content'] = r
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
print('\nRESULT'); [print(f'  {k}: {v}') for k, v in stats.items()]
print(f'  saved: {OUT}')
