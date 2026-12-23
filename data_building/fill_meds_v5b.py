"""Round 2 (run on the GPU server while vLLM is running on port 8012).
Rebuilds Final_Dataset_v5.jsonl from Final_Dataset_v5_clean.jsonl and fixes:
  1. sentences cut after "e.g."  -> better sentence handling, answers must be complete
  2. leftover "What are the treatment options/treatments for ...?" lines -> removed
  3. keyword-template medication lines shared by many conditions -> re-asked per condition
  4. stricter medication instruction (first-line only, nothing that worsens the condition)
Safe to stop and re-run: answers are saved in v5b_cache.json as it goes."""
import json, re, os, sys, threading, collections
from concurrent.futures import ThreadPoolExecutor, as_completed

SRC, OUT, CACHE, OLD_CACHE = 'Final_Dataset_v5_clean.jsonl', 'Final_Dataset_v5.jsonl', 'v5b_cache.json', 'v5_cache.json'
MODEL = 'meta-llama/Meta-Llama-3-8B-Instruct'
DRY = '--dry' in sys.argv
NO_MED = 'No specific medications identified for this condition in current records'
GENERAL_TX = ('Management depends on the underlying cause and severity; complete a direct '
              'clinical assessment and consider specialist referral where appropriate.')
COND_RE = re.compile(r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given')

MED_SYS = ("You write short reference notes for Nurse Practitioners. Reply with ONE complete sentence. "
           "If there is standard first-line drug therapy for this specific condition, start with 'Consider' and name "
           "1-3 first-line medication classes with examples and what each is for. Only name drugs that are actually "
           "standard for this specific condition, and never name a drug that can worsen it. If the condition is mainly "
           "treated with surgery, a device or brace, a procedure, physical therapy, counseling or specialist care, or if "
           "you are not sure, reply with one sentence that starts with 'No routine medication is typically indicated;' "
           "followed by the usual treatment or referral. Take the age group into account when the condition name "
           "mentions children, newborns, pregnancy or the elderly. Do not give doses. Plain text only.")
TX_SYS = ("You write short reference notes for Nurse Practitioners. In 1-2 complete sentences, describe the usual "
          "first-line management of the condition and when to refer to a specialist or emergency care. "
          "Do not name doses. Do not write a question. Plain text only.")

ABBR = re.compile(r'\b(e\.g|i\.e|etc|vs|approx|Dr|St)\.', re.I)

def sentences(t, n):
    t = ' '.join(t.replace('\n', ' ').split()).strip().strip('"')
    safe = ABBR.sub(lambda m: m.group(0).replace('.', '\x00'), t)
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', safe)
    return ' '.join(parts[:n]).replace('\x00', '.').strip()

def complete(t):
    return bool(t) and t[-1] in '.!?' and not re.search(r'\b(e\.g|i\.e|etc|vs)\.$', t, re.I) and t.count('(') == t.count(')')

QUESTION_LINE = re.compile(r'^[ \t]*What (?:are|is) the (?:treatment|treatments|therapeutic|therapy)\b[^\n]*\?[ \t]*$', re.M | re.I)
HEADING_LINE = re.compile(r'^[ \t]*(?:\(\d+\)\s*)?(?:Treatment|Treatments|Therapy)[ \t]*:?[ \t]*$', re.M | re.I)

def clean_tx(t):
    t = QUESTION_LINE.sub('', t)
    t = re.sub(r'(?i)\bWhat (?:are|is) the (?:treatment|treatments|therapeutic|therapy)\b[^?\n]*\?\s*', '', t)
    t = HEADING_LINE.sub('', t)
    t = '\n'.join(l.strip() for l in t.split('\n') if l.strip())
    return t.strip()

if not DRY:
    from openai import OpenAI
    client = OpenAI(base_url='http://localhost:8012/v1', api_key='none')

cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
if os.path.exists(OLD_CACHE):            # reuse round-1 treatment answers that are complete
    for k, v in json.load(open(OLD_CACHE)).items():
        if k.startswith('tx|') and k not in cache:
            v = clean_tx(v)
            if len(v) > 30 and complete(v): cache[k] = v
lock = threading.Lock()

def ask(kind, cond, symptoms):
    key = f'{kind}|{cond}'
    if key in cache: return cache[key]
    ans = ''
    if DRY:
        ans = f'Consider TEST (e.g., test) for {cond}.' if kind == 'med' else f'TEST treatment for {cond}.'
    else:
        for temp in (0.2, 0.5, 0.8):
            r = client.chat.completions.create(
                model=MODEL, temperature=temp, max_tokens=220,
                messages=[{'role': 'system', 'content': MED_SYS if kind == 'med' else TX_SYS},
                          {'role': 'user', 'content': f'Condition: {cond}\nPresenting symptoms: {symptoms}'}])
            if r.choices[0].finish_reason != 'stop': continue
            text = r.choices[0].message.content
            if kind == 'med':
                text = sentences(text, 1)
                if complete(text) and (text.startswith('Consider') or text.startswith('No routine medication')):
                    ans = text; break
            else:
                text = clean_tx(sentences(text, 2))
                if len(text) > 30 and complete(text):
                    ans = text; break
    with lock: cache[key] = ans
    return ans

rows = [json.loads(l) for l in open(SRC) if l.strip()]

# original medication lines shared by 3+ different conditions are keyword templates -> re-ask
groups = collections.defaultdict(set)
for d in rows:
    r = d['messages'][-1]['content']
    c, m = COND_RE.search(r), re.search(r'MEDICATIONS:\s*(.*?)\n\s*\nWORKOUT', r, re.S)
    if c and m and NO_MED not in r: groups[m.group(1).strip()].add(c.group(1).strip())
templates = {t for t, cs in groups.items() if len(cs) >= 3}

stats = collections.Counter()
plan = []
jobs = {}
for d in rows:
    r = d['messages'][-1]['content']
    c = COND_RE.search(r)
    s = re.search(r'presenting with (.*?), with symptom onset', r)
    tm = re.search(r'(RECOMMENDED TREATMENT:)(.*?)(\n\s*\nMEDICATIONS:)', r, re.S)
    mm = re.search(r'MEDICATIONS:\s*(.*?)\n\s*\nWORKOUT', r, re.S)
    cond, sym = (c.group(1).strip() if c else None), (s.group(1) if s else '')
    tx = clean_tx(tm.group(2)) if tm else None
    if tm and tx != tm.group(2).strip(): stats['treatment_question_or_heading_removed'] += 1
    need_tx = tx is not None and (len(tx) < 20 or tx == GENERAL_TX)
    med = mm.group(1).strip() if mm else None
    need_med = med is not None and (NO_MED in med or med in templates)
    if cond and need_med: jobs.setdefault(('med', cond), sym)
    if cond and need_tx: jobs.setdefault(('tx', cond), sym)
    plan.append((cond, tx, need_tx, need_med))

todo = [k for k in jobs if f'{k[0]}|{k[1]}' not in cache]
print(f'Examples: {len(rows)}   model requests needed: {len(todo)} (already saved: {len(jobs) - len(todo)})')
done = 0
with ThreadPoolExecutor(max_workers=48) as ex:
    for f in as_completed([ex.submit(ask, k[0], k[1], jobs[k]) for k in todo]):
        f.result(); done += 1
        if done % 1000 == 0 or done == len(todo):
            print(f'  {done}/{len(todo)} done')
            with lock: json.dump(cache, open(CACHE, 'w'))
json.dump(cache, open(CACHE, 'w'))

with open(OUT, 'w') as f:
    for d, (cond, tx, need_tx, need_med) in zip(rows, plan):
        r = d['messages'][-1]['content']
        if tx is not None:
            if need_tx:
                new_tx = cache.get(f'tx|{cond}', '') if cond else ''
                if new_tx: stats['treatment_filled'] += 1
                else: new_tx = GENERAL_TX; stats['treatment_general_sentence'] += 1
                tx = new_tx
            r = re.sub(r'(RECOMMENDED TREATMENT:)(.*?)(\n\s*\nMEDICATIONS:)', lambda m: m.group(1) + ' ' + tx + m.group(3), r, count=1, flags=re.S)
        if need_med:
            new_med = cache.get(f'med|{cond}', '') if cond else ''
            if new_med:
                r = re.sub(r'MEDICATIONS:.*?(?=\n\s*\nWORKOUT AND LIFESTYLE|\Z)', lambda m: 'MEDICATIONS: ' + new_med, r, count=1, flags=re.S)
                stats['medications_filled'] += 1
            else:
                stats['medications_still_missing'] += 1
        else:
            stats['original_medication_kept'] += 1
        d['messages'][-1]['content'] = r
        f.write(json.dumps(d, ensure_ascii=False) + '\n')

# built-in check
r = [json.loads(l)['messages'][-1]['content'] for l in open(OUT)]
meds = [m.group(1).strip() for m in (re.search(r'MEDICATIONS:\s*(.*?)\n\s*\nWORKOUT', x, re.S) for x in r) if m]
print('\nRESULT')
for k, v in stats.items(): print(f'  {k}: {v}')
print(f'  examples written: {len(r)}')
cut_re = re.compile(r'\b(e\.g|i\.e|etc|vs)\.$', re.I)
n_cut = sum(bool(cut_re.search(m)) or m.count('(') != m.count(')') for m in meds)
print(f'  medication lines cut off (e.g./i.e.): {n_cut}')
print(f'  treatment questions left: {sum(bool(re.search(r"What (are|is) the (treatment|treatments|therapeutic|therapy)", x, re.I)) for x in r)}')
print(f'  "No routine medication" lines: {sum(m.startswith("No routine") for m in meds)}')
print('  most repeated medication lines:')
for t, n in collections.Counter(meds).most_common(5): print(f'    {n} | {t[:100]}')
print(f'  saved: {OUT}')
