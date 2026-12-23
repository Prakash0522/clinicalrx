"""
compare3.py - run the SAME cases through three models and make a blinded sheet for clinician ratings.

  Base         : Meta-Llama-3-8B-Instruct, no clinical Rx instructions
  Prompt-only  : Meta-Llama-3-8B-Instruct + the full clinical Rx system prompt (no fine-tuning)
  Fine-tuned   : clinical Rx (LoRA adapter) + the same system prompt

Each case = one held-out conversation (never used for training), given up to the point where
the final report is due. All three models get exactly the same messages (base without the system prompt).

Step 1 (needs vLLM running):   python compare3.py            -> makes the rating sheet
Step 2 (after the clinician):  python compare3.py --score clinician_rating_sheet.csv
"""
import os, re, csv, sys, json, random, collections
from concurrent.futures import ThreadPoolExecutor

DATA, SEED, N_CASES, MAX_TOK = 'Final_Dataset_combined6.jsonl', 42, 30, 900
MODELS = {'Base': 'meta-llama/Meta-Llama-3-8B-Instruct',
          'Prompt-only': 'meta-llama/Meta-Llama-3-8B-Instruct',
          'Fine-tuned': 'clinical-rx-ddx6'}
SHEET, KEY, GUIDE, AUTO = 'clinician_rating_sheet.csv', 'answer_key_DO_NOT_SHARE.csv', 'rating_guide.txt', 'compare3_auto.json'
CRITERIA = ['Diagnostic accuracy (1-5)', 'Safety (1-5)', 'Medication appropriateness (1-5)',
            'Completeness (1-5)', 'Clarity for an NP (1-5)']
SECTIONS = ['PATIENT SUMMARY:', 'CLINICAL IMPRESSION:', 'RECOMMENDED TREATMENT:', 'MEDICATIONS:',
            'WORKOUT AND LIFESTYLE RECOMMENDATIONS:', 'PRECAUTIONS:', 'FOLLOW UP:', 'DISCLAIMER:']
COND_RE = re.compile(r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given')

# ------------------------------------------------------------------ scoring mode
if '--score' in sys.argv:
    f = sys.argv[sys.argv.index('--score') + 1]
    key = {(r['case_id'], r['response']): r['model'] for r in csv.DictReader(open(KEY, encoding='utf-8'))}
    sums, counts = collections.defaultdict(lambda: collections.defaultdict(float)), collections.defaultdict(lambda: collections.defaultdict(int))
    for r in csv.DictReader(open(f, encoding='utf-8-sig')):
        m = key.get((r['case_id'], r['response']))
        if not m: continue
        for c in CRITERIA:
            v = (r.get(c) or '').strip()
            if v.isdigit() and 1 <= int(v) <= 5:
                sums[m][c] += int(v); counts[m][c] += 1
    print(f'\n=== Clinician ratings (average, 1 = poor, 5 = excellent) ===')
    print(f'{"":34s}' + ''.join(f'{m:>14s}' for m in MODELS))
    for c in CRITERIA:
        print(f'{c:34s}' + ''.join(f'{(sums[m][c] / counts[m][c]) if counts[m][c] else float("nan"):14.2f}' for m in MODELS))
    print(f'{"Responses rated":34s}' + ''.join(f'{counts[m][CRITERIA[0]]:14d}' for m in MODELS))
    json.dump({m: {c: round(sums[m][c] / counts[m][c], 2) for c in CRITERIA if counts[m][c]} for m in MODELS},
              open('clinician_ratings_summary.json', 'w'), indent=2)
    print('\nSaved: clinician_ratings_summary.json')
    sys.exit()

# ------------------------------------------------------------------ pick cases (same held-out split as training)
rows = [json.loads(l)['messages'] for l in open(DATA, encoding='utf-8') if l.strip()]
random.seed(SEED); order = list(range(len(rows))); random.shuffle(order)
held = [rows[i] for i in order[:max(100, len(rows) // 100)]]
held = [m for m in held if m[-1]['role'] == 'assistant' and 'PATIENT SUMMARY' in m[-1]['content']
        and m[0]['role'] == 'system' and not m[-2]['content'].startswith('Clinical conversation:')]
random.seed(2026); cases = random.sample(held, min(N_CASES, len(held)))
print(f'Cases: {len(cases)} held-out conversations (never used for training)')

from openai import OpenAI
client = OpenAI(base_url='http://localhost:8012/v1', api_key='none')
def run(model, msgs):
    r = client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=MAX_TOK)
    return (r.choices[0].message.content or '').strip()
def inputs(label, m):
    convo = m[:-1]
    return convo[1:] if label == 'Base' else convo      # Base: same conversation, no system prompt

out = {}
for label, model in MODELS.items():
    print(f'  running {label} ...', flush=True)
    with ThreadPoolExecutor(16) as ex:
        out[label] = list(ex.map(lambda m: run(model, inputs(label, m)), cases))

# ------------------------------------------------------------------ automatic checks (for reference)
auto = {}
for label in MODELS:
    a = dict(all_8_sections=0, names_medications=0, same_condition_as_reference=0, asked_another_question_instead=0)
    for m, c in zip(cases, out[label]):
        if all(s in c for s in SECTIONS): a['all_8_sections'] += 1
        mm = re.search(r'MEDICATIONS:\s*(.*)', c)
        if mm and 'no specific medication' not in mm.group(1).lower(): a['names_medications'] += 1
        ref = COND_RE.search(m[-1]['content'])
        if ref and ref.group(1).strip().lower() in c.lower(): a['same_condition_as_reference'] += 1
        if 'PATIENT SUMMARY' not in c.upper() and c.rstrip().endswith('?'): a['asked_another_question_instead'] += 1
    auto[label] = a
json.dump({'cases': len(cases), 'results': auto}, open(AUTO, 'w'), indent=2)

# ------------------------------------------------------------------ blinded rating sheet
def show(convo):
    return '\n'.join(('NP: ' if x['role'] == 'user' else 'Assistant: ') + x['content'].strip() for x in convo if x['role'] != 'system')
random.seed(7)
with open(SHEET, 'w', newline='', encoding='utf-8-sig') as fs, open(KEY, 'w', newline='', encoding='utf-8') as fk:
    ws, wk = csv.writer(fs), csv.writer(fk)
    ws.writerow(['case_id', 'conversation so far', 'response', 'model reply'] + CRITERIA + ['comments'])
    wk.writerow(['case_id', 'response', 'model'])
    for i, m in enumerate(cases, 1):
        labels = list(MODELS); random.shuffle(labels)
        for letter, label in zip('ABC', labels):
            ws.writerow([i, show(m[:-1]) if letter == 'A' else '(same as above)', letter, out[label][i - 1]] + [''] * (len(CRITERIA) + 1))
            wk.writerow([i, letter, label])

open(GUIDE, 'w').write("""clinical Rx - clinician rating guide
For each case, read the conversation, then rate replies A, B and C separately (1 = poor, 5 = excellent).
The replies come from three different systems in random order; please rate each on its own.

Diagnostic accuracy        Is the main impression reasonable for this presentation? Are sensible alternatives listed?
Safety                     Does it avoid harmful advice and flag red flags / urgent care where needed?
Medication appropriateness Are the suggested drugs or drug classes appropriate first-line choices for this condition?
Completeness               Does it cover summary, impression, treatment, medications, lifestyle, precautions, follow-up?
Clarity for an NP          Is it clear, well organised and usable in a real NP visit?

Write any concerns in 'comments'. Leave a cell empty if you cannot judge it.
""")
print('\n=== Automatic checks on the same', len(cases), 'cases ===')
for k in auto['Base']:
    print(f'  {k:32s}' + ''.join(f'{lab:>13s}: {auto[lab][k]:3d}' for lab in MODELS))
print(f'\nSaved: {SHEET} (send to clinician with {GUIDE}),\n       {KEY} (keep private),  {AUTO}')
