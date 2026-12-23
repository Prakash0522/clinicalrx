"""
compare414.py - compare3.py's automatic checks on all 414 held-out conversations (seed-42 split).

Systems (all on the vLLM server at 127.0.0.1:8012, temperature 0, max_tokens 900):
  Base         : Meta-Llama-3-8B-Instruct, no system prompt
  Prompt-only  : Meta-Llama-3-8B-Instruct + the case's clinical Rx system prompt
  Fine-tuned   : clinical-rx-ddx6 (LoRA) + the same system prompt
Input, scoring regexes and checks are copied from compare3.py. Unlike compare3.py, no case is
filtered out and no random 30 are sampled; the 348 cases compare3.py's filter keeps and the
66 report-step cases are also counted separately.

Usage: ~/venv-together/bin/python compare414.py   (writes outputs.jsonl and summary.json here)
"""
import os, re, json, random, hashlib, datetime
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser('~/ClinicalRx_final_Paper')
DATA = os.path.join(ROOT, 'Final_Dataset_DDX.jsonl')      # compare3.py: Final_Dataset_combined6.jsonl (renamed)
SEED, MAX_TOK, TEMP = 42, 900, 0
MODELS = {'Base': 'meta-llama/Meta-Llama-3-8B-Instruct',
          'Prompt-only': 'meta-llama/Meta-Llama-3-8B-Instruct',
          'Fine-tuned': 'clinical-rx-ddx6'}
SECTIONS = ['PATIENT SUMMARY:', 'CLINICAL IMPRESSION:', 'RECOMMENDED TREATMENT:', 'MEDICATIONS:',
            'WORKOUT AND LIFESTYLE RECOMMENDATIONS:', 'PRECAUTIONS:', 'FOLLOW UP:', 'DISCLAIMER:']
COND_RE = re.compile(r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given')
OUT, SUM = os.path.join(HERE, 'outputs.jsonl'), os.path.join(HERE, 'summary.json')
for f in (OUT, SUM):
    if os.path.exists(f): raise SystemExit(f'{f} already exists - not overwriting.')

def sha(p):
    h = hashlib.sha256(); h.update(open(p, 'rb').read()); return h.hexdigest()

# ---- same held-out split as train_v5.py / compare3.py
rows = [json.loads(l)['messages'] for l in open(DATA, encoding='utf-8') if l.strip()]
random.seed(SEED); order = list(range(len(rows))); random.shuffle(order)
held_idx = order[:max(100, len(rows) // 100)]
cases = [(i, rows[i]) for i in held_idx]
def compare3_keeps(m):
    return (m[-1]['role'] == 'assistant' and 'PATIENT SUMMARY' in m[-1]['content']
            and m[0]['role'] == 'system' and not m[-2]['content'].startswith('Clinical conversation:'))
print(f'Cases: {len(cases)} held-out ({sum(compare3_keeps(m) for _, m in cases)} pass compare3.py filter)')

client = OpenAI(base_url='http://127.0.0.1:8012/v1', api_key='none')
def inputs(label, m):
    convo = m[:-1]
    return convo[1:] if label == 'Base' else convo      # Base: same conversation, no system prompt

def run(label, model, k, idx, m):
    rec = dict(case=k, dataset_line=idx + 1, format='interview' if compare3_keeps(m) else 'report-step',
               system=label, model=model, n_input_messages=len(inputs(label, m)))
    try:
        r = client.chat.completions.create(model=model, messages=inputs(label, m), temperature=TEMP, max_tokens=MAX_TOK)
        c = (r.choices[0].message.content or '').strip()
        rec.update(reply=c, finish_reason=r.choices[0].finish_reason,
                   prompt_tokens=r.usage.prompt_tokens, completion_tokens=r.usage.completion_tokens, error=None)
    except Exception as e:
        c = ''; rec.update(reply=None, finish_reason=None, error=repr(e))
    ref = COND_RE.search(m[-1]['content'])
    mm = re.search(r'MEDICATIONS:\s*(.*)', c)
    rec['reference_condition'] = ref.group(1).strip() if ref else None
    rec['checks'] = dict(
        all_8_sections=all(s in c for s in SECTIONS),
        same_condition_as_reference=bool(ref and ref.group(1).strip().lower() in c.lower()),
        asked_another_question_instead='PATIENT SUMMARY' not in c.upper() and c.rstrip().endswith('?'),
        names_medications=bool(mm and 'no specific medication' not in mm.group(1).lower()))
    return rec

started = datetime.datetime.now().isoformat(timespec='seconds')
recs = []
with open(OUT, 'x', encoding='utf-8') as fo:
    for label, model in MODELS.items():
        print(f'  running {label} ...', flush=True)
        with ThreadPoolExecutor(16) as ex:
            for rec in ex.map(lambda a: run(label, model, a[0], *a[1]), enumerate(cases, 1)):
                fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); fo.flush(); recs.append(rec)

CHECKS = ['all_8_sections', 'same_condition_as_reference', 'asked_another_question_instead', 'names_medications']
def counts(sub):
    return {lab: dict(n=sum(1 for r in sub if r['system'] == lab),
                      **{c: sum(r['checks'][c] for r in sub if r['system'] == lab) for c in CHECKS},
                      cut_at_900_tokens=sum(r['finish_reason'] == 'length' for r in sub if r['system'] == lab),
                      errors=sum(r['error'] is not None for r in sub if r['system'] == lab)) for lab in MODELS}
summary = dict(
    started=started, finished=datetime.datetime.now().isoformat(timespec='seconds'),
    cases=len(cases), settings=dict(temperature=TEMP, max_tokens=MAX_TOK, server='127.0.0.1:8012', models=MODELS),
    note='Checks are copied from compare3.py. names_medications is compare3.py\'s fourth check, kept as an extra. '
         'A failed request counts as failing every check; errors are listed in outputs.jsonl.',
    adapter_sha256=sha(os.path.join(ROOT, 'clinicalrx-adapter-ddx6', 'adapter_model.safetensors')),
    results_all_414=counts(recs),
    results_compare3_filter_interview=counts([r for r in recs if r['format'] == 'interview']),
    results_report_step=counts([r for r in recs if r['format'] == 'report-step']))
with open(SUM, 'x', encoding='utf-8') as f: json.dump(summary, f, indent=2)

print(f'\n=== Counts out of {len(cases)} ===')
for c in CHECKS + ['cut_at_900_tokens', 'errors']:
    print(f'  {c:32s}' + ''.join(f'{lab:>13s}: {summary["results_all_414"][lab][c]:3d}' for lab in MODELS))
print(f'\nSaved: {OUT}, {SUM}')
