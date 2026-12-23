"""Zero-shot MedQA (USMLE, 4 options) and PubMedQA (labeled, yes/no/maybe) for the base and fine-tuned models.
Run on the server while vLLM serves both models on port 8012:   python bench_qa.py
Results -> bench_qa_results.json, per-question answers -> bench_qa_answers.jsonl"""
import os, re, sys, json, collections
os.environ.setdefault('HF_HOME', os.path.expanduser('~/dr_ai/hf_cache'))
os.environ['HF_HUB_OFFLINE'] = '0'                      # datasets must be downloaded once
from concurrent.futures import ThreadPoolExecutor

MODELS = {'Llama-3-8B-Instruct (base)': 'meta-llama/Meta-Llama-3-8B-Instruct', 'clinical Rx (fine-tuned)': 'clinical-rx-ddx6'}
DRY = '--dry' in sys.argv
LIMIT = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('--limit=')), None)

# ---------------- data ----------------
if DRY:
    medqa = [{'question': 'Pregnant woman with burning on urination. Best drug?', 'options': {'A': 'Ampicillin', 'B': 'Ceftriaxone', 'C': 'Doxycycline', 'D': 'Nitrofurantoin'}, 'answer_idx': 'D'}] * 3
    pubmed = [{'question': 'Is X increased in Y?', 'context': {'contexts': ['Abstract text.']}, 'final_decision': 'yes'}] * 3
else:
    from datasets import load_dataset
    try:
        medqa = list(load_dataset('GBaker/MedQA-USMLE-4-options', split='test'))
        pubmed = list(load_dataset('qiaojin/PubMedQA', 'pqa_labeled', split='train'))
    except Exception as e:
        sys.exit(f'Could not download the benchmark data ({type(e).__name__}: {e}).\n'
                 'If this server has no internet, download the two datasets on another computer and copy them here.')
if LIMIT: medqa, pubmed = medqa[:LIMIT], pubmed[:LIMIT]
print(f'MedQA test questions: {len(medqa)} | PubMedQA labeled questions: {len(pubmed)}')

SYS = 'You are a medical expert answering exam questions.'
def medqa_prompt(x):
    opts = '\n'.join(f'{k}. {v}' for k, v in sorted(x['options'].items()))
    return (f"{x['question']}\n\n{opts}\n\nAnswer with the letter of the single best option (A, B, C, or D) only.")
def pubmed_prompt(x):
    ctx = '\n'.join(x['context']['contexts'])
    return (f"Context:\n{ctx}\n\nQuestion: {x['question']}\n\nBased on the context, answer with one word only: yes, no, or maybe.")

def parse_letter(t):
    t = t.strip()
    m = re.match(r'^\(?([ABCD])\b', t) or re.search(r'answer(?: is)?[:\s]*\(?([ABCD])\b', t, re.I) or re.search(r'\b([ABCD])[\.\)]', t)
    return m.group(1) if m else None
def parse_yn(t):
    m = re.search(r'\b(yes|no|maybe)\b', t.lower())
    return m.group(1) if m else None

# ---------------- model calls ----------------
if not DRY:
    from openai import OpenAI
    client = OpenAI(base_url='http://localhost:8012/v1', api_key='none')
def ask(model, prompt):
    if DRY: return 'D' if 'Nitro' in prompt else 'yes'
    r = client.chat.completions.create(model=model, temperature=0, max_tokens=64,
                                       messages=[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': prompt}])
    return r.choices[0].message.content or ''

results, answers = {}, []
for label, model in MODELS.items():
    with ThreadPoolExecutor(48) as ex:
        mq = list(ex.map(lambda x: ask(model, medqa_prompt(x)), medqa))
        pq = list(ex.map(lambda x: ask(model, pubmed_prompt(x)), pubmed))
    mq_p = [parse_letter(t) for t in mq]; pq_p = [parse_yn(t) for t in pq]
    mq_ok = sum(p == x['answer_idx'] for p, x in zip(mq_p, medqa))
    pq_ok = sum(p == x['final_decision'] for p, x in zip(pq_p, pubmed))
    results[label] = {
        'MedQA correct': mq_ok, 'MedQA total': len(medqa), 'MedQA accuracy %': round(100 * mq_ok / len(medqa), 1),
        'MedQA no valid letter': sum(p is None for p in mq_p),
        'PubMedQA correct': pq_ok, 'PubMedQA total': len(pubmed), 'PubMedQA accuracy %': round(100 * pq_ok / len(pubmed), 1),
        'PubMedQA no valid answer': sum(p is None for p in pq_p),
        'PubMedQA answers given': dict(collections.Counter(p or 'none' for p in pq_p)),
    }
    for i, (t, p, x) in enumerate(zip(mq, mq_p, medqa)): answers.append({'model': label, 'bench': 'MedQA', 'id': i, 'raw': t, 'parsed': p, 'gold': x['answer_idx']})
    for i, (t, p, x) in enumerate(zip(pq, pq_p, pubmed)): answers.append({'model': label, 'bench': 'PubMedQA', 'id': i, 'raw': t, 'parsed': p, 'gold': x['final_decision']})

print('\n=== Zero-shot results ===')
for label, r in results.items():
    print(f"\n{label}")
    print(f"  MedQA    : {r['MedQA correct']} of {r['MedQA total']} correct ({r['MedQA accuracy %']}%)   | no valid letter: {r['MedQA no valid letter']}")
    print(f"  PubMedQA : {r['PubMedQA correct']} of {r['PubMedQA total']} correct ({r['PubMedQA accuracy %']}%) | no valid answer: {r['PubMedQA no valid answer']} | answers: {r['PubMedQA answers given']}")
json.dump(results, open('bench_qa_results.json', 'w'), indent=2)
with open('bench_qa_answers.jsonl', 'w') as f:
    for a in answers: f.write(json.dumps(a) + '\n')
print('\nSaved: bench_qa_results.json, bench_qa_answers.jsonl')
