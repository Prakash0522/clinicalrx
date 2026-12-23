"""clinical Rx - external test on 175 DDXPlus patients (not from the training data).
The model runs the whole interview: a simulated NP (base Llama-3-8B-Instruct) opens the case and answers the
model's questions using ONLY that patient's recorded symptoms; the clinical Rx model asks questions and writes the
report; the report's condition is compared with the patient's true DDXPlus condition and differential diagnosis.
Run on the server while vLLM serves both models on port 8012:   python external_test.py
Results -> external_test_summary.json, external_test_cases.csv"""
import os, sys, re, csv, json, ast, random, collections
os.environ.setdefault('HF_HOME', os.path.expanduser('~/dr_ai/hf_cache'))
os.environ['HF_HUB_OFFLINE'] = '0'
from concurrent.futures import ThreadPoolExecutor
csv.field_size_limit(10**9)

N_CASES, SEED, MAX_TURNS = 175, 2026, 7   # 6-question model: up to 6 symptom questions + history
BOT, SIM = os.environ.get('BOT', 'clinical-rx-ddx6'), 'meta-llama/Meta-Llama-3-8B-Instruct'
DRY = '--dry' in sys.argv

# ---------------- DDXPlus data ----------------
if DRY:
    conds = {'Pneumonie': {'cond-name-eng': 'Pneumonia'}, 'Anémie': {'cond-name-eng': 'Anemia'}}
    evid = {'E_1': {'question_en': 'Do you have a fever?', 'data_type': 'B', 'value_meaning': {}},
            'E_2': {'question_en': 'Characterize your pain:', 'data_type': 'M', 'value_meaning': {'V_1': {'en': 'sharp'}}}}
    patients = [{'AGE': '45', 'SEX': 'M', 'PATHOLOGY': 'Pneumonie', 'EVIDENCES': "['E_1', 'E_2_@_V_1']",
                 'INITIAL_EVIDENCE': 'E_1', 'DIFFERENTIAL_DIAGNOSIS': "[['Pneumonie', 0.6], ['Anémie', 0.4]]"},
                {'AGE': '30', 'SEX': 'F', 'PATHOLOGY': 'Anémie', 'EVIDENCES': "['E_1']",
                 'INITIAL_EVIDENCE': 'E_1', 'DIFFERENTIAL_DIAGNOSIS': "[['Anémie', 0.9]]"}]
else:
    from huggingface_hub import hf_hub_download
    try:
        get = lambda f: hf_hub_download('aai530-group6/ddxplus', f, repo_type='dataset')
        conds = json.load(open(get('release_conditions.json')))
        evid = json.load(open(get('release_evidences.json')))
        patients = list(csv.DictReader(open(get('test.csv'), encoding='utf-8')))
    except Exception as e:
        sys.exit(f'Could not download DDXPlus ({type(e).__name__}: {e}). The server needs internet access to huggingface.co.')

def eng(name):
    c = conds.get(name)
    return c.get('cond-name-eng', name) if c else name

def facts(p):
    out = []
    for e in ast.literal_eval(p['EVIDENCES']):
        code, _, val = e.partition('_@_')
        d = evid.get(code, {})
        q = d.get('question_en', code)
        if val:
            m = d.get('value_meaning', {}).get(val, {})
            out.append(f"{q} -> {m.get('en', val) if isinstance(m, dict) else val}")
        else:
            out.append(f'{q} -> yes')
    return out

# ---------------- choose 175 patients, spread across all conditions ----------------
rng = random.Random(SEED)
by = collections.defaultdict(list)
for p in patients: by[p['PATHOLOGY']].append(p)
for v in by.values(): rng.shuffle(v)
cases, keys = [], sorted(by)
while len(cases) < N_CASES:
    for k in keys:
        if by[k] and len(cases) < N_CASES: cases.append(by[k].pop())
    if not any(by.values()): break

# ---------------- does the training data contain these conditions? ----------------
pat = r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given'
train_conds, sys_prompt = set(), None
for l in open('Final_Dataset_combined6.jsonl' if os.path.exists('Final_Dataset_combined6.jsonl') else 'Final_Dataset_v5.jsonl') if not DRY else []:
    m = json.loads(l)['messages']
    if sys_prompt is None: sys_prompt = m[0]['content']
    c = re.search(pat, m[-1]['content'])
    if c: train_conds.add(c.group(1).strip().lower())
if DRY: sys_prompt = 'You are clinical Rx.'
# the app's own report instruction (same text the backend uses when it asks for the report)
try:
    REPORT_SYSTEM = re.search(r'REPORT_SYSTEM\s*=\s*"""(.*?)"""', open('ClinicalRx_Backend_vLLM.py', encoding='utf-8').read(), re.S).group(1)
except Exception:
    if not DRY: sys.exit('Could not read REPORT_SYSTEM from ClinicalRx_Backend_vLLM.py')
    REPORT_SYSTEM = 'Write the report.'

ALIAS = {'urti': 'upper respiratory tract infection', 'gerd': 'gastroesophageal reflux disease',
         'copd': 'chronic obstructive pulmonary disease', 'sle': 'systemic lupus erythematosus',
         'psvt': 'paroxysmal supraventricular tachycardia', 'nstemi': 'myocardial infarction',
         'stemi': 'myocardial infarction', 'hiv': 'human immunodeficiency virus'}
STOP = {'disease', 'syndrome', 'of', 'the', 'and', 'in', 'with', 'acute', 'chronic', 'possible', 'initial',
        'infection', 'disorder', 'type', 'primary', 'secondary', 'viral', 'bacterial'}
def norm(s):
    s = s.lower()
    for a, b in ALIAS.items(): s = re.sub(rf'\b{a}\b', b, s)
    return s
def words(s): return {w for w in re.findall(r'[a-z]+', norm(s)) if w not in STOP and len(w) > 3}
def match(truth, pred):
    t, p = norm(truth), norm(pred)
    if t == p or t in p or (p and p in t): return 'exact'
    if words(t) & words(p): return 'close'
    return 'different'

# ---------------- the interview ----------------
if not DRY:
    from openai import OpenAI
    client = OpenAI(base_url='http://localhost:8012/v1', api_key='none')
def chat(model, msgs, max_tokens):
    if DRY:
        if model == SIM: return 'My patient is a 45-year-old male with fever.' if len(msgs) == 2 else 'Yes.'
        return 'PATIENT SUMMARY: test\n\nCLINICAL IMPRESSION: This could suggest Pneumonia, given the pattern.\n\nMEDICATIONS: Consider an antibiotic.' if len(msgs) > 4 else 'Any cough?'
    r = client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=max_tokens)
    return (r.choices[0].message.content or '').strip()

def run_case(i, p):
    f = facts(p)
    fact_text = '\n'.join(f'- {x}' for x in f)
    sex = 'male' if p['SEX'] == 'M' else 'female'
    init = evid.get(p['INITIAL_EVIDENCE'], {}).get('question_en', p['INITIAL_EVIDENCE'])
    sim_sys = (f'You are a nurse practitioner talking to a clinical decision-support assistant about your patient, '
               f'a {p["AGE"]}-year-old {sex}. These are the ONLY facts you know (question -> answer):\n{fact_text}\n'
               'Rules: answer in one or two short sentences, in plain clinical language. Use only these facts. '
               'If asked about something not listed, say the patient does not have it or it was not reported. '
               'Never name or guess a diagnosis.')
    opening = chat(SIM, [{'role': 'system', 'content': sim_sys},
                         {'role': 'user', 'content': f'Write your opening message to the assistant in one sentence, starting with "My patient is a {p["AGE"]}-year-old {sex}" and describing only this main complaint: {init}'}], 80)
    msgs = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': opening}]
    report, questions = None, 0
    forced = False
    for _ in range(MAX_TURNS):
        reply = chat(BOT, msgs, 900)
        if 'PATIENT SUMMARY' in reply.upper():
            msgs.append({'role': 'assistant', 'content': reply}); report = reply; break
        if 'GENERATE REPORT' in reply.upper(): break
        msgs.append({'role': 'assistant', 'content': reply})
        questions += 1
        answer = chat(SIM, [{'role': 'system', 'content': sim_sys}, {'role': 'user', 'content': f'The assistant asks: "{reply}"\nReply to the assistant.'}], 80)
        msgs.append({'role': 'user', 'content': answer})
    if report is None:   # same step the app takes: ask for the report with the backend's report instruction
        forced = True
        hist = '\n'.join(f"{'NP' if m['role'] == 'user' else 'clinical Rx'}: {m['content']}" for m in msgs[1:])
        report = chat(BOT, [{'role': 'system', 'content': REPORT_SYSTEM},
                            {'role': 'user', 'content': f'Clinical conversation:\n{hist}\n\nGenerate complete clinical report.'}], 1200)
        msgs.append({'role': 'assistant', 'content': report})
        if 'PATIENT SUMMARY' not in report.upper(): report = None
    truth = eng(p['PATHOLOGY'])
    diff = [eng(d[0]) for d in ast.literal_eval(p['DIFFERENTIAL_DIAGNOSIS'])] if p.get('DIFFERENTIAL_DIAGNOSIS') else []
    c = re.search(pat, report or '')
    pred = c.group(1).strip() if c else '(no report)'
    res = match(truth, pred) if report else 'no report'
    in_diff = bool(report) and any(match(d, pred) != 'different' for d in diff)
    return {'case': i + 1, 'age': p['AGE'], 'sex': sex, 'true_condition': truth, 'model_condition': pred,
            'result': res, 'report_step_used': forced, 'in_ddxplus_differential': in_diff, 'questions_asked': questions,
            'report_complete': bool(report) and all(s in report for s in ['PATIENT SUMMARY:', 'CLINICAL IMPRESSION:', 'RECOMMENDED TREATMENT:', 'MEDICATIONS:', 'PRECAUTIONS:', 'FOLLOW UP:', 'DISCLAIMER:']),
            'medications_named': bool(report) and 'MEDICATIONS:' in report and 'no specific medication' not in report.lower(),
            'condition_in_training_data': norm(truth) in {norm(x) for x in train_conds} or any(match(truth, x) == 'exact' for x in train_conds),
            'dialogue': '\n'.join(f"{m['role'].upper()}: {m['content']}" for m in msgs[1:])}

print(f'DDXPlus test patients available: {len(patients):,} | conditions: {len(by)} | cases chosen: {len(cases)}')
with ThreadPoolExecutor(32) as ex:
    rows = list(ex.map(lambda a: run_case(*a), enumerate(cases)))

n = len(rows)
cnt = collections.Counter(r['result'] for r in rows)
summary = {
    'cases': n,
    'exact condition': cnt['exact'], 'close condition': cnt['close'], 'different condition': cnt['different'], 'no report': cnt['no report'],
    'exact or close': cnt['exact'] + cnt['close'],
    'model condition within DDXPlus differential (or exact/close)': sum(r['in_ddxplus_differential'] or r['result'] in ('exact', 'close') for r in rows),
    'reports written during the interview': sum(1 for r in rows if r['result'] != 'no report' and not r['report_step_used']),
    'reports after the app report step': sum(1 for r in rows if r['result'] != 'no report' and r['report_step_used']),
    'complete reports': sum(r['report_complete'] for r in rows),
    'reports naming medications': sum(r['medications_named'] for r in rows),
    'average questions asked': round(sum(r['questions_asked'] for r in rows) / max(n, 1), 1),
    'DDXPlus conditions also found in training data': f"{len({r['true_condition'] for r in rows if r['condition_in_training_data']})} of {len({r['true_condition'] for r in rows})}",
}
print('\n=== External test (DDXPlus, not in training data) ===')
for k, v in summary.items(): print(f'  {k}: {v}' + (f' of {n}' if isinstance(v, int) and k != 'cases' else ''))
json.dump(summary, open(f'external_test6_{BOT}_summary.json', 'w'), indent=2)
with open(f'external_test6_{BOT}_cases.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f'\nSaved: external_test6_{BOT}_summary.json, external_test6_{BOT}_cases.csv')
