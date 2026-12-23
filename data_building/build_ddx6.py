"""6-QUESTION VERSION. Build clinical Rx training conversations from the DDXPlus TRAINING split (test patients are never used).
Run on the server while vLLM serves the base model on port 8012:   python build_ddx.py
  * 500 training patients per condition (49 conditions -> ~24,500 conversations)
  * Llama-3-8B-Instruct turns each DDXPlus symptom question into plain wording (once per symptom),
    and writes treatment / medications / precautions / follow-up once per condition
  * each conversation: NP opening -> up to 6 symptom questions (4 confirmed, 2 ruled out) -> history question -> report
    whose Clinical Impression names the condition and 2 other conditions to consider
  * 25% of them use the app's report step (backend REPORT_SYSTEM) so the model also learns that format
Output: ddx_conversations.jsonl, Final_Dataset_combined.jsonl (existing 17,221 + new). Safe to re-run (ddx_cache.json)."""
import os, sys, re, csv, json, ast, random, collections
os.environ.setdefault('HF_HOME', os.path.expanduser('~/dr_ai/hf_cache'))
os.environ['HF_HUB_OFFLINE'] = '0'
from concurrent.futures import ThreadPoolExecutor
csv.field_size_limit(10**9)

PER_COND, SEED, REPORT_STEP_SHARE = 500, 11, 0.25
BASE = 'meta-llama/Meta-Llama-3-8B-Instruct'
OLD, NEW, COMBINED, CACHE = 'Final_Dataset_v5.jsonl', 'ddx_conversations6.jsonl', 'Final_Dataset_combined6.jsonl', 'ddx_cache.json'
DRY = '--dry' in sys.argv
rng = random.Random(SEED)

# ---------------- load DDXPlus (training split only) ----------------
if DRY:
    conds = {'Pneumonie': {'cond-name-eng': 'Pneumonia', 'symptoms': {'E_91': {}, 'E_201': {}, 'E_77': {}, 'E_66': {}}},
             'Bronchite': {'cond-name-eng': 'Bronchitis', 'symptoms': {'E_201': {}, 'E_214': {}}},
             'Attaque de panique': {'cond-name-eng': 'Panic attack', 'symptoms': {'E_155': {}, 'E_50': {}, 'E_111': {}}}}
    L = {'V_0': {'en': 'nowhere'}, 'V_1': {'en': 'lower chest'}, 'V_2': {'en': 'side of the chest(R)'}}
    evid = {'E_53': {'question_en': 'Do you have pain somewhere, related to your reason for consulting?', 'data_type': 'B', 'is_antecedent': False},
            'E_55': {'question_en': 'Do you feel pain somewhere?', 'data_type': 'M', 'is_antecedent': False, 'value_meaning': L},
            'E_57': {'question_en': 'Does the pain radiate to another location?', 'data_type': 'M', 'is_antecedent': False, 'value_meaning': L},
            'E_54': {'question_en': 'Characterize your pain:', 'data_type': 'M', 'is_antecedent': False, 'value_meaning': {'V_9': {'en': 'NA'}, 'V_8': {'en': 'sharp'}, 'V_7': {'en': 'sensitive'}}},
            'E_56': {'question_en': 'How intense is the pain?', 'data_type': 'C', 'is_antecedent': False, 'value_meaning': {}},
            'E_204': {'question_en': 'Have you traveled out of the country in the last 4 weeks?', 'data_type': 'C', 'is_antecedent': True, 'value_meaning': {'V_10': {'en': 'N'}, 'V_11': {'en': 'Asia'}}},
            'E_91': {'question_en': 'Do you have a fever?', 'data_type': 'B', 'is_antecedent': False},
            'E_201': {'question_en': 'Do you have a cough?', 'data_type': 'B', 'is_antecedent': False},
            'E_77': {'question_en': 'Colored sputum?', 'data_type': 'B', 'is_antecedent': False},
            'E_66': {'question_en': 'Short of breath?', 'data_type': 'B', 'is_antecedent': False},
            'E_214': {'question_en': 'Wheeze?', 'data_type': 'B', 'is_antecedent': False},
            'E_155': {'question_en': 'Palpitations?', 'data_type': 'B', 'is_antecedent': False},
            'E_50': {'question_en': 'Sweating?', 'data_type': 'B', 'is_antecedent': False},
            'E_111': {'question_en': 'Fear of dying?', 'data_type': 'B', 'is_antecedent': False},
            'E_16': {'question_en': 'Do you feel anxious?', 'data_type': 'B', 'is_antecedent': True},
            'E_81': {'question_en': 'Chronic anxiety?', 'data_type': 'B', 'is_antecedent': True},
            'E_79': {'question_en': 'Do you smoke cigarettes?', 'data_type': 'B', 'is_antecedent': True}}
    PAT = [{'AGE': '57', 'SEX': 'F', 'PATHOLOGY': 'Pneumonie', 'INITIAL_EVIDENCE': 'E_53',
            'EVIDENCES': "['E_53', 'E_55_@_V_1', 'E_55_@_V_2', 'E_57_@_V_0', 'E_54_@_V_8', 'E_56_@_7', 'E_91', 'E_201', 'E_77', 'E_204_@_V_10', 'E_79']",
            'DIFFERENTIAL_DIAGNOSIS': "[['Pneumonie', 0.6], ['Bronchite', 0.3], ['Attaque de panique', 0.1]]"},
           {'AGE': '0', 'SEX': 'M', 'PATHOLOGY': 'Attaque de panique', 'INITIAL_EVIDENCE': 'E_50',
            'EVIDENCES': "['E_50', 'E_155', 'E_111', 'E_57_@_V_0', 'E_54_@_V_9', 'E_56_@_0', 'E_16', 'E_81', 'E_204_@_V_11']",
            'DIFFERENTIAL_DIAGNOSIS': "[['Attaque de panique', 0.8], ['Pneumonie', 0.2]]"},
           {'AGE': '18', 'SEX': 'M', 'PATHOLOGY': 'Bronchite', 'INITIAL_EVIDENCE': 'E_201',
            'EVIDENCES': "['E_201', 'E_214', 'E_57_@_V_0', 'E_204_@_V_10']",
            'DIFFERENTIAL_DIAGNOSIS': "[['Bronchite', 0.7], ['Pneumonie', 0.3]]"}]
    def rows():
        for i in range(9): yield dict(PAT[i % 3])
    PER_COND = 3
else:
    from huggingface_hub import hf_hub_download
    try:
        get = lambda f: hf_hub_download('aai530-group6/ddxplus', f, repo_type='dataset')
        conds = json.load(open(get('release_conditions.json')))
        evid = json.load(open(get('release_evidences.json')))
        train_path = get('train.csv')
    except Exception as e:
        sys.exit(f'Could not download DDXPlus ({type(e).__name__}: {e}).')
    def rows():
        with open(train_path, encoding='utf-8') as f:
            yield from csv.DictReader(f)

def eng(name):
    c = conds.get(name)
    return c.get('cond-name-eng', name) if c else name

# reservoir sample PER_COND patients per condition while streaming the file
print('Reading DDXPlus training patients ...', flush=True)
res, seen = collections.defaultdict(list), collections.Counter()
for p in rows():
    k = p['PATHOLOGY']; seen[k] += 1
    if len(res[k]) < PER_COND: res[k].append(p)
    else:
        j = rng.randrange(seen[k])
        if j < PER_COND: res[k][j] = p
print(f'Training patients read: {sum(seen.values()):,} | conditions: {len(seen)} | sampled: {sum(len(v) for v in res.values()):,}')

# ---------------- Llama helpers (cached) ----------------
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
cache = {k: v for k, v in cache.items() if not (k.startswith('cond|') and ('should follow current guidelines' in v.get('treatment', '') or v.get('failed')))}
if not DRY:
    from openai import OpenAI
    client = OpenAI(base_url='http://localhost:8012/v1', api_key='none')

def ask_json(system, user, keys, fallback):
    if DRY: return fallback
    for temp in (0.1, 0.4, 0.7):
        r = client.chat.completions.create(model=BASE, temperature=temp, max_tokens=400,
                                           messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
        t = r.choices[0].message.content or ''
        m = re.search(r'\{.*\}', t, re.S)
        try:
            d = json.loads(m.group(0)) if m else None
            if d and all(isinstance(d.get(k), str) and d[k].strip() for k in keys): return {k: d[k].strip() for k in keys}
        except Exception:
            pass
    return fallback

PHRASE_SYS = ('You rewrite patient-questionnaire items for a clinical chat between a nurse practitioner (NP) and an assistant. '
              'Reply with JSON only: {"symptom": "<short noun phrase as it would appear in a symptom list, e.g. fever, '
              'shortness of breath, pain in the chest>", "question": "<the assistant asking the NP about the patient, starting '
              'in lowercase, e.g. has the patient had a fever?>"}')
COND_SYS = ('You write short reference notes for Nurse Practitioners. Reply in exactly this format, four lines, nothing else:\n'
            'TREATMENT: <1-2 sentences on usual first-line management and when to refer>\n'
            'MEDICATIONS: <ONE sentence starting with "Consider" naming 1-3 first-line medication classes with examples and their purpose, no doses; '
            'or starting with "No routine medication is typically indicated;" if the condition is not treated with medication>\n'
            'PRECAUTIONS: <one sentence on warning signs that need urgent or emergency care>\n'
            'FOLLOW UP: <one sentence on appropriate follow-up timing for this condition>')

def ask_lines(c):
    labels = ['TREATMENT', 'MEDICATIONS', 'PRECAUTIONS', 'FOLLOW UP']
    for temp in (0.1, 0.4, 0.7):
        r = client.chat.completions.create(model=BASE, temperature=temp, max_tokens=600,
                                           messages=[{'role': 'system', 'content': COND_SYS}, {'role': 'user', 'content': f'Condition: {c}'}])
        t = (r.choices[0].message.content or '').replace('**', '')
        out = {}
        for i, lab in enumerate(labels):
            nxt = '|'.join(labels[i + 1:]) or '$^'
            m = re.search(rf'{lab}\s*:\s*(.*?)(?=\n\s*(?:{nxt})\s*:|\Z)', t, re.S | re.I)
            if m and len(m.group(1).strip()) > 15: out[lab] = ' '.join(m.group(1).split())
        if len(out) == 4 and (out['MEDICATIONS'].startswith('Consider') or out['MEDICATIONS'].startswith('No routine')):
            return {'treatment': out['TREATMENT'], 'medications': out['MEDICATIONS'], 'precautions': out['PRECAUTIONS'], 'follow_up': out['FOLLOW UP']}
    return None

used_codes = set()
for v in res.values():
    for p in v:
        used_codes.add(p['INITIAL_EVIDENCE'])
        for e in ast.literal_eval(p['EVIDENCES']): used_codes.add(e.split('_@_')[0])
    for c in {p['PATHOLOGY'] for p in v}:
        used_codes.update((conds.get(c, {}).get('symptoms') or {}).keys())
used_codes &= set(evid)

def phrase_job(code):
    key = 'ev|' + code
    if key in cache: return
    q = evid[code].get('question_en', code)
    cache[key] = ask_json(PHRASE_SYS, f'Questionnaire item: "{q}"', ['symptom', 'question'],
                          {'symptom': re.sub(r'^(do you (have|feel|experience|suffer from)|are you|have you (had|noticed|been)|did you( have)?|do you|is your|are your)\s+', '', q.rstrip('?:'), flags=re.I),
                           'question': 'has the patient noticed this: ' + q.lower()})
def cond_job(c):
    key = 'cond|' + eng(c)
    if key in cache: return
    got = None if DRY else ask_lines(eng(c))
    if got: cache[key] = got; return
    cache[key] = ({'treatment': f'Management of {eng(c)} should follow current guidelines after clinical assessment.',
                           'medications': 'No routine medication is typically indicated; management depends on clinical assessment.',
                           'precautions': 'Advise the patient to seek immediate care if symptoms worsen significantly or new concerning symptoms develop.',
                           'follow_up': 'Reassess in 1-2 weeks or sooner if symptoms worsen.'})
    cache[key]['failed'] = True
todo = [('ev', c) for c in sorted(used_codes) if 'ev|' + c not in cache and evid[c].get('data_type') == 'B'] + [('cond', c) for c in sorted(res) if 'cond|' + eng(c) not in cache]
print(f'Llama requests needed: {len(todo)}', flush=True)
if not DRY: pass
with ThreadPoolExecutor(32) as ex:
    list(ex.map(lambda t: phrase_job(t[1]) if t[0] == 'ev' else cond_job(t[1]), todo))
json.dump(cache, open(CACHE, 'w'), indent=1)

# ---------------- build conversations ----------------
sys_prompt = json.loads(open(OLD).readline())['messages'][0]['content'] if os.path.exists(OLD) else 'You are clinical Rx.'
try:
    REPORT_SYSTEM = re.search(r'REPORT_SYSTEM\s*=\s*"""(.*?)"""', open('ClinicalRx_Backend_vLLM.py', encoding='utf-8').read(), re.S).group(1)
except Exception:
    REPORT_SYSTEM = None; REPORT_STEP_SHARE = 0
    print('Note: REPORT_SYSTEM not found in ClinicalRx_Backend_vLLM.py; skipping report-step examples.')

EMPATHY = ["I'm sorry to hear that —", 'That sounds difficult for them —', "Thank you, that's helpful —",
           'That must be uncomfortable for the patient —', 'I appreciate that detail —', 'That sounds really hard for the patient —']
OPEN = ['I have {a} {s} here with {c}.', 'My patient is {a} {s} presenting with {c}.', 'I am seeing {a} {s} with {c}.']
NEGV = {'nowhere', 'n', 'na', 'no', 'none', '0', ''}
SKIP = {'E_58', 'E_59', 'E_150'}          # unclear scales / reversed wording: never asked
OVR = {  # fixes for symptom wording
    'E_7': ('poor diet', 'does the patient have a poor diet?'),
    'E_10': ('recent NSAID use', 'has the patient been taking anti-inflammatory drugs (NSAIDs)?'),
    'E_13': ('symptoms worsening over 2 weeks with less effort needed to trigger them', 'have the symptoms worsened over the last 2 weeks, with less effort needed to bring them on?'),
    'E_14': ('chest pain at rest', 'does the patient have chest pain even at rest?'),
    'E_25': ('family history of cluster headaches', 'has anyone in the patient\'s family been diagnosed with cluster headaches?'),
    'E_33': ('pain that improves when leaning forward', 'does the pain improve when the patient leans forward?'),
    'E_53': ('pain', 'does the patient have pain related to this visit?'),
    'E_102': ('high blood pressure as reason for visit', 'is the patient being seen because of high blood pressure?'),
    'E_105': ('history of heart attack or angina', 'has the patient ever had a heart attack or angina?'),
    'E_121': ('deviated nasal septum', 'does the patient have a deviated nasal septum?'),
    'E_123': ('COPD', 'does the patient have COPD?'),
    'E_128': ('brief episodes of suffocation', 'has the patient had brief episodes of feeling unable to breathe or speak?'),
    'E_146': ('use of a new oral anticoagulant (NOAC)', 'is the patient taking a new oral anticoagulant (NOAC)?'),
    'E_149': ('calcium channel blocker use', 'is the patient taking a calcium channel blocker?'),
    'E_165': ('family history of pneumothorax', 'has anyone in the patient\'s family had a pneumothorax?'),
    'E_168': ('difficulty keeping the tongue in the mouth', 'does the patient have trouble keeping their tongue in their mouth?'),
    'E_175': ('new fatigue, malaise or widespread muscle aches', 'has the patient noticed any new fatigue, general discomfort or widespread muscle aches?'),
    'E_180': ('difficulty controlling eye movements', 'is the patient unable to control the direction of their eyes?'),
    'E_184': ('use of a vasodilator medication', 'is the patient taking a medication that dilates blood vessels?'),
    'E_187': ('ate dark-fleshed fish or Swiss cheese before the reaction', 'did the patient eat dark-fleshed fish (such as tuna) or Swiss cheese before the reaction?'),
    'E_195': ('suburban residence', 'does the patient live in the suburbs?'),
    'E_199': ('construction work', 'does the patient work in construction?'),
    'E_209': ('up-to-date vaccinations', 'are the patient\'s vaccinations up to date?'),
    'E_211': ('repeated vomiting', 'has the patient vomited several times?'),
    'E_216': ('pain worse with movement', 'is the pain worse with movement?'),
    'E_219': ('symptoms worse at night', 'are the symptoms worse at night?'),
    'E_220': ('pain worse on deep breathing', 'is the pain worse when the patient breathes in deeply?'),
    'E_221': ('pain worse with coughing or straining', 'is the pain worse with coughing, lifting or straining?'),
    'E_223': ('family history of pancreatic cancer', 'has anyone in the patient\'s family had pancreatic cancer?'),
    'E_34': ('active cancer', 'does the patient have an active cancer?'),
}
def place(v):
    m = re.match(r'(.*?)\s*\((R|L)\)\s*$', v)
    return f"{'right' if m.group(2) == 'R' else 'left'} {m.group(1).strip()}".lower() if m else v.lower()
def join(v):
    v = list(dict.fromkeys(v))
    return v[0] if len(v) == 1 else ', '.join(v[:-1]) + ' and ' + v[-1]
CUSTOM = {  # code: (question, answer, summary phrase), using the patient's values
    'E_55': ('where is the pain located?', lambda v: f'The pain is in the {join([place(x) for x in v])}.', lambda v: f'pain in the {join([place(x) for x in v])}'),
    'E_54': ('how would the patient describe the pain?', lambda v: f'It is described as {join(v)}.', lambda v: f'pain described as {join(v)}'),
    'E_56': ('how intense is the pain, on a scale of 0 to 10?', lambda v: f'{v[0]} out of 10.', lambda v: f'pain intensity {v[0]}/10'),
    'E_57': ('does the pain radiate anywhere?', lambda v: f'Yes, it radiates to the {join([place(x) for x in v])}.', lambda v: f'pain radiating to the {join([place(x) for x in v])}'),
    'E_133': ('where is the rash or lesion located?', lambda v: f'It is on the {join([place(x) for x in v])}.', lambda v: f'rash on the {join([place(x) for x in v])}'),
    'E_130': ('what color is the rash?', lambda v: f'It is {join(v)}.', lambda v: f'{join(v)} rash'),
    'E_132': ('how swollen is the rash, on a scale of 0 to 10?', lambda v: f'{v[0]} out of 10.', lambda v: f'rash swelling {v[0]}/10'),
    'E_134': ('how painful is the rash, on a scale of 0 to 10?', lambda v: f'{v[0]} out of 10.', lambda v: f'rash pain {v[0]}/10'),
    'E_136': ('how severe is the itching, on a scale of 0 to 10?', lambda v: f'{v[0]} out of 10.', lambda v: f'itching {v[0]}/10'),
    'E_131': ('do the skin lesions peel off?', lambda v: 'Yes, the lesions peel off.', lambda v: 'peeling skin lesions'),
    'E_135': ('are any of the lesions larger than 1 cm?', lambda v: 'Yes, larger than 1 cm.', lambda v: 'lesions larger than 1 cm'),
    'E_152': ('where is the swelling located?', lambda v: f'The swelling is in the {join([place(x) for x in v])}.', lambda v: f'swelling in the {join([place(x) for x in v])}'),
    'E_204': ('has the patient traveled out of the country in the last 4 weeks?', lambda v: f'Yes, to {join(v)}.', lambda v: f'recent travel to {join(v)}'),
}
def age_txt(a):
    a = int(float(a or 0))
    return 'infant (under 1 year old)' if a < 1 else f'{a}-year-old'
def article(t): return 'an' if t.startswith('infant') or re.match(r'(8|11|18|8\d)-', t) else 'a'
def sym(code): return OVR[code][0] if code in OVR else cache.get('ev|' + code, {}).get('symptom', code)
def qtext(code): return OVR[code][1] if code in OVR else cache.get('ev|' + code, {}).get('question', 'has the patient noticed this?')
def pvals(p):
    out = collections.defaultdict(list)
    for e in ast.literal_eval(p['EVIDENCES']):
        c, _, v = e.partition('_@_')
        if c not in evid: continue
        if v:
            m = evid[c].get('value_meaning', {}).get(v, {})
            out[c].append(str(m.get('en', v)) if isinstance(m, dict) and m else str(v))
        else:
            out[c]
    return out
def positive(c, vals):
    if evid[c].get('data_type') == 'B': return True
    return any(x.strip().lower() not in NEGV for x in vals)
def keep(vals): return [x for x in vals if x.strip().lower() not in NEGV]

def build(p):
    pv = pvals(p)
    pos_all = {c for c, v in pv.items() if positive(c, v) and c not in SKIP}
    init = p['INITIAL_EVIDENCE']
    sex = 'male' if p['SEX'] == 'M' else 'female'
    age = age_txt(p['AGE'])
    # opening complaint (use the pain location when the main complaint is pain)
    if init in ('E_53', 'E_55', 'E_54') and 'E_55' in pos_all:
        opening_c, init_used = CUSTOM['E_55'][2](keep(pv['E_55'])), {'E_53', 'E_55'}
    elif init in CUSTOM and init in pos_all:
        opening_c, init_used = CUSTOM[init][2](keep(pv[init])), {init}
    else:
        opening_c, init_used = sym(init), {init}
    symptoms = [c for c in pos_all if c not in init_used and not evid[c].get('is_antecedent')]
    hist = [c for c in pos_all if evid[c].get('is_antecedent')]
    diff = [d[0] for d in sorted(ast.literal_eval(p['DIFFERENTIAL_DIAGNOSIS'] or '[]'), key=lambda d: -d[1])]
    neg_pool = [c for d in diff for c in (conds.get(d, {}).get('symptoms') or {})
                if c in evid and c not in pv and evid[c].get('data_type') == 'B' and not evid[c].get('is_antecedent') and c not in SKIP]
    neg_pool = list(dict.fromkeys(neg_pool)) or [c for c in used_codes if c not in pv and evid[c].get('data_type') == 'B' and not evid[c].get('is_antecedent') and c not in SKIP]
    rng.shuffle(symptoms)
    negs = rng.sample(neg_pool, min(2, len(neg_pool)))
    asked = []
    for kind in ['yes', 'no', 'yes', 'yes', 'no', 'yes']:   # 6 symptom questions: 4 confirmed, 2 ruled out
        if kind == 'yes' and symptoms: asked.append(('yes', symptoms.pop()))
        elif kind == 'no' and negs: asked.append(('no', negs.pop()))
    while len(asked) < 6 and negs: asked.append(('no', negs.pop()))
    cond = eng(p['PATHOLOGY'])
    msgs = [{'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': rng.choice(OPEN).format(a=f'{article(age)} {age}', s=sex, c=opening_c)}]
    confirmed = [opening_c]
    for kind, code in asked:
        q = CUSTOM[code][0] if code in CUSTOM else qtext(code)
        msgs.append({'role': 'assistant', 'content': f'{rng.choice(EMPATHY)} {q}'})
        if kind == 'yes':
            if code in CUSTOM:
                v = keep(pv[code]); msgs.append({'role': 'user', 'content': CUSTOM[code][1](v)}); confirmed.append(CUSTOM[code][2](v))
            else:
                msgs.append({'role': 'user', 'content': f'Yes, the patient reports {sym(code)}.'}); confirmed.append(sym(code))
        else:
            msgs.append({'role': 'user', 'content': f'No, the patient denies {sym(code)}.'})
    hist_txt = list(dict.fromkeys(CUSTOM[c][2](keep(pv[c])) if c in CUSTOM else sym(c) for c in hist))[:4]
    msgs.append({'role': 'assistant', 'content': f'{rng.choice(EMPATHY)} is there any relevant medical history, risk factor, or current medication I should know about?'})
    msgs.append({'role': 'user', 'content': ('Relevant history: ' + '; '.join(hist_txt) + '.') if hist_txt else 'No significant prior history. No current medications or known allergies.'})
    confirmed = list(dict.fromkeys(confirmed))
    others = [eng(d) for d in diff if eng(d) != cond][:2]
    info = cache.get('cond|' + cond, {})
    report = (f"PATIENT SUMMARY: {age[0].upper() + age[1:]} {sex} presenting with {', '.join(confirmed)}"
              f"{'; relevant history includes ' + ', '.join(hist_txt) if hist_txt else ''}.\n\n"
              f"CLINICAL IMPRESSION: This presentation could suggest {cond}, given the reported symptom pattern."
              f"{' Other conditions to consider include ' + ' and '.join(others) + '.' if others else ''}"
              ' This is not a definitive diagnosis and should be confirmed with appropriate clinical evaluation.\n\n'
              f"RECOMMENDED TREATMENT: {info.get('treatment', '')}\n\n"
              f"MEDICATIONS: {info.get('medications', '')}\n\n"
              'WORKOUT AND LIFESTYLE RECOMMENDATIONS: General rest and gradual return to normal activity as tolerated, with activity level guided by symptom response.\n\n'
              f"PRECAUTIONS: {info.get('precautions', '')}\n\n"
              f"FOLLOW UP: {info.get('follow_up', '')}\n\n"
              'DISCLAIMER: This is an AI clinical support tool. All treatment decisions must be made by the licensed Nurse Practitioner.')
    if REPORT_SYSTEM and rng.random() < REPORT_STEP_SHARE:
        h = '\n'.join(f"{'NP' if m['role'] == 'user' else 'clinical Rx'}: {m['content']}" for m in msgs[1:])
        return {'messages': [{'role': 'system', 'content': REPORT_SYSTEM},
                             {'role': 'user', 'content': f'Clinical conversation:\n{h}\n\nGenerate complete clinical report.'},
                             {'role': 'assistant', 'content': report}]}, True
    msgs.append({'role': 'assistant', 'content': report})
    return {'messages': msgs}, False

new, n_rs = [], 0
for c in sorted(res):
    for p in res[c]:
        d, rs = build(p); new.append(d); n_rs += rs
rng.shuffle(new)
with open(NEW, 'w') as f:
    for d in new: f.write(json.dumps(d, ensure_ascii=False) + '\n')
old = [l for l in open(OLD)] if os.path.exists(OLD) else []
with open(COMBINED, 'w') as f:
    for l in old: f.write(l if l.endswith('\n') else l + '\n')
    for d in new: f.write(json.dumps(d, ensure_ascii=False) + '\n')

pat = r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given'
names = set()
for l in open(COMBINED):
    m = re.search(pat, json.loads(l)['messages'][-1]['content'])
    if m: names.add(m.group(1).strip().lower())
print('\nRESULT')
print(f'  new DDXPlus conversations: {len(new):,} ({n_rs:,} in the app report-step format)')
print(f'  existing conversations:    {len(old):,}')
print(f'  combined total:            {len(old) + len(new):,}  -> {COMBINED}')
print(f'  conditions in combined:    {len(names):,}')
print(f'  conversations with medications: {sum(1 for l in open(COMBINED) if "MEDICATIONS:" in l and "current records" not in l):,}')
print(f"  conditions with failed treatment/medication text: {sum(1 for k, v in cache.items() if k.startswith('cond|') and v.get('failed'))}")
bad = sum(1 for d in new for m in d['messages'] if m['role'] == 'user' and re.search(r'Yes[^.]*\b(nowhere|NA)\b|Yes — 0', m['content']))
print(f"  answers that still contradict themselves: {bad}")
print('\n--- sample conversation ---')
for d in new[:3]:
    for m in d['messages'][1:]: print(f"{m['role'].upper()}: {m['content'][:500]}\n")
    print('=====')
