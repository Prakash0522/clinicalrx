"""
fda_check.py  -  check the medications in the training data against FDA drug labels (openFDA).

Steps
  1. Download the FDA drug-label files (openFDA bulk download) into fda_labels/  (skips files already there)
  2. Build a small index: drug name -> what the label says it treats ("Indications and Usage")
  3. For every condition in the training file, read the MEDICATIONS line and check:
       a) which named drugs are FDA-labelled drugs
       b) whether at least one of those drugs' labels mentions the condition
  4. Save fda_check_summary.json and fda_check_conditions.csv

Run:   python fda_check.py                       (uses Final_Dataset_combined6.jsonl)
       python fda_check.py --data Final_Dataset_v5.jsonl
"""
import os, re, sys, json, csv, gzip, zipfile, argparse, urllib.request, time

p = argparse.ArgumentParser()
p.add_argument('--data', default='Final_Dataset_combined6.jsonl')
p.add_argument('--labels', default='fda_labels')
p.add_argument('--index', default='fda_index.json.gz')
p.add_argument('--keep_zips', action='store_true', help='keep the downloaded zip files after building the index')
a = p.parse_args()

COND_RE = re.compile(r'(?:suggest|consistent with|indicate)\s+(.+?),\s+given')
MED_RE = re.compile(r'MEDICATIONS:\s*(.*?)(?:\n\s*\n[A-Z][A-Z /]+:|\Z)', re.S)


EVERYDAY = {'relief', 'care', 'cold', 'flu', 'pain', 'allergy', 'sleep', 'formula', 'daily', 'night', 'day', 'cough',
            'fever', 'headache', 'stress', 'support', 'kit', 'complex', 'blend', 'tablets', 'drops', 'cream',
            'water', 'skin', 'hand', 'baby', 'kids', 'adult', 'extra', 'strength', 'multi', 'symptom', 'sinus',
            'nausea', 'anxiety', 'detox', 'immune', 'muscle', 'joint', 'heart', 'liver', 'lung', 'blood', 'treatment'}


def norm(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', s.lower())).strip()


# ---------------------------------------------------------------- 1 + 2. FDA index
def build_index():
    os.makedirs(a.labels, exist_ok=True)
    info = json.load(urllib.request.urlopen('https://api.fda.gov/download.json', timeout=60))
    lab = info['results']['drug']['label']
    parts = lab['partitions']
    print(f'FDA drug labels: export date {lab["export_date"]}, {len(parts)} files')
    names_to_ids, texts, n_labels = {}, [], 0
    for i, part in enumerate(parts, 1):
        url = part['file']
        fn = os.path.join(a.labels, url.rsplit('/', 1)[1])
        if not (os.path.exists(fn) and zipfile.is_zipfile(fn)):
            print(f'  [{i}/{len(parts)}] downloading {os.path.basename(fn)} ({part.get("size_mb", "?")} MB) ...', flush=True)
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(url, fn + '.part'); os.replace(fn + '.part', fn); break
                except Exception as e:
                    print('    retry:', e); time.sleep(5)
            else:
                sys.exit('STOPPED: could not download ' + url)
        print(f'  [{i}/{len(parts)}] reading {os.path.basename(fn)} ...', flush=True)
        with zipfile.ZipFile(fn) as z:
            data = json.loads(z.read(z.namelist()[0]))
        for r in data.get('results', []):
            o = r.get('openfda', {}) or {}
            nm = set()
            for key in ('generic_name', 'substance_name'):            # active ingredients only, no brand names
                for v in o.get(key, []) or []:
                    v = norm(v)
                    if v and not (set(v.split()) & EVERYDAY):     # skip vague product names like "pain relief"
                        nm.add(v)
                        for piece in re.split(r'\band\b|,|/', v):   # combination products -> each ingredient
                            piece = piece.strip()
                            if len(piece) > 4 and not (set(piece.split()) & EVERYDAY): nm.add(piece)
            if not nm: continue
            ind = norm(' '.join(r.get('indications_and_usage', []) or []))[:4000]
            tid = len(texts); texts.append(ind); n_labels += 1
            for x in nm: names_to_ids.setdefault(x, []).append(tid)
        del data
        if not a.keep_zips: os.remove(fn)
    with gzip.open(a.index, 'wt') as f:
        json.dump({'export_date': lab['export_date'], 'labels': n_labels, 'names': names_to_ids, 'texts': texts}, f)
    print(f'Index saved: {n_labels:,} labels, {len(names_to_ids):,} drug names -> {a.index}')


if not os.path.exists(a.index):
    build_index()
idx = json.load(gzip.open(a.index, 'rt'))
NAMES, TEXTS = idx['names'], idx['texts']
SALTS = {'hydrochloride', 'hcl', 'sodium', 'potassium', 'calcium', 'magnesium', 'propionate', 'acetate', 'tartrate',
         'succinate', 'sulfate', 'phosphate', 'citrate', 'maleate', 'mesylate', 'besylate', 'bromide', 'chloride',
         'fumarate', 'furoate', 'dipropionate', 'valerate', 'hyclate', 'monohydrate', 'trihydrate', 'dihydrate',
         'anhydrous', 'disodium', 'extended', 'release', 'delayed', 'injection', 'tablets', 'oral', 'topical',
         'usp', 'er', 'xr', 'sr', 'dr', 'odt', 'hbr', 'base', 'free', 'acid', 'g', 'v', 'benzathine', 'procaine'}
for nm in list(NAMES):        # "fluticasone propionate" -> also "fluticasone"; "amoxicillin and clavulanate potassium" -> each part
    for part in re.split(r'\band\b|,', nm):
        w = [x for x in part.split() if x not in SALTS]
        for base in (' '.join(w), w[0] if w else ''):
            if len(base) > 4 and base not in NAMES and not (set(base.split()) & EVERYDAY):
                NAMES.setdefault(base, [])
            if base in NAMES and base != nm:
                NAMES[base] = list(set(NAMES[base]) | set(idx['names'].get(nm, [])))
NAMESET = set(NAMES)
print(f'FDA index: {idx["labels"]:,} labels, {len(NAMES):,} drug names (export {idx["export_date"]})')

# ---------------------------------------------------------------- 3. medications per condition
if not os.path.exists(a.data):
    sys.exit(f'STOPPED: {a.data} not found in this folder.')
per_cond = {}
for line in open(a.data, encoding='utf-8'):
    try: msgs = json.loads(line)['messages']
    except Exception: continue
    for m in msgs:
        if m.get('role') != 'assistant' or 'MEDICATIONS:' not in m.get('content', ''): continue
        c, md = COND_RE.search(m['content']), MED_RE.search(m['content'])
        if c and md:
            per_cond.setdefault(c.group(1).strip(), md.group(1).strip())   # first report per condition
print(f'Conditions with a medication line: {len(per_cond):,}')

EX_RE = re.compile(r'(?:such as|e\.g\.?,?|like|including|for example,?)\s+(.+?)(?:\)|;|\.\s|, to |, which | to | for |$)', re.I)
GENERIC_WORDS = {'disease', 'syndrome', 'disorder', 'acute', 'chronic', 'type', 'with', 'without', 'the', 'and',
                 'of', 'in', 'due', 'to', 'possible', 'other', 'unspecified', 'condition', 'primary', 'secondary'}


def drugs_in(text):
    """FDA drug names found in the text (longest names first), plus example names not found in FDA."""
    t = norm(text); words = t.split(); found = []
    i = 0
    while i < len(words):
        for n in (4, 3, 2, 1):
            g = ' '.join(words[i:i + n])
            if len(g) > 3 and g in NAMESET:
                found.append(g); i += n; break
        else:
            i += 1
    not_found = []
    for ex in EX_RE.findall(text):
        for piece in re.split(r',|\bor\b|\band\b', ex):
            pc = norm(piece)
            pc = re.sub(r'\s*\be g\b.*$', '', pc).strip()
            if pc and len(pc.split()) <= 3 and pc not in NAMESET and not any(f in pc or pc in f for f in found):
                not_found.append(pc)
    return list(dict.fromkeys(found)), list(dict.fromkeys(not_found))


def label_mentions(cond, drug):
    c = norm(re.sub(r'\(.*?\)', ' ', cond))
    key = [w for w in c.split() if len(w) > 3 and w not in GENERIC_WORDS]
    for tid in NAMES.get(drug, []):
        tx = TEXTS[tid]
        if c and c in tx: return True
        if key and all(re.search(r'\b' + re.escape(w[:max(5, len(w) - 2)]), tx) for w in key): return True
    return False


NON_DRUG = re.compile(r'therapy|surgery|rest|ice|diet|exercise|fluids|hydration|counsel|rehab|support|oxygen|'
                      r'pain|nausea|vomit|fatigue|headache|fever|cough|itch|swelling|anxiety|diarrh|constipation|symptom')


def kind(n):
    if NON_DRUG.search(n): return 'not_a_drug'
    if n.endswith('s') and not n.endswith('ss'): return 'medicine_type'
    return 'other_name'


rows, S = [], dict(conditions=0, no_medicine_advised=0, class_only=0, with_fda_drug=0, label_match=0,
                   drugs_named=0, drugs_in_fda=0, example_names_not_in_fda=0, nf_medicine_type=0, nf_not_a_drug=0, nf_other_name=0)
for cond, med in sorted(per_cond.items()):
    S['conditions'] += 1
    if med.lower().startswith('no ') or 'no routine' in med.lower() or 'no specific' in med.lower():
        S['no_medicine_advised'] += 1
        rows.append([cond, med, '', '', 'no medicine advised']); continue
    found, nf = drugs_in(med)
    S['drugs_named'] += len(found) + len(nf); S['drugs_in_fda'] += len(found); S['example_names_not_in_fda'] += len(nf)
    for n in nf: S['nf_' + kind(n)] += 1
    if not found:
        S['class_only'] += 1
        rows.append([cond, med, '', '; '.join(nf), 'no FDA drug name found']); continue
    S['with_fda_drug'] += 1
    hit = [d for d in found if label_mentions(cond, d)]
    if hit: S['label_match'] += 1
    rows.append([cond, med, '; '.join(found), '; '.join(nf),
                 'label mentions condition: ' + ', '.join(hit) if hit else 'FDA drug, label does not list this condition'])

with open('fda_check_conditions.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['condition', 'medications', 'FDA drugs found', 'names not found in FDA', 'result']); w.writerows(rows)
S['fda_export_date'] = idx['export_date']; S['fda_labels'] = idx['labels']; S['data'] = a.data
json.dump(S, open('fda_check_summary.json', 'w'), indent=2)

print('\n================ FDA CHECK ================')
print(f'Conditions checked:                          {S["conditions"]:,}')
print(f'  no medicine advised:                       {S["no_medicine_advised"]:,}')
print(f'  medicine class only (no drug name):        {S["class_only"]:,}')
print(f'  named at least one FDA-labelled drug:      {S["with_fda_drug"]:,}')
print(f'    ...and a label lists the condition:      {S["label_match"]:,}')
print(f'Drug names written:                          {S["drugs_named"]:,}')
print(f'  found in FDA labels:                       {S["drugs_in_fda"]:,}')
print(f'  example names not found in FDA:           {S["example_names_not_in_fda"]:,}')
print(f'    medicine types (e.g. "corticosteroids"):  {S["nf_medicine_type"]:,}')
print(f'    not a drug (therapy, symptom words):     {S["nf_not_a_drug"]:,}')
print(f'    other names (brands, rare, misspelled):  {S["nf_other_name"]:,}')
print('Saved: fda_check_summary.json, fda_check_conditions.csv')