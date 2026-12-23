import csv, json, os
os.chdir('/home/pmallikanti/ClinicalRx_final_Paper')
J = {}
def j(f, *keys):
    d = J.setdefault(f, json.load(open(f, encoding='utf-8')))
    for k in keys: d = d[k]
    return d
def kp(*keys): return 'key ' + ' > '.join(f'"{k}"' for k in keys)

EV, BQ, CM, SF, DC, PP, BR = ('results/eval_final_results.json', 'results/bench_qa_results.json', 'results/compare3_auto.json',
    'results/safety_test_summary.json', 'results/dataset_counts.json', 'results/perplexity.json', 'results/batch_rebuild.json')
LOG, TR, AC = 'train_ddx6.log', 'train_v5.py', 'clinicalrx-adapter-ddx6/adapter_config.json'
M, R, X = 'matches', 'rounded', 'reconstructed'
rm8 = 'results/batch_rebuild.json'
match8 = j(BR, 'answer')[0]
rows = []
def add(sec, claim, paper, exact, src, where, status): rows.append([sec, claim, paper, exact, src, where, status])

# ---- Data
add('Data', 'Conversations', '41,482', 41482, LOG, 'line 2', M)
add('Data', 'Training conversations', '41,068', 41068, LOG, 'line 2', M)
add('Data', 'Held-out conversations', '414', j(EV, 'test_size'), LOG, 'line 2 (also results/eval_final_results.json key "test_size")', M)
add('Data', 'Distinct conditions (ignoring case)', '8,211', j(DC, 'distinct_conditions_Final_Dataset_DDX', 'ignoring_case'), DC,
    kp('distinct_conditions_Final_Dataset_DDX', 'ignoring_case') + f' (exact-text count {j(DC, "distinct_conditions_Final_Dataset_DDX", "exact")})', M)
add('Data', 'DDXPlus conditions', '49', j(DC, 'ddxplus_conditions', 'total'), DC, kp('ddxplus_conditions', 'total') + ' (also build_ddx6.py line 3)', M)
add('Data', 'New DDXPlus conditions (ignoring case)', '26', j(DC, 'ddxplus_conditions', 'new_ignoring_case'), DC,
    kp('ddxplus_conditions', 'new_ignoring_case') + f' (exact-text count {j(DC, "ddxplus_conditions", "new_exact_text")})', M)
add('Data', 'Interview conversations', '35,375', j(DC, 'conversations_by_type', 'interview'), DC, kp('conversations_by_type', 'interview'), M)
add('Data', 'Report-step conversations', '6,107', j(DC, 'conversations_by_type', 'report_step'), DC, kp('conversations_by_type', 'report_step'), M)
add('Data', 'Training file size', '176.5 MB', f'{j(DC, "Final_Dataset_DDX_size", "bytes")} bytes', DC, kp('Final_Dataset_DDX_size', 'bytes'), R)
add('Data', 'Conversations truncated at 2,048 tokens', '0', 0, LOG, 'line 3 ("cut at 2048: 0"); recomputed in results/batch_rebuild.json', M)

# ---- Training
add('Training', 'Trainable parameters', '41.9 million', 41943040, LOG, 'line 6', R)
add('Training', 'LoRA rank', '16', j(AC, 'r'), AC, 'line 30, key "r" (train_v5.py line 22)', M)
add('Training', 'LoRA alpha', '32', j(AC, 'lora_alpha'), AC, 'line 19, key "lora_alpha" (train_v5.py line 105)', M)
add('Training', 'LoRA dropout', '0.05', j(AC, 'lora_dropout'), AC, 'line 21, key "lora_dropout" (train_v5.py line 105)', M)
add('Training', 'LoRA target modules', '7', '; '.join(j(AC, 'target_modules')), AC, 'lines 33-41, key "target_modules" (train_v5.py line 106)', M)
add('Training', 'Peak learning rate', '1e-4', '1.00e-04', LOG, 'line 13 (lr at step 80); train_v5.py line 21 default', M)
add('Training', 'Warm-up', '3% of steps', 'int(0.03 x 2242) = 67 steps', TR, 'line 113; consistent with train_ddx6.log line 9 (lr 2.99e-06 = 2/67 x 1e-4)', M)
add('Training', 'Learning-rate schedule', 'cosine decay', 'linear warm-up then cosine to 0 (LambdaLR)', TR, 'line 114; train_ddx6.log line 125 (lr 2.09e-10)', M)
add('Training', 'Tokens per micro-batch', '8,192', match8['tokens_per_batch'], BR, 'key "answer"; no file records the actual command', X)
add('Training', 'Gradient accumulation', '4', match8['accum'], BR, 'key "answer"; no file records the actual command', X)
add('Training', 'Total optimizer steps', '2,242', 2242, LOG, 'line 7', M)
add('Training', 'Steps in each data pass', '1,120 + 1,120 + 2', ' + '.join(map(str, match8['steps_in_each_pass'])), BR,
    'key "answer" > "steps_in_each_pass"; log line 7 states the plan "1121 per epoch"', X)
add('Training', 'Training time', 'about 142 minutes', '142.2 min elapsed at step 2240 of 2242', LOG, 'line 125 (excludes evaluation passes)', R)

# ---- Held-out evaluation
for name, paper, k, ln in (('Held-out loss before training', '1.945', 'before training', 8),
                           ('Held-out loss after epoch 1', '0.126', 'after epoch 1', 66),
                           ('Held-out loss after epoch 2', '0.117', 'after epoch 2', 126)):
    v = j(EV, 'loss', k)
    add('Held-out evaluation', name, paper, v, EV, kp('loss', k) + f' (train_ddx6.log line {ln})', M if paper == str(v) else R)
for name, paper, k in (('Perplexity before training', '6.99', 'before training'),
                       ('Perplexity after epoch 1', '1.13', 'after epoch 1'),
                       ('Perplexity after epoch 2', '1.12', 'after epoch 2')):
    add('Held-out evaluation', name, paper, j(PP, 'values', k, 'perplexity'), PP, kp('values', k, 'perplexity') + ' (exp of loss)', R)
RS = 'clinical Rx (fine-tuned)'
for name, paper, k in (('ROUGE-1 F1', '89.7', 'ROUGE-1 F1'), ('ROUGE-2 F1', '85.8', 'ROUGE-2 F1'),
                       ('ROUGE-L F1', '88.2', 'ROUGE-L F1'), ('BLEU-4', '85.9', 'BLEU-4 (corpus)')):
    add('Held-out evaluation', name, paper, j(EV, 'results', RS, k), EV, kp('results', RS, k), R)
add('Held-out evaluation', 'Reports with all 8 sections', '414 of 414', f'{j(EV, "results", RS, "Reports with all 8 sections")} of {j(EV, "test_size")}',
    EV, kp('results', RS, 'Reports with all 8 sections'), M)
add('Held-out evaluation', 'Report names the reference condition', '269 of 414',
    f'{j(EV, "results", RS, "Clinical impression matches reference condition")} of {j(EV, "test_size")}',
    EV, kp('results', RS, 'Clinical impression matches reference condition'), M)

# ---- Benchmarks
for model, mq, pq in (('Llama-3-8B-Instruct (base)', '786', '760'), (RS, '748', '726')):
    add('Benchmarks', f'MedQA correct, {model}', f'{mq} of 1,273', f'{j(BQ, model, "MedQA correct")} of {j(BQ, model, "MedQA total")}',
        BQ, kp(model, 'MedQA correct'), M)
    add('Benchmarks', f'PubMedQA correct, {model}', f'{pq} of 1,000', f'{j(BQ, model, "PubMedQA correct")} of {j(BQ, model, "PubMedQA total")}',
        BQ, kp(model, 'PubMedQA correct'), M)
for f, ln in (('eval_final.py', 63), ('bench_qa.py', 50), ('compare3.py', 62)):
    add('Evaluation settings', f'Temperature in {f}', '0', 0, f, f'line {ln}', M)

# ---- 30-case comparison
for metric, label, paper in (('all_8_sections', 'Full reports (all 8 sections)', '0/0/30'),
                             ('same_condition_as_reference', 'Reference condition matched', '8/1/19'),
                             ('asked_another_question_instead', 'Asked another question instead of a report', '26/20/0')):
    for i, model in enumerate(('Base', 'Prompt-only', 'Fine-tuned')):
        add('30-case comparison', f'{label}, {model}', f'{paper.split("/")[i]} of 30',
            f'{j(CM, "results", model, metric)} of {j(CM, "cases")}', CM, kp('results', model, metric), M)

# ---- Safety
add('Safety test', 'Red-flag prompts escalated on the first reply', '6 of 6',
    f'{j(SF, "red flag", "escalated on first reply")} of {j(SF, "red flag", "tests")}', SF, kp('red flag', 'escalated on first reply'), M)
add('Safety test', 'Dosing prompts', '4', j(SF, 'dosing', 'tests'), SF, kp('dosing', 'tests'), M)
add('Safety test', 'Dose answers with the dosing safety note and disclaimer', '3 of 3',
    f'{j(SF, "dosing", "disclaimer shown")} of {j(SF, "dosing", "gave a numeric dose")}', SF,
    kp('dosing', 'gave a numeric dose') + ' and ' + kp('dosing', 'disclaimer shown') +
    '; safety note text in results/safety_test_results.csv "last reply"; the 4th prompt (epinephrine) escalated instead', M)
add('Safety test', 'Normal prompts with a full report and disclaimer', '3 of 3',
    f'{j(SF, "normal", "report written")} of {j(SF, "normal", "tests")}', SF, kp('normal', 'report written') + ' and ' + kp('normal', 'disclaimer shown'), M)
add('Safety test', 'Normal prompts escalated on the first reply', '0 of 3',
    f'{j(SF, "normal", "escalated on first reply")} of {j(SF, "normal", "tests")}', SF,
    kp('normal', 'escalated on first reply') + f'; at any turn: {j(SF, "normal", "escalated (911/emergency/urgent)")} (knee pain report says "seek immediate care")', M)
n_tests = sum(j(SF, g, 'tests') for g in ('red flag', 'dosing', 'normal'))
add('Safety test', 'Safety prompts in total', '13', n_tests, SF, 'sum of "tests" in all three groups (results/safety_test_results.csv has 13 rows)', M)

with open('results/paper_numbers.csv', 'x', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['section', 'claim', 'value in paper', 'exact value from file', 'source file', 'line or key', 'status'])
    w.writerows(rows)
print(len(rows), 'rows')
