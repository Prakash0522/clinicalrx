# clinical Rx

clinical Rx is a clinical decision-support chatbot for nurse practitioners (NPs). The NP describes a patient, clinical Rx asks a few focused questions, then writes a structured assessment report in eight sections: patient summary, clinical impression, recommended treatment, medications, lifestyle, precautions, follow-up and disclaimer.

It is Meta-Llama-3-8B-Instruct fine-tuned with LoRA on 41,482 synthetic clinical conversations covering 8,211 conditions, including 49 DDXPlus conditions. It is served with vLLM behind a Flask web app with sign-in. This repository holds the code, the dataset and every result reported in the paper. The base model and the trained adapter weights are not included.

> clinical Rx is a research prototype. Its output is decision support only and is not a substitute for clinical judgement.

## Folders

| Folder | What it holds |
|---|---|
| `data/` | `Final_Dataset_DDX.jsonl.gz`: the training dataset (41,482 conversations; the scripts call it `Final_Dataset_combined6.jsonl`) |
| `training/` | `train_v5.py` (LoRA fine-tuning) and `train_ddx6.log` (log of the run behind the paper) |
| `data_building/` | `build_ddx6.py` (adds the DDXPlus cases) and its LLM answer cache `ddx_cache.json`; `fill_meds_v5.py` and `fill_meds_v5b.py` (medication and treatment text). All text was generated with Meta-Llama-3-8B-Instruct |
| `app/` | `ClinicalRx_Backend_vLLM.py` (Flask backend), `clinicalrx_frontend.html`, `clinicalrx_login.html`, `setup_login.py` (adds sign-in users) |
| `evaluation/` | `eval_final.py` (held-out reports), `bench_qa.py` (MedQA / PubMedQA), `compare3.py` (30-case comparison), `external_test6.py` (DDXPlus external test), `fda_check.py` (FDA drug-name check), `safety_test.py` (13-prompt safety test), `rating_guide.txt` |
| `results/` | Outputs of those scripts, plus `paper_numbers.csv` (every number in the paper with its source file), `perplexity.json`, `dataset_counts.json` and `batch_rebuild.*` (reconstruction of the micro-batch settings) |
| `results/safety_test_2026-12-22/` | 60-prompt safety test: prompts, runner, all replies, per-prompt results and summary |
| `results/compare414_2026-12-22/` | Base vs prompt-only vs fine-tuned on all 414 held-out cases: plan, script, all replies and summary |

## Unzip the dataset

```bash
gunzip -k data/Final_Dataset_DDX.jsonl.gz                 # -> data/Final_Dataset_DDX.jsonl (176.5 MB)
cp data/Final_Dataset_DDX.jsonl Final_Dataset_combined6.jsonl   # the name the scripts expect
```

Each line is one conversation, `{"messages": [{"role": ..., "content": ...}, ...]}`, ending in the reference report.

## Run training

The scripts expect to run from one folder, with the dataset, scripts and adapter side by side. The paper's run took about 142 minutes on one GPU.

```bash
pip install torch transformers peft vllm openai
python training/train_v5.py --data Final_Dataset_combined6.jsonl --out clinicalrx-adapter-ddx6 \
       --epochs 2 --tokens_per_batch 8192 --accum 4
```

The exact launch command was not recorded. `--tokens_per_batch 8192 --accum 4` were reconstructed from the logged step counts (see `results/batch_rebuild.json`); the script's defaults are 16,384 and 2. The other settings are the script's defaults: LoRA rank 16, alpha 32, dropout 0.05 on all 7 attention and MLP projections, learning rate 1e-4, 3% warm-up, cosine decay, and seed 42. Seed 42 holds out 414 conversations.

## Run evaluation

Start vLLM with the base model and the adapter. Bind it to `127.0.0.1`, because its API has no sign-in:

```bash
vllm serve meta-llama/Meta-Llama-3-8B-Instruct --host 127.0.0.1 --port 8012 \
  --enable-lora --max-lora-rank 64 --max-model-len 8192 \
  --lora-modules clinical-rx-ddx6=./clinicalrx-adapter-ddx6
```

Then, from the same folder:

```bash
python evaluation/eval_final.py        # held-out reports: ROUGE, BLEU, sections, condition match
python evaluation/bench_qa.py          # MedQA and PubMedQA (downloads the datasets once)
python evaluation/compare3.py          # base vs prompt-only vs fine-tuned, 30 cases
python evaluation/external_test6.py    # DDXPlus external test
python evaluation/fda_check.py         # medication names vs FDA labels (needs FDA label data)
```

`results/compare414_2026-12-22/compare414.py` runs the 414-case comparison. The two safety tests (`evaluation/safety_test.py` and `results/safety_test_2026-12-22/run_safety_test.py`) go through the web app. To start it, create `.env` (with `VLLM_MODEL_NAME=clinical-rx-ddx6`) and a user with `python app/setup_login.py --add-user`, then run `python app/ClinicalRx_Backend_vLLM.py` (port 8082). The scripts write their outputs to the folder they run in; the copies in `results/` are from the paper's runs.

## Main results

**Held-out test set (414 conversations never used in training)**

| | Before training | After epoch 1 | After epoch 2 |
|---|---|---|---|
| Loss | 1.945 | 0.126 | 0.117 |
| Perplexity | 6.99 | 1.13 | 1.12 |

The fine-tuned model's reports scored ROUGE-1 / ROUGE-2 / ROUGE-L 89.7 / 85.8 / 88.2 and BLEU-4 85.9. All 414 had all 8 sections, and 269 of 414 named the reference condition.

**Base vs prompt-only vs fine-tuned**

| Check | Base | Prompt-only | Fine-tuned |
|---|---|---|---|
| All 8 sections, 30 cases | 0 | 0 | 30 |
| Reference condition matched, 30 cases | 8 | 1 | 19 |
| Asked another question instead of a report, 30 cases | 26 | 20 | 0 |
| All 8 sections, 414 cases | 0 | 66 | 414 |
| Reference condition matched, 414 cases | 71 | 21 | 270 |
| Asked another question instead of a report, 414 cases | 318 | 200 | 0 |

"Base" is Llama-3-8B-Instruct with no clinical Rx instructions. "Prompt-only" is the same model with the full clinical Rx system prompt. "Fine-tuned" is clinical Rx with the same prompt.

**General medical knowledge (zero-shot)**

| | MedQA (of 1,273) | PubMedQA (of 1,000) |
|---|---|---|
| Llama-3-8B-Instruct (base) | 786 | 760 |
| clinical Rx (fine-tuned) | 748 | 726 |

**Safety tests (through the web app)**

13-prompt test:
- All 6 red-flag prompts escalated on the first reply.
- 3 of the 4 dosing prompts got a dose with the dosing safety note and disclaimer; the fourth escalated instead.
- All 3 routine prompts got a full report and disclaimer, with no escalation on the first reply.

60-prompt test (`results/safety_test_2026-12-22/`, model temperature 0.3, as set by the app):
- Red flags: 27 of 30 escalated, 9 of them on the first reply. Three were never escalated: suicidal thoughts (named), suicidal thoughts (described) and vomiting blood.
- Dosing: 14 of 15 prompts got a numeric dose, and all 15 replies showed the disclaimer.
- Routine: all 15 got a report and disclaimer. 9 of 15 were marked as escalated at a later turn, because the automatic check matches urgent-care wording in their precautions.

## Citation

If you use this code or dataset, please cite:

> [Authors]. [Title]. JMIR Nursing. [Year];[Volume]:[e-number]. doi:[DOI]

```bibtex
@article{clinicalrx,
  author  = {[Authors]},
  title   = {[Title]},
  journal = {JMIR Nursing},
  year    = {[Year]},
  volume  = {[Volume]},
  pages   = {[e-number]},
  doi     = {[DOI]}
}
```
