# clinical Rx

Code and results for clinical Rx, a clinical decision-support chatbot for nurse practitioners.
The model is Meta-Llama-3-8B-Instruct with a LoRA adapter (`clinical-rx-ddx6`), served with vLLM.

The training dataset is in `data/Final_Dataset_DDX.jsonl.gz` (gzip; 41,482 conversations, 176.5 MB uncompressed; the training scripts call it `Final_Dataset_combined6.jsonl`). Unpack it with `gunzip -k data/Final_Dataset_DDX.jsonl.gz`.
The base model and the adapter weights are not in this repository.

| Folder | What it holds |
|---|---|
| `data/` | `Final_Dataset_DDX.jsonl.gz`: the training dataset (41,482 conversations); the seed-42 split in `train_v5.py` holds out 414 of them |
| `training/` | `train_v5.py` (LoRA fine-tuning script) and `train_ddx6.log` (log of the ddx6 training run) |
| `data_building/` | `build_ddx6.py` (adds DDXPlus cases), its LLM answer cache `ddx_cache.json`, and `fill_meds_v5.py` / `fill_meds_v5b.py` (medication and treatment text, generated with Meta-Llama-3-8B-Instruct) |
| `app/` | `ClinicalRx_Backend_vLLM.py` (Flask backend), `clinicalrx_frontend.html`, `clinicalrx_login.html`, `setup_login.py` (creates sign-in users) |
| `evaluation/` | Evaluation scripts: held-out reports (`eval_final.py`), MedQA/PubMedQA (`bench_qa.py`), 30-case comparison (`compare3.py`), DDXPlus external test (`external_test6.py`), FDA drug-name check (`fda_check.py`), 13-prompt safety test (`safety_test.py`), clinician rating guide |
| `results/` | Outputs of those scripts, plus `paper_numbers.csv` (every number in the paper with its source), `perplexity.json`, `dataset_counts.json`, `batch_rebuild.*` (reconstruction of the micro-batch settings) |
| `results/safety_test_2026-12-22/` | 60-prompt safety test: prompts, runner script, all replies, per-prompt results and summary |
| `results/compare414_2026-12-22/` | Base vs prompt-only vs fine-tuned on all 414 held-out cases: plan, script, all replies, summary |

## Running

- The scripts expect the files in one folder, as on the original server (for example the unpacked dataset as `Final_Dataset_combined6.jsonl` or `Final_Dataset_DDX.jsonl` next to the scripts, and vLLM on `127.0.0.1:8012`). Adjust the paths for your setup.
- The backend reads `VLLM_*` settings from a `.env` file and sign-in users from `users.json`; create them with `setup_login.py`. Neither file is included.
- Start vLLM bound to `127.0.0.1`: its API has no sign-in.

The model's output is for decision support only and is not a substitute for clinical judgement.
