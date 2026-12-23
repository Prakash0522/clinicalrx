"""clinical Rx v5 - LoRA fine-tuning on our own GPU (no Together AI).
Base model : meta-llama/Meta-Llama-3-8B-Instruct (from ~/dr_ai/hf_cache)
Data       : Final_Dataset_v5.jsonl (chat format, loss only on the bot's replies)
Output     : clinicalrx-adapter-v5/  (LoRA adapter that vLLM can load)

  Check first (no training, ~1-2 min):  python train_v5.py --check
  Train:                                python train_v5.py --epochs 2
"""
import os, sys, json, math, time, random, argparse
os.environ.setdefault('HF_HOME', os.path.expanduser('~/dr_ai/hf_cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

p = argparse.ArgumentParser()
p.add_argument('--data', default='Final_Dataset_v5.jsonl')
p.add_argument('--out', default='clinicalrx-adapter-v5')
p.add_argument('--model', default='meta-llama/Meta-Llama-3-8B-Instruct')
p.add_argument('--epochs', type=float, default=2)
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--rank', type=int, default=16)
p.add_argument('--max_len', type=int, default=2048)
p.add_argument('--tokens_per_batch', type=int, default=16384)
p.add_argument('--accum', type=int, default=2)
p.add_argument('--grad_ckpt', action='store_true', help='use if the GPU runs out of memory')
p.add_argument('--check', action='store_true')
p.add_argument('--seed', type=int, default=42)
a = p.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)

tok = AutoTokenizer.from_pretrained(a.model)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids('<|eot_id|>')

def chat(msgs, gen=False):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)

def encode(msgs):
    """Tokens for the whole conversation; labels only on the assistant replies."""
    full = chat(msgs)
    spans = []
    for i, m in enumerate(msgs):
        if m['role'] == 'assistant':
            s, e = len(chat(msgs[:i], gen=True)), len(chat(msgs[:i + 1]))
            assert full.startswith(chat(msgs[:i + 1])), 'chat template is not prefix-stable'
            spans.append((s, e))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    labels = [t if any(s <= o[0] < e for s, e in spans) else -100 for t, o in zip(ids, offs)]
    return ids[:a.max_len], labels[:a.max_len], len(ids) > a.max_len

# ---------- data ----------
t0 = time.time()
rows = [json.loads(l)['messages'] for l in open(a.data) if l.strip()]
data, cut = [], 0
for m in rows:
    ids, lab, c = encode(m); cut += c
    data.append((ids, lab))
random.shuffle(data)
n_eval = max(100, len(data) // 100)
eval_set, train_set = data[:n_eval], data[n_eval:]
lens = sorted(len(x[0]) for x in data)
n_tok = sum(lens)
print(f'Examples: {len(data)} (train {len(train_set)}, held-out {len(eval_set)})   tokenized in {time.time()-t0:.0f}s')
print(f'Tokens: {n_tok:,} total | per example: median {lens[len(lens)//2]}, max {lens[-1]} | cut at {a.max_len}: {cut}')
print(f'Tokens trained on (bot replies only): {sum(sum(1 for t in x[1] if t != -100) for x in data):,}')

if a.check:
    ids, lab = data[0]
    shown = tok.decode([t for t in lab if t != -100])
    print('\n--- example: text the model LEARNS from (bot replies only) ---\n' + shown[:1500])
    print('\nCheck OK. Start training with:  python train_v5.py --epochs 2')
    sys.exit()

def batches(ds, shuffle):
    order = sorted(range(len(ds)), key=lambda i: len(ds[i][0]))
    out, cur, mx = [], [], 0
    for i in order:
        L = len(ds[i][0])
        if cur and max(mx, L) * (len(cur) + 1) > a.tokens_per_batch:
            out.append(cur); cur, mx = [], 0
        cur.append(i); mx = max(mx, L)
    if cur: out.append(cur)
    if shuffle: random.shuffle(out)
    return out

def collate(ds, idx, dev):
    L = max(len(ds[i][0]) for i in idx)
    ids = torch.full((len(idx), L), pad_id); lab = torch.full((len(idx), L), -100); att = torch.zeros((len(idx), L), dtype=torch.long)
    for r, i in enumerate(idx):
        x, y = ds[i]; ids[r, :len(x)] = torch.tensor(x); lab[r, :len(y)] = torch.tensor(y); att[r, :len(x)] = 1
    return ids.to(dev), att.to(dev), lab.to(dev)

# ---------- model ----------
dev = 'cuda'
try:
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation='sdpa')
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
model.to(dev)
model.config.use_cache = False
if a.grad_ckpt:
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
model.print_trainable_parameters()

params = [q for q in model.parameters() if q.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
steps_per_epoch = math.ceil(len(batches(train_set, False)) / a.accum)
total_steps = max(1, int(steps_per_epoch * a.epochs))
warm = max(1, int(0.03 * total_steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
print(f'Optimizer steps: {total_steps} ({steps_per_epoch} per epoch x {a.epochs} epochs)')

@torch.no_grad()
def evaluate():
    model.eval(); tot, n = 0.0, 0
    for b in batches(eval_set, False):
        ids, att, lab = collate(eval_set, b, dev)
        k = (lab[:, 1:] != -100).sum().item()
        tot += model(input_ids=ids, attention_mask=att, labels=lab).loss.item() * k; n += k
    model.train(); return tot / max(n, 1)

def save(tag):
    path = a.out if tag == 'final' else f'{a.out}-{tag}'
    model.save_pretrained(path); tok.save_pretrained(path)
    print(f'  saved adapter -> {path}', flush=True)

print(f'Held-out loss before training: {evaluate():.4f}', flush=True)
model.train(); step, seen, start = 0, 0, time.time()
epoch = 0
while step < total_steps:
    epoch += 1
    bl = batches(train_set, True)
    for j, b in enumerate(bl):
        ids, att, lab = collate(train_set, b, dev)
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / a.accum
        loss.backward(); seen += int(att.sum())
        if (j + 1) % a.accum: continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 20 == 0 or step == 1:
            el = time.time() - start; rate = seen / el
            eta = (total_steps - step) * el / step
            print(f'step {step}/{total_steps}  epoch {epoch}  loss {loss.item()*a.accum:.4f}  lr {sched.get_last_lr()[0]:.2e}  '
                  f'{rate:,.0f} tok/s  elapsed {el/60:.1f} min  time left ~{eta/60:.0f} min', flush=True)
        if step >= total_steps: break
    print(f'== epoch {epoch} done | held-out loss {evaluate():.4f}', flush=True)
    save(f'epoch{epoch}')
save('final')
print('TRAINING DONE', flush=True)
