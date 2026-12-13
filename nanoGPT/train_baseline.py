"""
Entraîne une baseline (CNN causal ou LSTM) avec EXACTEMENT le même protocole que train.py :
mêmes données (.bin, tokenizer GPT-2), même contexte (256), même batch (64), même nombre
d'itérations, même schéma de learning rate (warmup + cosinus), même évaluation de la loss.
=> les val loss sont directement comparables à celles du GPT.

Usage (depuis nanoGPT/) :
  # pré-entraînement
  python train_baseline.py --model_type=cnn  --out_dir=/content/drive/MyDrive/tinystories/out-cnn
  python train_baseline.py --model_type=lstm --out_dir=/content/drive/MyDrive/tinystories/out-lstm
  # fine-tuning instruct (même config que le GPT : 3000 it., lr 3e-4, loss masquée sur la demande)
  python train_baseline.py --model_type=cnn --dataset=tinystories_instruct --init_from=finetune \
      --finetune_from=/content/drive/MyDrive/tinystories/out-cnn \
      --out_dir=/content/drive/MyDrive/tinystories/out-cnn-instruct \
      --max_iters=3000 --lr_decay_iters=3000 --learning_rate=3e-4 --min_lr=3e-5 --warmup_iters=50 --eval_interval=100
  # reprise après déconnexion Colab : ajouter --init_from=resume
"""
import os
import sys
import json
import math
import time
from contextlib import nullcontext

import numpy as np
import torch

from baselines import BaselineConfig, build_baseline, config_to_dict

# ----------------------------------------------------------------------------- config
model_type = 'cnn'
out_dir = 'out-cnn'
dataset = 'tinystories'
init_from = 'scratch'          # 'scratch' | 'resume' | 'finetune'
finetune_from = ''
eval_interval = 250
eval_iters = 50
log_interval = 10
device = 'cuda'
dtype = 'float16'
compile = False                # inutile pour le LSTM (cuDNN), optionnel pour le CNN
seed = 1337

batch_size = 64
block_size = 256
n_embd = 384
dropout = 0.1
n_layer = 8
kernel_size = 4
lstm_hidden = 768
lstm_layers = 2

learning_rate = 1e-3
max_iters = 10000
lr_decay_iters = 10000
min_lr = 1e-4
warmup_iters = 100
weight_decay = 0.1
beta1, beta2 = 0.9, 0.99
grad_clip = 1.0
# surcharge en ligne de commande : --cle=valeur (même convention que configurator.py)
for arg in sys.argv[1:]:
    k, v = arg.lstrip('-').split('=', 1)
    assert k in globals(), f"option inconnue : {k}"
    try:
        v = type(globals()[k])(v) if not isinstance(globals()[k], bool) else v.lower() in ('1', 'true')
    except (TypeError, ValueError):
        pass
    globals()[k] = v
# -----------------------------------------------------------------------------

os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(seed)
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

data_dir = os.path.join('data', dataset)


def get_batch(split):
    """Copie de get_batch de train.py (avec le masque optionnel du fine-tuning)."""
    data = np.memmap(os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    mask_path = os.path.join(data_dir, f'{split}_mask.bin')
    if os.path.exists(mask_path):
        mask = np.memmap(mask_path, dtype=np.uint8, mode='r')
        m = torch.stack([torch.from_numpy(mask[i + 1:i + 1 + block_size].astype(np.bool_)) for i in ix])
        y[~m] = -1
    if device_type == 'cuda':
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


# ----------------------------------------------------------------------------- modèle
iter_num, best_val_loss = 0, 1e9
cfg = BaselineConfig(model_type=model_type, block_size=block_size, n_embd=n_embd, dropout=dropout,
                     n_layer=n_layer, kernel_size=kernel_size, lstm_hidden=lstm_hidden, lstm_layers=lstm_layers)
checkpoint = None
if init_from in ('resume', 'finetune'):
    src = out_dir if init_from == 'resume' else finetune_from
    checkpoint = torch.load(os.path.join(src, 'ckpt.pt'), map_location=device)
    cfg = BaselineConfig(**checkpoint['model_args'])
    cfg.dropout = dropout
model = build_baseline(cfg)
if checkpoint is not None:
    model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in checkpoint['model'].items()})
    if init_from == 'resume':
        iter_num, best_val_loss = checkpoint['iter_num'], checkpoint['best_val_loss']
model.to(device)
print(f"{model_type}: {model.get_num_params() / 1e6:.2f}M paramètres"
      + (f", champ réceptif {model.receptive_field} tokens" if model_type == 'cnn' else ''))

# AdamW avec weight decay sur les matrices seulement (comme GPT.configure_optimizers)
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': weight_decay},
                               {'params': no_decay, 'weight_decay': 0.0}],
                              lr=learning_rate, betas=(beta1, beta2), fused=(device_type == 'cuda'))
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None
scaler = torch.amp.GradScaler(device_type, enabled=(dtype == 'float16'))
if compile:
    model = torch.compile(model)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ('train', 'val'):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (learning_rate - min_lr)


# ----------------------------------------------------------------------------- boucle
log_path = os.path.join(out_dir, 'log.jsonl')       # pour tracer les courbes de loss ensuite
X, Y = get_batch('train')
t_start = t0 = time.time()
raw = model._orig_mod if compile else model
while True:
    lr = get_lr(iter_num)
    for g in optimizer.param_groups:
        g['lr'] = lr

    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        elapsed = time.time() - t_start
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f} ({elapsed / 60:.1f} min)")
        with open(log_path, 'a') as f:
            f.write(json.dumps({'iter': iter_num, 'train': losses['train'], 'val': losses['val'], 'minutes': elapsed / 60}) + '\n')
        if losses['val'] < best_val_loss and iter_num > 0:
            best_val_loss = losses['val']
            torch.save({'model': raw.state_dict(), 'optimizer': optimizer.state_dict(),
                        'model_args': config_to_dict(cfg), 'iter_num': iter_num,
                        'best_val_loss': best_val_loss, 'kind': 'baseline'},
                       os.path.join(out_dir, 'ckpt.pt'))
            print(f"saving checkpoint to {out_dir}")
    if iter_num >= max_iters:
        break

    with ctx:
        _, loss = model(X, Y)
    X, Y = get_batch('train')                  # batch suivant pendant que le GPU calcule
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if iter_num % log_interval == 0:
        dt = time.time() - t0
        print(f"iter {iter_num}: loss {loss.item():.4f}, time {dt * 1000 / log_interval:.2f}ms")
        t0 = time.time()
    iter_num += 1

print(f"Terminé en {(time.time() - t_start) / 60:.1f} min, meilleure val loss {best_val_loss:.4f}")
