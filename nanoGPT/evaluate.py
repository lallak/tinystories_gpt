"""
Évaluation chiffrée et comparable de tous les modèles (GPT, CNN, LSTM, modèle de référence HF).

Deux familles de métriques :

1) Loss / perplexité sur le jeu de validation (mêmes fenêtres de 256 tokens pour tous les
   modèles, choisies de façon déterministe => comparaison équitable).
     --data=tinystories           pour les modèles pré-entraînés
     --data=tinystories_instruct  pour les modèles fine-tunés (loss uniquement sur l'histoire)

2) Qualité des histoires générées à partir de N demandes du jeu de validation instruct :
     - respect_mots   : % des mots imposés ("Use the words ...") présents dans l'histoire
     - dialogue_ok    : % d'histoires avec des guillemets quand le dialogue est demandé
     - fin_naturelle  : % d'histoires terminées par <|endoftext|> avant max_new_tokens
     - longueur       : nombre moyen de tokens générés
     - distinct_2     : diversité lexicale (bigrammes distincts / total, sur toutes les histoires)
     - repet_4        : % de 4-grammes répétés à l'intérieur d'une même histoire (radotage)
     - ppl_juge       : perplexité de l'histoire mesurée par un modèle externe
                        (roneneldan/TinyStories-33M) => proxy de la fluidité/grammaire

Usage (depuis nanoGPT/, avec data/tinystories et data/tinystories_instruct en place) :
  python evaluate.py --models="GPT-10k=/content/drive/MyDrive/tinystories/out-tinystories-instruct,\
GPT-20k=/content/drive/MyDrive/tinystories/out-tinystories-instruct-20k,\
CNN=/content/drive/MyDrive/tinystories/out-cnn-instruct,LSTM=/content/drive/MyDrive/tinystories/out-lstm-instruct" \
      --data=tinystories_instruct --n_prompts=100
  python evaluate.py --models="GPT-20k=...out-tinystories-20k,CNN=...out-cnn,LSTM=...out-lstm,REF-33M=hf:roneneldan/TinyStories-33M" \
      --data=tinystories --n_prompts=0
Résultats : results_<data>.csv (tableau) et stories_<data>.jsonl (histoires générées).
"""
import os
import re
import sys
import json
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import tiktoken

# ----------------------------------------------------------------------------- config
models = ''                 # "Nom=chemin,Nom2=chemin2" ; chemin = out_dir ou "hf:<repo>"
data = 'tinystories_instruct'
n_windows = 400             # nombre de fenêtres de validation pour la perplexité
block_size = 256
batch_size = 32
n_prompts = 100             # 0 = pas de génération
max_new_tokens = 400
temperature = 0.6
top_k = 40
seed = 1337
judge = 'roneneldan/TinyStories-33M'   # '' pour désactiver le juge
device = 'cuda' if torch.cuda.is_available() else 'cpu'
for arg in sys.argv[1:]:
    k, v = arg.lstrip('-').split('=', 1)
    assert k in globals(), f"option inconnue : {k}"
    globals()[k] = type(globals()[k])(v) if isinstance(globals()[k], (int, float)) else v
# -----------------------------------------------------------------------------

enc = tiktoken.get_encoding('gpt2')
EOT = enc.eot_token
data_dir = os.path.join('data', data)


# ----------------------------------------------------------------------------- chargement
class HFWrapper(torch.nn.Module):
    """Donne à un modèle Hugging Face la même interface que GPT (logits, loss)."""

    def __init__(self, repo):
        super().__init__()
        from transformers import AutoModelForCausalLM
        self.m = AutoModelForCausalLM.from_pretrained(repo)   # tokenizer GPT-Neo = BPE GPT-2 (même vocabulaire)

    def get_num_params(self):
        return sum(p.numel() for p in self.m.parameters())

    def forward(self, idx, targets=None):
        logits = self.m(idx).logits.float()
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss


def load_model(path):
    if path.startswith('hf:'):
        return HFWrapper(path[3:]).to(device).eval()
    ckpt = torch.load(os.path.join(path, 'ckpt.pt'), map_location=device)
    sd = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}
    if ckpt.get('kind') == 'baseline':
        from baselines import BaselineConfig, build_baseline
        model = build_baseline(BaselineConfig(**ckpt['model_args']))
    else:
        from model import GPTConfig, GPT
        model = GPT(GPTConfig(**ckpt['model_args']))
    model.load_state_dict(sd)
    return model.to(device).eval()


# ----------------------------------------------------------------------------- 1) perplexité
@torch.no_grad()
def val_loss(model):
    tok = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    mpath = os.path.join(data_dir, 'val_mask.bin')
    mask = np.memmap(mpath, dtype=np.uint8, mode='r') if os.path.exists(mpath) else None
    starts = np.linspace(0, len(tok) - block_size - 2, n_windows).astype(np.int64)  # déterministe
    tot, cnt = 0.0, 0
    for b in range(0, len(starts), batch_size):
        ix = starts[b:b + batch_size]
        x = torch.tensor(np.stack([tok[i:i + block_size] for i in ix]).astype(np.int64), device=device)
        y = torch.tensor(np.stack([tok[i + 1:i + 1 + block_size] for i in ix]).astype(np.int64), device=device)
        if mask is not None:
            m = torch.tensor(np.stack([mask[i + 1:i + 1 + block_size] for i in ix]).astype(bool), device=device)
            y[~m] = -1
        logits, _ = model(x, y)
        l = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1),
                            ignore_index=-1, reduction='sum')
        tot += l.item()
        cnt += (y != -1).sum().item()
    return tot / cnt


# ----------------------------------------------------------------------------- 2) génération
def load_prompts(n):
    """Récupère les demandes du val instruct grâce au masque (0 = demande, 1 = histoire)."""
    d = os.path.join('data', 'tinystories_instruct')
    tok = np.memmap(os.path.join(d, 'val.bin'), dtype=np.uint16, mode='r')
    mask = np.memmap(os.path.join(d, 'val_mask.bin'), dtype=np.uint8, mode='r')
    starts = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=1) == -1)   # début de chaque demande
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(starts) - 1, size=min(n, len(starts) - 1), replace=False))
    prompts = []
    for c in chosen:
        s, e = starts[c], starts[c + 1]
        seg_mask = np.asarray(mask[s:e])
        p_end = int(np.argmax(seg_mask == 1))
        prompts.append({'prompt_ids': tok[s:s + p_end].astype(np.int64).tolist(),
                        'reference': enc.decode(tok[s + p_end:e - 1].tolist())})
    return prompts


@torch.no_grad()
def generate(model, prompt_ids):
    idx = torch.tensor([prompt_ids], device=device)
    out = []
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block_size:])          # même fenêtre glissante que chat.py
        logits = logits[:, -1, :].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float('inf')
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        if nxt.item() == EOT:
            return out, True
        out.append(nxt.item())
        idx = torch.cat((idx, nxt), 1)
    return out, False


def required_words(prompt):
    m = re.search(r'Use the words (.+?)\.', prompt)
    return [w.strip().lower() for w in re.split(r', | and ', m.group(1))] if m else []


def word_present(word, story):
    # tolère les formes fléchies simples : "jump" trouvé dans "jumped", "happy" dans "happily"
    stem = word if len(word) <= 4 else word[:-1]
    return re.search(r'\b' + re.escape(stem), story.lower()) is not None


def ngrams(toks, n):
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


@torch.no_grad()
def judge_ppl(judge_model, ids):
    if len(ids) < 2:
        return float('nan')
    x = torch.tensor([[EOT] + ids[:block_size * 2 - 1]], device=device)
    logits, _ = judge_model(x[:, :-1])
    return math.exp(F.cross_entropy(logits[0], x[0, 1:]).item())


# ----------------------------------------------------------------------------- main
def main():
    entries = [m.split('=', 1) for m in models.split(',') if m.strip()]
    assert entries, 'donne --models="Nom=chemin,..."'
    prompts = load_prompts(n_prompts) if n_prompts > 0 else []
    jm = HFWrapper(judge).to(device).eval() if (judge and prompts) else None

    rows, stories_out = [], []
    for name, path in entries:
        name, path = name.strip(), path.strip()
        model = load_model(path)
        row = {'modele': name, 'params_M': round(model.get_num_params() / 1e6, 1)}
        t = time.time()
        vl = val_loss(model)
        row.update(val_loss=round(vl, 4), perplexite=round(math.exp(vl), 2))
        print(f"[{name}] val loss {vl:.4f}  ppl {math.exp(vl):.2f}  ({time.time() - t:.0f}s)")

        if prompts and not path.startswith('hf:'):
            torch.manual_seed(seed)
            words_tot = words_ok = dial_tot = dial_ok = finished = 0
            lengths, rep4, all_bi, ppls = [], [], [], []
            t = time.time()
            for p in prompts:
                prompt_txt = enc.decode(p['prompt_ids'])
                ids, done = generate(model, p['prompt_ids'])
                story = enc.decode(ids)
                finished += done
                lengths.append(len(ids))
                ws = required_words(prompt_txt)
                words_tot += len(ws)
                words_ok += sum(word_present(w, story) for w in ws)
                if 'dialogue' in prompt_txt:
                    dial_tot += 1
                    dial_ok += ('"' in story)
                g4 = ngrams(ids, 4)
                rep4.append(1 - len(set(g4)) / len(g4) if g4 else 0.0)
                all_bi += ngrams(ids, 2)
                if jm is not None:
                    ppls.append(judge_ppl(jm, ids))
                stories_out.append({'modele': name, 'prompt': prompt_txt, 'story': story,
                                    'reference': p['reference']})
            row.update(
                respect_mots=round(100 * words_ok / max(words_tot, 1), 1),
                dialogue_ok=round(100 * dial_ok / max(dial_tot, 1), 1),
                fin_naturelle=round(100 * finished / len(prompts), 1),
                longueur=round(float(np.mean(lengths)), 1),
                distinct_2=round(len(set(all_bi)) / max(len(all_bi), 1), 3),
                repet_4=round(100 * float(np.mean(rep4)), 1),
                ppl_juge=round(float(np.nanmedian(ppls)), 2) if ppls else None,
                gen_s_par_histoire=round((time.time() - t) / len(prompts), 2))
            print(f"[{name}] " + ', '.join(f"{k}={v}" for k, v in row.items() if k not in ('modele',)))
        rows.append(row)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    # référence "humaine" : les vraies histoires du dataset passent par les mêmes métriques
    if prompts:
        words_tot = words_ok = 0
        rep4, all_bi, ppls = [], [], []
        for p in prompts:
            ids = enc.encode_ordinary(p['reference'])
            ws = required_words(enc.decode(p['prompt_ids']))
            words_tot += len(ws)
            words_ok += sum(word_present(w, p['reference']) for w in ws)
            g4 = ngrams(ids, 4)
            rep4.append(1 - len(set(g4)) / len(g4) if g4 else 0.0)
            all_bi += ngrams(ids, 2)
            if jm is not None:
                ppls.append(judge_ppl(jm, ids))
        rows.append({'modele': 'Dataset (référence)', 'respect_mots': round(100 * words_ok / max(words_tot, 1), 1),
                     'distinct_2': round(len(set(all_bi)) / len(all_bi), 3), 'repet_4': round(100 * float(np.mean(rep4)), 1),
                     'ppl_juge': round(float(np.nanmedian(ppls)), 2) if ppls else None})

    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f'results_{data}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(f'stories_{data}.jsonl', 'w') as f:
        for s in stories_out:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')
    print(f"\nÉcrit : results_{data}.csv, stories_{data}.jsonl")
    try:
        import pandas as pd
        print(pd.DataFrame(rows).to_string(index=False))
    except ImportError:
        pass


if __name__ == '__main__':
    main()
