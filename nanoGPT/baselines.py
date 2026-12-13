"""
Modèles de référence (baselines) pour comparer au Transformer (nanoGPT).

Les deux modèles ont la même interface que model.GPT :
    logits, loss = model(idx, targets)      # targets == -1 -> ignoré (masque du fine-tuning)
    model.generate(idx, max_new_tokens, temperature, top_k)
et la même taille d'embedding (384) + poids partagés entrée/sortie, pour un budget de
paramètres proche (~28-30 M, dont ~19 M dans l'embedding du vocabulaire GPT-2).

- CausalCNN : CNN 1D causal à convolutions dilatées et portes GLU
  (inspiré de Dauphin et al. 2017 "Language Modeling with Gated Convolutional Networks"
   et de WaveNet). C'est la version "texte" du CNN vu en TP : une convolution ne regarde
  que les tokens passés grâce à un padding à gauche.
- LSTMLM : réseau récurrent LSTM à 2 couches (modèle de langue classique d'avant les Transformers).
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BaselineConfig:
    model_type: str = 'cnn'      # 'cnn' ou 'lstm'
    vocab_size: int = 50304
    block_size: int = 256
    n_embd: int = 384
    dropout: float = 0.1
    # CNN
    n_layer: int = 8
    kernel_size: int = 4
    # LSTM
    lstm_hidden: int = 768
    lstm_layers: int = 2


class _Base(nn.Module):
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _loss(self, logits, targets):
        if targets is None:
            return None
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eot=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat((idx, nxt), dim=1)
            if eot is not None and nxt.item() == eot:
                break
        return idx


class GatedConvBlock(nn.Module):
    """LayerNorm -> conv causale dilatée (2*C canaux) -> GLU -> dropout, avec connexion résiduelle."""

    def __init__(self, C, k, dilation, dropout):
        super().__init__()
        self.ln = nn.LayerNorm(C)
        self.pad = (k - 1) * dilation            # padding uniquement à gauche => causal
        self.conv = nn.Conv1d(C, 2 * C, k, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                          # x : (B, T, C)
        h = self.ln(x).transpose(1, 2)             # (B, C, T)
        h = F.pad(h, (self.pad, 0))
        h = F.glu(self.conv(h), dim=1)             # (B, C, T)
        return x + self.drop(h.transpose(1, 2))


class CausalCNN(_Base):
    def __init__(self, config: BaselineConfig):
        super().__init__()
        self.config = config
        C = config.n_embd
        self.wte = nn.Embedding(config.vocab_size, C)
        self.drop = nn.Dropout(config.dropout)
        # dilatations 1,2,4,...,2^(n-1) puis on recommence : champ réceptif = 1 + (k-1)*somme(dilatations)
        dil = [2 ** (i % 6) for i in range(config.n_layer)]
        self.receptive_field = 1 + (config.kernel_size - 1) * sum(dil)
        self.blocks = nn.ModuleList(GatedConvBlock(C, config.kernel_size, d, config.dropout) for d in dil)
        self.ln_f = nn.LayerNorm(C)
        self.lm_head = nn.Linear(C, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight      # poids partagés, comme dans GPT
        nn.init.normal_(self.wte.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.drop(self.wte(idx))
        for b in self.blocks:
            x = b(x)
        logits = self.lm_head(self.ln_f(x))
        return logits, self._loss(logits, targets)


class LSTMLM(_Base):
    def __init__(self, config: BaselineConfig):
        super().__init__()
        self.config = config
        C, H = config.n_embd, config.lstm_hidden
        self.wte = nn.Embedding(config.vocab_size, C)
        self.drop = nn.Dropout(config.dropout)
        self.lstm = nn.LSTM(C, H, num_layers=config.lstm_layers, batch_first=True,
                            dropout=config.dropout if config.lstm_layers > 1 else 0.0)
        self.proj = nn.Linear(H, C)
        self.ln_f = nn.LayerNorm(C)
        self.lm_head = nn.Linear(C, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        nn.init.normal_(self.wte.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.drop(self.wte(idx))
        h, _ = self.lstm(x)
        logits = self.lm_head(self.ln_f(self.proj(self.drop(h))))
        return logits, self._loss(logits, targets)


def build_baseline(config: BaselineConfig):
    return {'cnn': CausalCNN, 'lstm': LSTMLM}[config.model_type](config)


def config_to_dict(config):
    return asdict(config)
