"""
Chatbot conteur : discute avec un modèle fine-tuné sur TinyStoriesInstruct.
Fonctionne avec le GPT (nanoGPT) ET avec les baselines CNN / LSTM (baselines.py).

usage (depuis nanoGPT/) : python chat.py --out_dir=out-tinystories-instruct [--temperature=0.6] [--device=cuda]
usage dans un notebook  : import chat ; m = chat.load_model(out_dir, 'cuda') ; print(chat.reply(m, "..."))

Exemples de demandes (le modèle a été entraîné sur ce style) :
  Write a story with dialogue and a bad ending.
  Tell me a story. Use the words dog, ball and happy.
  Write a story with a moral lesson. Here is what happens: A cat learns to share her toys.
Les demandes libres du type « a story about X » sont reformulées automatiquement en
« Write a story. Here is what happens: X. » (format vu à l'entraînement).
"""
import os
import re
import torch
import tiktoken
from model import GPTConfig, GPT

# format du chat : doit rester identique à data/tinystories_instruct/prepare.py
USER_PREFIX = "User: "
ASSISTANT_PREFIX = "\nAssistant: "

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token


def load_model(out_dir, device='cpu'):
    """Charge ckpt.pt : GPT (nanoGPT) ou baseline (CNN/LSTM, champ 'kind' == 'baseline')."""
    ckpt = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device)
    if ckpt.get('kind') == 'baseline':
        from baselines import BaselineConfig, build_baseline
        model = build_baseline(BaselineConfig(**ckpt['model_args']))
    else:
        model = GPT(GPTConfig(**ckpt['model_args']))
    model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()})
    return model.eval().to(device)


def normalize(message):
    """Reformule une demande libre vers le format d'entraînement."""
    message = message.strip()
    m = re.match(r'(?i)^(?:please )?(?:write me |write |tell me |give me )?(?:an?|one) (?:short )?story about (.+)$', message)
    if m:
        what = m.group(1).rstrip('.!? ')
        return f"Write a story. Here is what happens: {what[0].upper() + what[1:]}."
    return message


@torch.no_grad()
def reply(model, message, device='cpu', max_new_tokens=400, temperature=0.6, top_k=40, rewrite=True):
    """Génère la réponse token par token et s'arrête à <|endoftext|>."""
    if rewrite:
        message = normalize(message)
    block_size = model.config.block_size
    prompt_ids = enc.encode_ordinary(USER_PREFIX + message + ASSISTANT_PREFIX)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block_size:])  # fenêtre glissante si on dépasse le contexte
        logits = logits[:, -1, :].float() / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        if next_id.item() == EOT:
            break
        out.append(next_id.item())
        idx = torch.cat((idx, next_id), dim=1)
    return enc.decode(out).strip()


if __name__ == '__main__':
    # -------------------------------------------------------------------------
    out_dir = 'out-tinystories-instruct'
    max_new_tokens = 400
    temperature = 0.6
    top_k = 40
    seed = 1337
    device = 'cpu'  # 'cuda' sur GPU
    rewrite = True
    exec(open('configurator.py').read())  # surcharge en ligne de commande, ex. --temperature=0.5
    # -------------------------------------------------------------------------
    torch.manual_seed(seed)
    model = load_model(out_dir, device)
    print(f"Modèle chargé depuis {out_dir} (contexte {model.config.block_size} tokens). Tape 'quit' pour sortir.\n")
    while True:
        try:
            message = input("Toi > ")
        except (EOFError, KeyboardInterrupt):
            break
        if message.strip().lower() in ("quit", "exit", "q"):
            break
        if message.strip():
            if rewrite and normalize(message) != message.strip():
                print(f"(demande reformulée : {normalize(message)})")
            print("\nBot >", reply(model, message, device, max_new_tokens, temperature, top_k, rewrite), "\n")
