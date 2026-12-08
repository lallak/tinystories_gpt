"""
Chatbot conteur : discute avec le modèle fine-tuné sur TinyStoriesInstruct.
usage (depuis nanoGPT/) : python chat.py [--out_dir=out-tinystories-instruct] [--temperature=0.8]

Exemples de demandes (le modèle a été entraîné sur ce style) :
  Write a story with dialogue and a bad ending.
  Tell me a story. Use the words dog, ball and happy.
  Write a story with a moral lesson. Here is what happens: A cat learns to share her toys.
"""
import os
import torch
import tiktoken
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
out_dir = 'out-tinystories-instruct'
max_new_tokens = 400
temperature = 0.8
top_k = 200
seed = 1337
device = 'cpu'  # 'cuda' sur GPU
exec(open('configurator.py').read())  # surcharge en ligne de commande, ex. --temperature=0.5
# -----------------------------------------------------------------------------

# format du chat : doit rester identique à data/tinystories_instruct/prepare.py
USER_PREFIX = "User: "
ASSISTANT_PREFIX = "\nAssistant: "

torch.manual_seed(seed)
checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device)
model = GPT(GPTConfig(**checkpoint['model_args']))
state_dict = {k.removeprefix('_orig_mod.'): v for k, v in checkpoint['model'].items()}
model.load_state_dict(state_dict)
model.eval().to(device)
block_size = model.config.block_size

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token


@torch.no_grad()
def reply(message):
    """Génère la réponse token par token et s'arrête à <|endoftext|>."""
    prompt_ids = enc.encode_ordinary(USER_PREFIX + message.strip() + ASSISTANT_PREFIX)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block_size:])  # fenêtre glissante si on dépasse le contexte
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        if next_id.item() == EOT:
            break
        out.append(next_id.item())
        idx = torch.cat((idx, next_id), dim=1)
    return enc.decode(out).strip()


print(f"Modèle chargé depuis {out_dir} (contexte {block_size} tokens). Tape 'quit' pour sortir.\n")
while True:
    try:
        message = input("Toi > ")
    except (EOFError, KeyboardInterrupt):
        break
    if message.strip().lower() in ("quit", "exit", "q"):
        break
    if message.strip():
        print("\nBot >", reply(message), "\n")
