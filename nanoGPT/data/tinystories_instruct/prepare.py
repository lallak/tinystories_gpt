# Prépare TinyStoriesInstruct au format chat pour le fine-tuning (étape 2).
#
# Chaque entrée du dataset contient des champs dans un ordre aléatoire :
#   Features / Words / Summary / Random sentence / Story
# On la convertit en un échange :
#   User: Write a story with dialogue. Use the words dog, ball and red.
#   Assistant: Once upon a time ...<|endoftext|>
#
# Sorties :
#   train.bin / val.bin           tokens GPT-2 (uint16), comme pour TinyStories
#   train_mask.bin / val_mask.bin 1 octet par token : 1 = token de la réponse (appris),
#                                 0 = token de la demande (ignoré dans la loss)
#
# Usage (depuis nanoGPT/) : python data/tinystories_instruct/prepare.py [--val-only]
import os
import sys
import random
import numpy as np
import tiktoken
from huggingface_hub import hf_hub_download
from tqdm import tqdm

# ---- format du chat : doit rester identique dans chat.py ----
USER_PREFIX = "User: "
ASSISTANT_PREFIX = "\nAssistant: "

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token
out_dir = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(1337)

FIELDS = ("Features", "Words", "Summary", "Random sentence", "Story")
FEATURE_TEXT = {
    "Dialogue": "dialogue",
    "Twist": "a plot twist",
    "MoralValue": "a moral lesson",
    "BadEnding": "a bad ending",
    "Foreshadowing": "foreshadowing",
    "Conflict": "a conflict",
}
OPENINGS = ["Write a story", "Tell me a story", "Can you write a story", "Please write a story", "I want a story"]


def join_list(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def parse_entry(text):
    """Découpe une entrée en {champ: valeur}. Les lignes sans préfixe prolongent le champ courant."""
    fields, current = {}, None
    for line in text.strip().split("\n"):
        for f in FIELDS:
            if line.startswith(f + ":"):
                current = f
                fields[f] = line[len(f) + 1:].strip()
                break
        else:
            if current is not None:
                fields[current] += "\n" + line
    return {k: v.strip() for k, v in fields.items()}


def build_prompt(fields):
    """Transforme les contraintes en une demande en langage naturel (certaines sont omises au hasard
    pour que le modèle sache aussi répondre à des demandes courtes)."""
    prompt = rng.choice(OPENINGS)
    feats = [FEATURE_TEXT.get(f.strip(), f.strip().lower()) for f in fields.get("Features", "").split(",") if f.strip()]
    if feats:
        prompt += " with " + join_list(feats)
    prompt += "."
    words = [w.strip() for w in fields.get("Words", "").split(",") if w.strip()]
    if words:
        prompt += " Use the words " + join_list(words) + "."
    if "Random sentence" in fields and rng.random() < 0.5:
        prompt += f' Include the sentence: "{fields["Random sentence"]}"'
    if "Summary" in fields and rng.random() < 0.5:
        prompt += " Here is what happens: " + fields["Summary"]
    return prompt


def iter_entries(path):
    """Lit le fichier ligne à ligne (2,6 Go pour train) et renvoie le texte de chaque entrée."""
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "<|endoftext|>":
                if buf:
                    yield "".join(buf)
                buf = []
            else:
                buf.append(line)
    if buf:
        yield "".join(buf)


def write_split(src_file, name, batch_size=10_000):
    path = hf_hub_download("roneneldan/TinyStoriesInstruct", src_file, repo_type="dataset")
    n_tokens = n_examples = n_skipped = 0
    with open(os.path.join(out_dir, f"{name}.bin"), "wb") as f_tok, \
         open(os.path.join(out_dir, f"{name}_mask.bin"), "wb") as f_mask:

        def flush(prompts, stories):
            nonlocal n_tokens
            p_ids = enc.encode_ordinary_batch(prompts, num_threads=8)
            s_ids = enc.encode_ordinary_batch(stories, num_threads=8)
            toks, masks = [], []
            for p, s in zip(p_ids, s_ids):
                s = s + [EOT]  # le modèle apprend à s'arrêter à la fin de l'histoire
                toks.append(np.array(p + s, dtype=np.uint16))
                masks.append(np.concatenate([np.zeros(len(p), np.uint8), np.ones(len(s), np.uint8)]))
            t = np.concatenate(toks)
            t.tofile(f_tok)
            np.concatenate(masks).tofile(f_mask)
            n_tokens += t.size

        prompts, stories = [], []
        for text in tqdm(iter_entries(path), desc=name, unit=" ex"):
            fields = parse_entry(text)
            if not fields.get("Story"):
                n_skipped += 1
                continue
            prompts.append(USER_PREFIX + build_prompt(fields) + ASSISTANT_PREFIX)
            stories.append(fields["Story"])
            n_examples += 1
            if len(prompts) == batch_size:
                flush(prompts, stories)
                prompts, stories = [], []
        if prompts:
            flush(prompts, stories)
    print(f"{name}: {n_examples:,} exemples, {n_tokens:,} tokens ({n_skipped} entrées sans histoire ignorées)")


if __name__ == "__main__":
    write_split("TinyStories-Instruct-valid.txt", "val")
    if "--val-only" not in sys.argv:
        write_split("TinyStories-Instruct-train.txt", "train")
