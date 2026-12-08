import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

enc = tiktoken.get_encoding("gpt2")

def process(example):
    ids = enc.encode_ordinary(example["text"])
    ids.append(enc.eot_token)  # séparateur <|endoftext|> entre les histoires
    return {"ids": ids, "len": len(ids)}

if __name__ == "__main__":  # obligatoire sous Windows avec num_proc
    ds = load_dataset("roneneldan/TinyStories")
    tokenized = ds.map(process, remove_columns=["text"], num_proc=4, desc="tokenizing")

    out_dir = os.path.dirname(__file__)
    for split, dset in tokenized.items():
        name = "val" if split == "validation" else "train"
        total = np.sum(dset["len"], dtype=np.uint64)
        arr = np.memmap(os.path.join(out_dir, f"{name}.bin"), dtype=np.uint16, mode="w+", shape=(total,))
        idx = 0
        for batch in tqdm(dset.iter(batch_size=10_000), desc=f"writing {name}.bin"):
            chunk = np.concatenate(batch["ids"]).astype(np.uint16)
            arr[idx : idx + len(chunk)] = chunk
            idx += len(chunk)
        arr.flush()
        print(f"{name}: {total:,} tokens")