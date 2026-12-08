from datasets import load_dataset


def load_tinystories():
    """Charge TinyStories depuis le Hub Hugging Face (mis en cache après le 1er appel)."""
    return load_dataset("roneneldan/TinyStories")


if __name__ == "__main__":
    ds = load_tinystories()
    print(ds)
    print("\nExemple :\n", ds["train"][0]["text"])
