# train a small GPT on TinyStories
# usage (depuis le dossier nanoGPT/) : python train.py config/train_tinystories.py

out_dir = 'out-tinystories'
dataset = 'tinystories'  # lit data/tinystories/train.bin et val.bin

eval_interval = 250
eval_iters = 50
log_interval = 10
always_save_checkpoint = False  # ne sauvegarde que si la val loss s'améliore (économise le disque)

wandb_log = False

# ---- CPU (pas de GPU NVIDIA sur cette machine) : petit modèle pour tester ----
device = 'cpu'
dtype = 'float32'
compile = False  # torch.compile marche mal sous Windows

n_layer = 4
n_head = 4
n_embd = 128
block_size = 128
batch_size = 32
gradient_accumulation_steps = 1
dropout = 0.0

learning_rate = 1e-3
max_iters = 2000
lr_decay_iters = 2000
min_lr = 1e-4
warmup_iters = 100
beta2 = 0.99

# ---- GPU (ex. JupyterHub) : décommenter pour un modèle ~30M paramètres ----
# device = 'cuda'
# dtype = 'bfloat16'
# compile = True          # OK sous Linux
# n_layer = 6
# n_head = 6
# n_embd = 384
# block_size = 256
# batch_size = 64
# dropout = 0.1
# max_iters = 10000
# lr_decay_iters = 10000
