# Étape 2 : fine-tuning "chat" du modèle pré-entraîné sur TinyStoriesInstruct
# prérequis : out-tinystories/ckpt.pt (étape 1) et data/tinystories_instruct/*.bin (prepare.py)
# usage (depuis nanoGPT/) : python train.py config/finetune_tinystories_instruct.py

init_from = 'finetune'               # charge seulement les poids (nouvel optimiseur, iter 0)
finetune_from = 'out-tinystories'    # checkpoint du pré-entraînement (n'est pas modifié)
out_dir = 'out-tinystories-instruct'
dataset = 'tinystories_instruct'     # + train_mask.bin / val_mask.bin : loss seulement sur les réponses

eval_interval = 100
eval_iters = 50
log_interval = 10
always_save_checkpoint = False
wandb_log = False

# l'architecture (n_layer, n_embd, block_size max...) est reprise du checkpoint
batch_size = 32
block_size = 128          # <= block_size du pré-entraînement (128 en CPU, 256 en GPU)
gradient_accumulation_steps = 1
dropout = 0.0

# learning rate plus faible qu'au pré-entraînement : on ajuste, on ne réapprend pas tout
learning_rate = 3e-4
min_lr = 3e-5
max_iters = 1000
lr_decay_iters = 1000
warmup_iters = 50
beta2 = 0.99

# ---- CPU ----
device = 'cpu'
dtype = 'float32'
compile = False

# ---- GPU (ex. JupyterHub) : décommenter ----
# device = 'cuda'
# dtype = 'bfloat16'
# compile = True
# block_size = 256
# batch_size = 64
# dropout = 0.1
# max_iters = 3000
# lr_decay_iters = 3000
