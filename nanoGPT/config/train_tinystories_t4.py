# Pré-entraînement GPT sur GPU T4 (~30M paramètres). Usage :
#   python train.py config/train_tinystories_t4.py --out_dir=... --max_iters=10000 --lr_decay_iters=10000
out_dir = 'out-tinystories'
dataset = 'tinystories'
eval_interval = 250
eval_iters = 50
log_interval = 10
always_save_checkpoint = False
wandb_log = False

device = 'cuda'
dtype = 'float16'
compile = True

n_layer = 6
n_head = 6
n_embd = 384
block_size = 256
batch_size = 64
gradient_accumulation_steps = 1
dropout = 0.1

learning_rate = 1e-3
max_iters = 10000
lr_decay_iters = 10000
min_lr = 1e-4
warmup_iters = 100
beta2 = 0.99
