# Fine-tuning "chat" sur GPU T4 : reprend les poids du pré-entraînement (finetune_from).
init_from = 'finetune'
finetune_from = 'out-tinystories'
out_dir = 'out-tinystories-instruct'
dataset = 'tinystories_instruct'

eval_interval = 100
eval_iters = 50
log_interval = 10
always_save_checkpoint = False
wandb_log = False

device = 'cuda'
dtype = 'float16'
compile = True

batch_size = 64
block_size = 256
gradient_accumulation_steps = 1
dropout = 0.1

learning_rate = 3e-4
min_lr = 3e-5
max_iters = 3000
lr_decay_iters = 3000
warmup_iters = 50
beta2 = 0.99
