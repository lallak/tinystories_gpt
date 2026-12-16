# TinyStories GPT : un chatbot conteur d'histoires pour enfants

Projet « Transformers en LLM », ENSTA, par **Lalla-Khadouj GAYE** et **Beya KOTRANE**.

Nous avons entraîné de zéro un petit modèle de langue de type GPT (29,9 M de paramètres) sur des histoires pour enfants, puis nous l'avons transformé en chatbot qui écrit une histoire à la demande (« Write a story with dialogue. Use the words dog, ball and happy. »). Nous l'avons comparé à deux méthodes de référence de même taille, un CNN causal et un LSTM, entraînées avec exactement le même protocole.

## Résultats principaux

Perplexité sur les mêmes 400 fenêtres de validation de TinyStories, à 10 000 itérations pour tous les modèles :

| Modèle | Paramètres | Val loss | Perplexité |
|---|---|---|---|
| **GPT (Transformer)** | 29,9 M | **1,645** | **5,18** |
| LSTM | 27,9 M | 1,857 | 6,40 |
| CNN causal | 28,8 M | 1,938 | 6,94 |
| GPT, 20 000 itérations | 29,9 M | 1,566 | 4,79 |
| TinyStories-33M (référence publique) | 68,5 M | 1,530 | 4,62 |

Comme chatbots, sur 100 demandes du jeu de validation (température 0,6, top-k 40) :

| Chatbot | Mots imposés placés | Dialogue demandé respecté | Fluidité (perplexité selon TinyStories-33M, plus bas = mieux) |
|---|---|---|---|
| **GPT 20k** | **65,3 %** | **95,2 %** | **3,12** |
| LSTM | 20,7 % | 73,8 % | 3,97 |
| CNN causal | 15,3 % | 83,3 % | 4,36 |
| Histoires du dataset | 99,5 % | — | 3,03 |

## Données

Les données ne sont pas dans ce dépôt (plus de 1 Go une fois tokenisées). Elles sont publiques sur Hugging Face et les scripts `prepare.py` les téléchargent et les reconstruisent à l'identique :

- Pré-entraînement : [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — environ 2,1 M d'histoires, 474 M de tokens d'entraînement, 4,8 M de validation.
- Fine-tuning chat : [roneneldan/TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) — histoires accompagnées de contraintes, converties en échanges `User: … / Assistant: …` (611 M de tokens d'entraînement, 25 026 exemples de validation).

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `tinystories_GPT.ipynb` | Notebook Colab complet, avec ses sorties : préparation, entraînements, évaluation, courbes, démo et mini-site Gradio |
| `nanoGPT/model.py`, `nanoGPT/train.py` | Architecture GPT et boucle d'entraînement (nanoGPT) |
| `nanoGPT/data/tinystories/prepare.py` | Télécharge et tokenise TinyStories (BPE de GPT-2) → `train.bin`, `val.bin` |
| `nanoGPT/data/tinystories_instruct/prepare.py` | Convertit TinyStoriesInstruct au format chat et écrit le masque de loss (`*_mask.bin`) |
| `nanoGPT/config/train_tinystories_t4.py` | Pré-entraînement sur GPU T4 (6 couches, 6 têtes, dimension 384, contexte 256) |
| `nanoGPT/config/finetune_tinystories_instruct_t4.py` | Fine-tuning chat (3 000 itérations, lr 3e-4) |
| `nanoGPT/chat.py` | Chatbot en ligne de commande, pour le GPT, le CNN ou le LSTM |
| `nanoGPT/baselines.py` | Les deux méthodes de référence : CNN causal à convolutions dilatées et LSTM |
| `nanoGPT/train_baseline.py` | Entraînement des baselines avec le même protocole que `train.py` |
| `nanoGPT/evaluate.py` | Perplexité et métriques des chatbots, identiques pour tous les modèles |

## Lancer le projet

Le plus simple est d'ouvrir `tinystories_GPT.ipynb` dans Google Colab avec un GPU T4 et d'exécuter les sections dans l'ordre. En ligne de commande, depuis `nanoGPT/` :

```bash
pip install torch numpy tiktoken datasets transformers

# 1. Données
python data/tinystories/prepare.py
python data/tinystories_instruct/prepare.py

# 2. Pré-entraînement puis fine-tuning chat du GPT
python train.py config/train_tinystories_t4.py --out_dir=out-tinystories --max_iters=10000 --lr_decay_iters=10000
python train.py config/finetune_tinystories_instruct_t4.py --finetune_from=out-tinystories --out_dir=out-tinystories-instruct

# 3. Discuter avec le chatbot
python chat.py --device=cuda --out_dir=out-tinystories-instruct

# 4. Baselines et évaluation
python train_baseline.py --model_type=cnn --out_dir=out-cnn
python train_baseline.py --model_type=lstm --out_dir=out-lstm
python evaluate.py --data=tinystories --n_prompts=0 --models="GPT=out-tinystories,CNN=out-cnn,LSTM=out-lstm"
```

Durées mesurées sur T4 : environ 45 min pour 10 000 itérations de GPT, 55 min pour le CNN ou le LSTM, 15 à 20 min par fine-tuning.

## Code repris et modifications

Ce projet part de [nanoGPT](https://github.com/karpathy/nanoGPT) d'Andrej Karpathy (licence MIT, voir `nanoGPT/LICENSE`). `model.py` est repris sans modification. Nous avons ajouté ou modifié :

- `train.py` : lecture du masque de loss (les tokens de la demande reçoivent la cible −1 et sont ignorés) et mode `init_from='finetune'` (reprise des poids, nouvel optimiseur) ;
- les deux scripts `prepare.py`, les configurations T4, `chat.py`, `baselines.py`, `train_baseline.py` et `evaluate.py`.

Données : Eldan & Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*, 2023 (licence CDLA-Sharing-1.0).

## Utilisation d'IA générative

Un assistant d'IA générative (Claude, Anthropic) a été utilisé pour une partie du code (baselines, évaluation, chat, mini-site) et pour la mise en forme de la présentation. Tout le code a été relu, exécuté et compris par les deux membres du groupe.
