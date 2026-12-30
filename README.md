# MACABEU: RL-Based Adaptive Defence Selector for BODEGA

> **Paper companion.** Code for *"Fight Fire with Fire: Adaptive Black-Box Defences for
> Misinformation Detection"* (M. Farré, P. Przybyła; under review). This branch (`acl2027`) contains the code
> and experiment scripts of the current version of the paper. Earlier branches correspond to a previous
> version whose evaluation protocol and offline policies are superseded (see *What changed* below).

MACABEU is a black-box meta-defender for text classifiers. For each input it picks one of eight
preprocessing or output-side defences from the [BODEGA](https://doi.org/10.1017/nlp.2024.54) defence library,
using a contextual bandit over ten surface features of the text. It can run **offline** (frozen policy trained
on simulated attacks) or **online** (the policy keeps updating during the attack, with gold or estimated labels).
It is the defence counterpart of the adaptive attacker [XARELLO](https://aclanthology.org/2024.wassa-1.11/).

## Main findings

On four BODEGA credibility tasks, three fine-tuned victims (BiLSTM, BERT, Gemma-2B) and a zero-shot 27B decision
model (pplx-decider-v1.1-27b), against eight attack settings (BERT-Attack, PWWS, DeepWordBug, Genetic, TextFooler,
PSO, a *Mixed* unknown attacker, and XARELLO), with three seeds:

- Randomised ensembles such as `spellcheck_mv@3` give the lowest attack scores (mean BODEGA 0.119 over the standard
  attackers), but cost about 8% of clean accuracy and answer the same input differently about 15% of the time.
- **MACABEU-off** keeps the clean accuracy of the undefended victim (0.780), answers consistently (0.997) and halves
  the attack score (0.310 → 0.144): it lies on the accuracy–robustness Pareto front.
- Learning online does not beat the offline policy against fixed attackers; exploration hurts there, but makes the
  online defender much harder to learn for the adaptive attacker XARELLO (0.379 with vs. 0.519 without exploration).
- Without exploration, estimating the reward label with `majority_vote@7` performs as well as using the gold label.

## Architecture

```
 input text ──> feature extractor (10 statistics) ──> policy network (MLP) ──> action ──> defence ──> victim ──> decision
```

- **State**: `text_length`, `word_count`, `avg_word_length`, `oov_ratio`, `non_ascii_ratio`, `uppercase_ratio`,
  `punctuation_ratio`, `digit_ratio`, `repeated_char_ratio`, `char_entropy`.
- **Actions** (8): `none`, `spellcheck`, `unicode`, `majority_vote@3`, `majority_vote@7`, `discretize`,
  `spellcheck_mv@3`, `char_noise@0.10`.
- **Policy network**: `Linear(10,64) → ReLU → Linear(64,32) → ReLU → Linear(32,8)` (~3k parameters), contextual bandit (γ = 0).
- **Reward**: +1 if the decision on the defended text matches the label, −1 otherwise, minus a cost
  (0.10 for `majority_vote@7`, 0.05 for `majority_vote@3` and `spellcheck_mv@3`, 0 otherwise).

## Variants

| Name in the paper | How to run |
|---|---|
| MACABEU-off | `runs/eval_defense_agent.py` with a policy from `models_train/` |
| MACABEU-oracle | `runs/eval_online.py --label_source oracle` (gold label, upper bound) |
| MACABEU-estimated | `runs/eval_online.py --label_source mv7 --reward_mode hard` (pseudo-label from `majority_vote@7`) |
| ... (no expl.) | add `--max_eps 0 --min_eps 0` (always the greedy action, still updated online) |

All evaluation scripts take `--protocol v2 --max_queries 500 --seed S`: every example of the attack split is
attacked, success is checked once as in BODEGA, at most 500 distinct victim queries per example, and per-example
scores (`perex_*.tsv`) are written next to each result file (used for paired bootstrap CIs).

## Setup

Clone the three repositories as siblings and check out `acl2027` in each:

```bash
git clone -b acl2027 https://github.com/marti-farre/BODEGA.git
git clone -b acl2027 https://github.com/marti-farre/macabeu.git
git clone -b acl2027 https://github.com/marti-farre/xarello.git
```

Install the BODEGA environment (Python 3.10, OpenAttack, BLEURT; see `../BODEGA/README.MD`), prepare the BODEGA
data and victim models, and run everything from `macabeu/` with `PYTHONPATH=../BODEGA:.`. TextFooler and PSO also
need TensorFlow-CPU and TensorFlow-Hub for the Universal Sentence Encoder. The decision-model victim runs in a
separate Python 3.12 environment (PyTorch 2.14, `transformers` 5.17) behind a local server
(`acl2027/decider/decider_server.py`).

## Offline policies

`models_train/<TASK>_<VICTIM>.pth`: one policy per task and victim, trained on a fixed random sample of 1,000
examples of the **training** split (clean text plus the successful adversarial texts of the four standard attackers,
500-query cap):

```bash
python runs/generate_defense_data.py PR2 BiLSTM ../BODEGA/data/PR2 ../BODEGA/data/PR2/BiLSTM-512.pth agent_data_train/ \
    --split train --n_sample 1000 --max_queries 500
python runs/train_defense_agent.py agent_data_train/PR2_BiLSTM.npz models_train/PR2_BiLSTM.pth
```

## Reproducing the paper

`acl2027/` holds the SLURM scripts and the analysis code behind every table and figure; `acl2027/README.md` maps
each script to its table. In short:

| | Script |
|---|---|
| Offline policies | `acl2027/policy_train.sh` |
| Table 1 (all attackers, BODEGA and ASR) | `acl2027/table1/{static,macabeu,xarello}.sh` |
| Table 2 (clean accuracy, consistency) | `acl2027/dev/clean_v2.sh` |
| Table 3 (decision model) | `acl2027/decider/` |
| Model selection on the dev split | `acl2027/dev/`, `acl2027/sweep/`, `acl2027/adapt/` |
| Tables, Pareto figure, CIs, appendix figures | `acl2027/analysis/` |

## What changed with respect to the previous version

- One evaluation protocol for all methods (previously the online variants excluded examples misclassified before
  the attack and re-checked successful attacks with a fresh random draw; the query cap was not applied everywhere).
- Offline policies trained on the training split (previously the policy data had been generated on the attack split).
- The online defender observes only its own decision on the final text (previously it received the gold label when
  an attack failed).
- Three seeds, per-example scores, paired bootstrap CIs; ASR reported next to BODEGA.
- New attackers (TextFooler, PSO, Mixed) and a zero-shot decision model as victim.

## Project structure

```
macabeu/
├── agent/        # features, policy network, replay buffer, offline and online selectors, checkpointing
├── runs/         # data generation, training, offline/online evaluation, clean accuracy, feature importance
├── scripts/      # SLURM scripts of earlier versions
├── models_train/ # offline policies used in the paper
└── acl2027/      # experiment and analysis scripts of the current version
```

## References

- BODEGA: [Verifying the Robustness of Automatic Credibility Assessment](https://doi.org/10.1017/nlp.2024.54) (NLP Journal). This work uses the [`marti-farre/BODEGA`](https://github.com/marti-farre/BODEGA) fork, which adds the defence library.
- XARELLO: [Know Thine Enemy: Adaptive Attacks on Misinformation Detection Using Reinforcement Learning](https://aclanthology.org/2024.wassa-1.11/) (WASSA @ ACL 2024).
- Developed within the [ERINIA](https://www.upf.edu/web/erinia) project at the [TALN lab](https://www.upf.edu/web/taln/), Universitat Pompeu Fabra.
