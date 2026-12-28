# Experiments of this version of the paper

All runs use one protocol (`--protocol v2`): every example of the attack split is attacked, success is checked once
(as in BODEGA), at most 500 distinct victim queries per example, three seeds (`--seed 0 1 2`), and per-example scores
(`perex_*.tsv`) are written next to every result file. Results go under `$HOME/projects/acl2027/`.

| Step | Script | Produces |
|---|---|---|
| Offline policy (train split, 1,000 examples) | `policy_train.sh TASK VICTIM` | `macabeu/models_train/` |
| Table 1, static rows | `table1/static.sh TASK VICTIM ATTACK SEED` | `table1/s*/static/` |
| Table 1, MACABEU rows | `table1/macabeu.sh TASK VICTIM ATTACK SEED` | `table1/s*/macabeu/` |
| Table 1, XARELLO column | `table1/xarello.sh TASK VICTIM SEED` | `table1/s*/xarello/` |
| Table 2 (clean accuracy, consistency) | `dev/clean_v2.sh TASK VICTIM SEED` | `clean_v2/` |
| Table 3 (decision model) | `decider/with_server.sh <commands>`; server `decider/decider_server.py` | `table1/s*/decider/`, `clean_v2_decider/` |
| Variant selection on the dev split | `dev/dev_cell.sh`, `dev/static8.sh`, `dev/dev_summary.py`, `dev/complementarity.py` | App. F |
| Trade-off sweep / adaptive training data | `sweep/*`, `adapt/*` | App. F |
| Tables, Pareto figure | `analysis/make_tables_v2.py` | Tables 1, 2, 3, 6; Fig. 1 |
| Paired bootstrap CIs | `analysis/ci.py [ATTACKS]` | Table 13 |
| Action frequencies | `analysis/make_action_heatmap.py` | App. H |
| Qualitative examples | `analysis/extract_qualitative_examples.py` | App. I |
| Feature importance | `analysis/feature_importance_v2.py` | App. J |

Attackers: `DeepWordBug`, `BERTattack`, `PWWS`, `Genetic`, `TextFooler`, `PSO`, `Mixed`.
Victims: `BiLSTM`, `BERT`, `GEMMA`, and `DECIDER` (needs the server; Python 3.12 environment for the decision model).
