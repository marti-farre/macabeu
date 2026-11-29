"""Evaluate the trained RL defense selector against static defenses.

Runs the full OpenAttack attack pipeline using the RL selector as the
defense wrapper, then compares BODEGA scores against fixed defenses.

Requires BODEGA in PYTHONPATH.

Usage:
    PYTHONPATH=../BODEGA:. python runs/eval_defense_agent.py \
        PR2 BiLSTM ../BODEGA/data/PR2 ../BODEGA/data/PR2/BiLSTM-512.pth \
        models/PR2_BiLSTM.pth results/
"""

import argparse
import gc
import os
import pathlib
import sys
import time
import random

import numpy as np
import torch
from datasets import Dataset

random.seed(10)
torch.manual_seed(10)
np.random.seed(0)

# BODEGA imports
import OpenAttack
from metrics.BODEGAScore import BODEGAScore
from utils.data_mappings import dataset_mapping, dataset_mapping_pairs, SEPARATOR_CHAR
from utils.no_ssl_verify import no_ssl_verify
from victims.transformer import VictimTransformer, readfromfile_generator, PRETRAINED_BERT, PRETRAINED_GEMMA_2B
from victims.bilstm import VictimBiLSTM
from victims.unk_fix_wrapper import UNK_TEXT

# Macabeu imports
from agent.defense_selector import RLDefenseSelector
from agent import checkpoint as ckpt
from utils.limited_attacker import LimitedAttacker
from utils.per_example import subset_indices
from utils.per_example import set_global_seeds, per_example_path, write_per_example


def run_chunked_eval(attack_eval, attacker, victim, scorer, dataset,
                     ckpt_path, ckpt_meta, chunk_size, stop_after=None):
    """Resumable equivalent of ``attack_eval.eval(dataset, visualize=True)``.

    Runs the dataset in consecutive chunks through the same AttackEval (so the
    per-instance processing, including the extra victim calls made by
    ``visualize=True``, is identical), and checkpoints after each chunk.
    Returns (avg_victim_queries, attack_time) aggregated over the whole run;
    OpenAttack's average is sum/count over instances, so the chunked average
    is the instance-weighted mean of chunk averages.
    """
    start, q_sum, n_inst, elapsed_before = 0, 0.0, 0, 0.0
    rng_roots = {'victim': victim, 'attacker': attacker}

    if ckpt_path.exists():
        st = ckpt.load(ckpt_path)
        ckpt.check_meta(st['meta'], ckpt_meta, ckpt_path)
        start, q_sum, n_inst, elapsed_before = st['next'], st['q_sum'], st['n_inst'], st['elapsed']
        ckpt.restore_scorer(scorer, st['pairs'])
        victim.action_counts[:] = st['action_counts']
        n_rng = ckpt.restore_object_rng_states(rng_roots, st['rng_objects'])
        ckpt.set_global_rng_state(st['rng_global'])
        print(f"  RESUMED from {ckpt_path}: {start}/{len(dataset)} examples done, "
              f"{elapsed_before:.0f}s of attack time so far, {n_rng} private RNGs restored",
              flush=True)

    t0 = time.time()
    for a in range(start, len(dataset), chunk_size):
        b = min(a + chunk_size, len(dataset))
        with no_ssl_verify():
            s = attack_eval.eval(dataset.select(range(a, b)), visualize=True, progress_bar=False)
        n_c = s['Total Attacked Instances']
        q_sum += s['Avg. Victim Model Queries'] * n_c
        n_inst += n_c
        ckpt.save(ckpt_path, {
            'meta': ckpt_meta, 'next': b, 'q_sum': q_sum, 'n_inst': n_inst,
            'elapsed': elapsed_before + time.time() - t0,
            'pairs': ckpt.scorer_pairs(scorer),
            'action_counts': victim.action_counts.copy(),
            'rng_objects': ckpt.object_rng_states(rng_roots),
            'rng_global': ckpt.global_rng_state(),
        })
        print(f"  [checkpoint] {b}/{len(dataset)} examples", flush=True)
        if stop_after is not None and b >= stop_after and b < len(dataset):
            print(f"  [test] --stop_after {stop_after}: exiting after checkpoint at {b}", flush=True)
            os._exit(3)

    return q_sum / max(n_inst, 1), elapsed_before + time.time() - t0


ATTACKERS = ['DeepWordBug', 'BERTattack', 'PWWS', 'Genetic']


def create_attacker(attack_name, device):
    """Create an OpenAttack attacker by name."""
    filter_words = OpenAttack.attack_assist.filter_words.get_default_filter_words('english') + [SEPARATOR_CHAR]
    with no_ssl_verify():
        if attack_name == 'DeepWordBug':
            return OpenAttack.attackers.DeepWordBugAttacker(token_unk=UNK_TEXT)
        elif attack_name == 'BERTattack':
            return OpenAttack.attackers.BERTAttacker(filter_words=filter_words, use_bpe=False, device=device)
        elif attack_name == 'PWWS':
            return OpenAttack.attackers.PWWSAttacker(token_unk=UNK_TEXT, lang='english', filter_words=filter_words)
        elif attack_name == 'Genetic':
            return OpenAttack.attackers.GeneticAttacker(lang='english', filter_words=filter_words)
        # ACL-2027 additions (also used by DecisionRobust), same settings as BODEGA runs/attack.py.
        # TextFooler needs the bodega_atk env (TensorFlow-CPU for the Universal Sentence Encoder).
        elif attack_name == 'TextFooler':
            return OpenAttack.attackers.TextFoolerAttacker(token_unk=UNK_TEXT, lang='english',
                                                           filter_words=filter_words)
        elif attack_name == 'PSO':
            return OpenAttack.attackers.PSOAttacker(lang='english', filter_words=filter_words)
        elif attack_name == 'Mixed':   # unknown attacker: one of 6 per example, by text hash
            from utils.mixed_attacker import MixedAttacker
            return MixedAttacker(device)
        else:
            raise ValueError(f"Unknown attacker: {attack_name}")


def load_victim(victim_model, model_path, task, device):
    """Load a BODEGA victim model."""
    if victim_model == 'BiLSTM':
        return VictimBiLSTM(model_path, task, device), PRETRAINED_BERT
    elif victim_model == 'BERT':
        return VictimTransformer(model_path, task, PRETRAINED_BERT, False, device), PRETRAINED_BERT
    elif victim_model == 'GEMMA':
        return VictimTransformer(model_path, task, PRETRAINED_GEMMA_2B, True, device), PRETRAINED_GEMMA_2B
    elif victim_model == 'DECIDER':   # served by acl2027/decider/decider_server.py
        from victims.decider_client import VictimDecider
        return VictimDecider(task), PRETRAINED_BERT
    else:
        raise ValueError(f"Unknown victim: {victim_model}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate RL defense selector')
    parser.add_argument('task', type=str)
    parser.add_argument('victim_model', type=str)
    parser.add_argument('data_path', type=str)
    parser.add_argument('model_path', type=str, help='Path to victim model')
    parser.add_argument('policy_path', type=str, help='Path to trained RL policy')
    parser.add_argument('output_dir', type=str)
    parser.add_argument('--attackers', nargs='+', default=ATTACKERS)
    parser.add_argument('--semantic_scorer', type=str, default='BERTscore',
                        choices=['BERTscore', 'BLEURT'])
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Run in resumable chunks, saving state here.')
    parser.add_argument('--chunk_size', type=int, default=5,
                        help='Examples per checkpoint when --checkpoint_dir is set.')
    # Testing only: simulate a kill after N examples.
    parser.add_argument('--stop_after', type=int, default=None, help=argparse.SUPPRESS)
    # v2 protocol (ACL 2027): this script already follows BODEGA's evaluation
    # (OpenAttack AttackEval); v2 adds the query cap, a run seed and per-example output.
    parser.add_argument('--protocol', type=str, default='legacy', choices=['legacy', 'v2'])
    parser.add_argument('--split', type=str, default='attack', choices=['attack', 'dev'])
    parser.add_argument('--limit', type=int, default=None,
                        help='Use a subset (dev: fixed random subset, same as eval_online).')
    parser.add_argument('--max_queries', type=int, default=0,
                        help='Cap victim queries per example (LimitedAttacker); 0 = no cap.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Run seed: global RNGs and selector/defence seeds. None = legacy fixed seeds.')
    args = parser.parse_args()
    if args.seed is not None:
        set_global_seeds(args.seed)

    task = args.task
    data_path = pathlib.Path(args.data_path)
    model_path = pathlib.Path(args.model_path)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with_pairs = (task in ['FC', 'C19'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load victim
    print(f"Loading {args.victim_model} victim for {task}...")
    base_victim, pretrained_model = load_victim(args.victim_model, model_path, task, device)

    # Wrap with RL defense selector
    print(f"Loading RL defense policy from {args.policy_path}...")
    victim = RLDefenseSelector(
        base_victim,
        policy_path=args.policy_path,
        seed=42 if args.seed is None else 42 + args.seed,
        verbose=False
    )

    # Load attack dataset
    print("Loading attack dataset...")
    test_dataset = Dataset.from_generator(
        readfromfile_generator,
        gen_kwargs={'subset': args.split, 'dir': data_path,
                    'pretrained_model': pretrained_model, 'trim_text': True,
                    'with_pairs': with_pairs}
    )
    if not with_pairs:
        dataset = test_dataset.map(function=dataset_mapping)
        dataset = dataset.remove_columns(["text"])
    else:
        dataset = test_dataset.map(function=dataset_mapping_pairs)
        dataset = dataset.remove_columns(["text1", "text2"])
    dataset = dataset.remove_columns(["fake"])
    keep = subset_indices(len(dataset), args.split, args.limit)
    if keep is not None:
        dataset = dataset.select(keep)

    print(f"Dataset size: {len(dataset)}")

    results = {}
    for attack_name in args.attackers:
        print(f"\n{'='*50}")
        print(f"Running {attack_name} against RL defense selector")
        print(f"{'='*50}")

        # Reset action counts
        victim.action_counts[:] = 0

        # Create attacker
        with no_ssl_verify():
            attacker = create_attacker(attack_name, device)
        if args.max_queries > 0:
            attacker = LimitedAttacker(attacker, args.max_queries)

        # Run attack evaluation
        scorer = BODEGAScore(device, task, align_sentences=True,
                             semantic_scorer=args.semantic_scorer)
        attack_eval = OpenAttack.AttackEval(
            attacker, victim, language='english',
            metrics=[scorer]
        )

        ckpt_path = None
        if args.checkpoint_dir:
            v2_tag = '' if args.protocol == 'legacy' else (
                f"_v2q{args.max_queries}s{args.seed if args.seed is not None else 'x'}")
            ckpt_path = pathlib.Path(args.checkpoint_dir) / (
                f"offline_{task}_{args.victim_model}_{attack_name}{v2_tag}.pt")
            ckpt_meta = {
                'script': 'eval_defense_agent', 'task': task, 'victim': args.victim_model,
                'attack': attack_name, 'policy': args.policy_path,
                'semantic_scorer': args.semantic_scorer, 'dataset_len': len(dataset),
                'chunk_size': args.chunk_size,
            }
            if args.protocol != 'legacy':
                ckpt_meta.update({'protocol': args.protocol, 'max_queries': args.max_queries,
                                  'seed': args.seed})
            avg_q, attack_time = run_chunked_eval(
                attack_eval, attacker, victim, scorer, dataset,
                ckpt_path, ckpt_meta, args.chunk_size, stop_after=args.stop_after)
            summary = {'Avg. Victim Model Queries': avg_q}
        else:
            start = time.time()
            with no_ssl_verify():
                summary = attack_eval.eval(dataset, visualize=True, progress_bar=False)
            attack_time = time.time() - start

        # Compute scores
        start = time.time()
        score_success, score_semantic, score_character, score_BODEGA = scorer.compute()
        eval_time = time.time() - start

        # Get action statistics
        action_stats = victim.get_action_statistics()

        results[attack_name] = {
            'success': score_success,
            'semantic': score_semantic,
            'character': score_character,
            'BODEGA': score_BODEGA,
            'queries': summary['Avg. Victim Model Queries'],
            'time': attack_time,
            'action_stats': action_stats,
        }

        # Print results
        print(f"\nResults for {attack_name}:")
        print(f"  Success:   {score_success:.4f}")
        print(f"  Semantic:  {score_semantic:.4f}")
        print(f"  Character: {score_character:.4f}")
        print(f"  BODEGA:    {score_BODEGA:.4f}")
        print(f"  Queries:   {summary['Avg. Victim Model Queries']:.1f}")
        print(f"  Time:      {attack_time:.1f}s")
        print(f"  Defense selections:")
        for name, stats in action_stats.items():
            if stats['count'] > 0:
                print(f"    {name:20s}: {stats['count']:5d} ({stats['pct']:.1f}%)")

        # Save per-attack results
        out_file = output_dir / f"results_{task}_False_{attack_name}_{args.victim_model}_rl_defense.txt"
        with open(out_file, 'w') as f:
            f.write("# Experiment Configuration\n")
            f.write(f"Task: {task}\n")
            f.write(f"Attack: {attack_name}\n")
            f.write(f"Victim: {args.victim_model}\n")
            f.write(f"Defense: rl_defense\n")
            f.write(f"Semantic scorer: {args.semantic_scorer}\n")
            if args.protocol != 'legacy':
                f.write(f"Protocol: {args.protocol}\n")
                f.write(f"Max queries: {args.max_queries}\n")
                f.write(f"Seed: {args.seed}\n")
                f.write(f"Split: {args.split}\n")
            f.write(f"\n# Results\n")
            f.write(f"Subset size: {len(dataset)}\n")
            f.write(f"Success score: {score_success}\n")
            f.write(f"Semantic score: {score_semantic}\n")
            f.write(f"Character score: {score_character}\n")
            f.write(f"BODEGA score: {score_BODEGA}\n")
            f.write(f"Queries per example: {summary['Avg. Victim Model Queries']}\n")
            f.write(f"Total attack time: {attack_time}\n")
            f.write(f"Total evaluation time: {eval_time}\n")
            f.write(f"\n# Defense Action Distribution\n")
            for name, stats in action_stats.items():
                f.write(f"{name}: {stats['count']} ({stats['pct']:.1f}%)\n")
        if args.protocol != 'legacy':
            write_per_example(per_example_path(out_file), scorer,
                              labels=[d['y'] for d in dataset])
        if ckpt_path is not None:
            ckpt.mark_done(ckpt_path)

        # Cleanup
        del attacker
        gc.collect()

    # Print summary table
    print(f"\n{'='*70}")
    print(f"SUMMARY: RL Defense Selector on {task}/{args.victim_model}")
    print(f"{'='*70}")
    print(f"{'Attack':15s} {'Success':>8s} {'Semantic':>9s} {'Char':>8s} {'BODEGA':>8s} {'Queries':>8s}")
    print("-" * 70)
    avg_bodega = 0.0
    for atk in args.attackers:
        if atk in results:
            r = results[atk]
            print(f"{atk:15s} {r['success']:8.4f} {r['semantic']:9.4f} "
                  f"{r['character']:8.4f} {r['BODEGA']:8.4f} {r['queries']:8.1f}")
            avg_bodega += r['BODEGA']
    avg_bodega /= max(len(results), 1)
    print("-" * 70)
    print(f"{'Average':15s} {'':8s} {'':9s} {'':8s} {avg_bodega:8.4f}")

    # Save summary
    summary_file = output_dir / f"summary_{task}_{args.victim_model}_rl_defense.txt"
    with open(summary_file, 'w') as f:
        f.write(f"RL Defense Selector Summary: {task}/{args.victim_model}\n\n")
        f.write(f"{'Attack':15s} {'Success':>8s} {'Semantic':>9s} {'Char':>8s} {'BODEGA':>8s}\n")
        for atk in args.attackers:
            if atk in results:
                r = results[atk]
                f.write(f"{atk:15s} {r['success']:8.4f} {r['semantic']:9.4f} "
                        f"{r['character']:8.4f} {r['BODEGA']:8.4f}\n")
        f.write(f"\nAvg BODEGA: {avg_bodega:.4f}\n")


if __name__ == '__main__':
    main()
