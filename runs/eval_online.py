"""Online RL defense evaluation: the agent learns DURING the attack.

Unlike eval_defense_agent.py (frozen policy), this script lets the
agent update its policy network after each attacked example. The agent
starts uncertain and progressively adapts to the attacker's strategy.

Requires BODEGA in PYTHONPATH.

Usage:
    PYTHONPATH=../BODEGA:. python runs/eval_online.py \
        PR2 BiLSTM ../BODEGA/data/PR2 ../BODEGA/data/PR2/BiLSTM-512.pth results/online/ \
        --attackers DeepWordBug BERTattack PWWS Genetic
"""

import argparse
import gc
import os
import pathlib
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
from agent.online_selector import OnlineRLDefenseSelector
from agent import checkpoint as ckpt
from utils.limited_attacker import LimitedAttacker
from utils.per_example import set_global_seeds, per_example_path, write_per_example, subset_indices


ATTACKERS = ['DeepWordBug', 'BERTattack', 'PWWS', 'Genetic']


def create_attacker(attack_name, device):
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


def run_online_attack(attacker, online_victim, dataset_list, task, device,
                      semantic_scorer='BERTscore',
                      ckpt_path=None, ckpt_meta=None, ckpt_every_s=120.0,
                      stop_after=None, protocol='legacy'):
    """Run attack with online learning: update agent after each example.

    If ``ckpt_path`` is given, the full run state is saved at example
    boundaries (at most every ``ckpt_every_s`` seconds, and always at the end)
    and an existing checkpoint is resumed. Without it, behaviour is unchanged.

    protocol='legacy' reproduces the submitted paper's online numbers: examples
    the defended victim misclassifies before the attack are skipped (left out of
    the denominator) and success is re-checked with one more defended query.
    protocol='v2' follows BODEGA's static evaluation exactly (see
    utils/per_example.py): every example is attacked and success is what
    OpenAttack's own check accepted.
    """
    assert protocol in ('legacy', 'v2'), protocol

    scorer = BODEGAScore(device, task, align_sentences=True,
                         semantic_scorer=semantic_scorer)

    n_success = 0
    n_total = 0
    total_queries = 0
    start_i = 0
    elapsed_before = 0.0
    q_list = []          # per-example victim queries (v2 per-example dump)
    d_list = []          # per-example (decision on original text, fresh decision on final text)
    rng_roots = {'victim': online_victim, 'attacker': attacker}

    if ckpt_path is not None and ckpt_path.exists():
        st = ckpt.load(ckpt_path)
        ckpt.check_meta(st['meta'], ckpt_meta, ckpt_path)
        start_i = st['next_i']
        n_success, n_total, total_queries = st['n_success'], st['n_total'], st['total_queries']
        q_list = list(st.get('q_list', []))
        d_list = list(st.get('d_list', []))
        elapsed_before = st['elapsed']
        ckpt.restore_scorer(scorer, st['pairs'])
        ckpt.restore_online_agent(online_victim, st['agent'])
        n_rng = ckpt.restore_object_rng_states(rng_roots, st['rng_objects'])
        ckpt.set_global_rng_state(st['rng_global'])
        print(f"  RESUMED from {ckpt_path}: {start_i}/{len(dataset_list)} examples done, "
              f"{elapsed_before:.0f}s of attack time so far, {n_rng} private RNGs restored")

    def save_checkpoint(next_i, elapsed):
        ckpt.save(ckpt_path, {
            'meta': ckpt_meta, 'next_i': next_i,
            'n_success': n_success, 'n_total': n_total, 'total_queries': total_queries,
            'q_list': list(q_list), 'd_list': list(d_list),
            'elapsed': elapsed, 'pairs': ckpt.scorer_pairs(scorer),
            'agent': ckpt.online_agent_state(online_victim),
            'rng_objects': ckpt.object_rng_states(rng_roots),
            'rng_global': ckpt.global_rng_state(),
        })

    start_time = time.time()
    last_save = start_time

    for i in range(start_i, len(dataset_list)):
        inst = dataset_list[i]
        x_orig = inst["x"]
        true_label = inst["y"]
        n_total += 1

        if protocol == 'v2':
            # BODEGA protocol: attack every example; OpenAttack's attacker call
            # sets the goal to "change the defended victim's original decision"
            # and raises if its own final check fails.
            online_victim.start_example()
            online_victim.set_context(inst, None)
            try:
                try:
                    adv_text = attacker(online_victim, inst)
                except Exception:
                    adv_text = None
                queries = online_victim.context.invoke
            finally:
                online_victim.clear_context()
            total_queries += queries
            q_list.append(queries)
            if adv_text is not None:
                n_success += 1
            scorer.after_attack({"x": x_orig, "y": true_label}, adv_text)
            # ONLINE LEARNING: the defender observes its decision on the text it
            # finally received (adversarial if the attack produced one).
            first_pred = online_victim._first_pred
            final_pred = online_victim.get_pred([adv_text if adv_text is not None else x_orig])[0]
            d_list.append((-1 if first_pred is None else int(first_pred), int(final_pred)))
            online_victim.observe_result(true_label, final_pred)
            if (i + 1) % 50 == 0:
                elapsed = elapsed_before + time.time() - start_time
                print(f"  [{i+1}/{len(dataset_list)}] ASR={n_success / max(n_total, 1):.3f} | "
                      f"eps={online_victim.policy.eps:.3f} | "
                      f"avg_queries={total_queries / max(n_total, 1):.0f} | {elapsed:.0f}s", flush=True)
            legacy = False
        else:
            orig_pred = online_victim.get_pred([x_orig])[0]
            legacy = True

        if not legacy:
            pass
        elif orig_pred != true_label:
            # Skip misclassified (consistent with BODEGA eval)
            pass
        else:
            # Run the attack
            try:
                goal = OpenAttack.attack_assist.goal.ClassifierGoal(true_label, False)
                online_victim.set_context(inst, None)
                try:
                    adv_text = attacker(online_victim, inst)
                    queries = online_victim.context.invoke
                finally:
                    online_victim.clear_context()
            except Exception as e:
                adv_text = None
                queries = 0

            total_queries += queries

            if adv_text is not None:
                # Attack produced an adversarial example
                final_pred = online_victim.get_pred([adv_text])[0]
                attack_succeeded = (final_pred != true_label)

                if attack_succeeded:
                    n_success += 1

                # Feed to scorer for BODEGA computation
                # after_attack expects (input_dict, adversarial_string_or_None)
                if attack_succeeded:
                    scorer.after_attack({"x": x_orig, "y": true_label}, adv_text)
                else:
                    scorer.after_attack({"x": x_orig, "y": true_label}, None)

                # ONLINE LEARNING: observe result and update
                online_victim.observe_result(true_label, final_pred)
            else:
                # Attack failed to produce adversarial example
                scorer.after_attack({"x": x_orig, "y": true_label}, None)

                # Observe success (defense held)
                online_victim.observe_result(true_label, true_label)

            if (i + 1) % 50 == 0:
                elapsed = elapsed_before + time.time() - start_time
                asr = n_success / max(n_total, 1)
                avg_reward = np.mean(online_victim.reward_history[-50:]) if online_victim.reward_history else 0
                print(f"  [{i+1}/{len(dataset_list)}] ASR={asr:.3f} | "
                      f"eps={online_victim.policy.eps:.3f} | "
                      f"avg_reward(50)={avg_reward:.3f} | "
                      f"{elapsed:.0f}s", flush=True)

        # Example boundary: the only point where the state is consistent.
        if ckpt_path is not None:
            now = time.time()
            last = (i + 1 == len(dataset_list))
            stopping = (stop_after is not None and i + 1 >= stop_after)
            if last or stopping or now - last_save >= ckpt_every_s:
                save_checkpoint(i + 1, elapsed_before + now - start_time)
                last_save = now
            if stopping and not last:
                print(f"  [test] --stop_after {stop_after}: exiting after checkpoint at {i+1}", flush=True)
                os._exit(3)

    attack_time = elapsed_before + time.time() - start_time

    # Compute BODEGA scores
    score_success, score_semantic, score_character, score_BODEGA = scorer.compute()
    avg_queries = total_queries / max(n_total, 1)

    return {
        'success': score_success,
        'semantic': score_semantic,
        'character': score_character,
        'BODEGA': score_BODEGA,
        'queries': avg_queries,
        'time': attack_time,
        'n_total': n_total,
        'n_success': n_success,
        'scorer': scorer,
        'q_list': q_list, 'd_list': d_list,
    }


def main():
    parser = argparse.ArgumentParser(description='Online RL defense evaluation')
    parser.add_argument('task', type=str)
    parser.add_argument('victim_model', type=str)
    parser.add_argument('data_path', type=str)
    parser.add_argument('model_path', type=str, help='Path to victim model')
    parser.add_argument('output_dir', type=str)
    parser.add_argument('--attackers', nargs='+', default=ATTACKERS)
    parser.add_argument('--pretrained', type=str, default=None,
                        help='Path to pretrained offline policy (warm start)')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--max_eps', type=float, default=1.0,
                        help='Initial exploration rate')
    parser.add_argument('--min_eps', type=float, default=0.05)
    parser.add_argument('--warmup', type=int, default=50,
                        help='Examples before epsilon reaches min')
    parser.add_argument('--semantic_scorer', type=str, default='BERTscore',
                        choices=['BERTscore', 'BLEURT'])
    parser.add_argument('--label_source', type=str, default='oracle',
                        choices=['oracle', 'mv7', 'scmv3', 'ens'],
                        help='oracle=gold label (unrealistic); mv7=MajorityVote-7 pseudo-label.')
    parser.add_argument('--reward_mode', type=str, default='hard',
                        choices=['hard', 'soft'],
                        help='hard=±1; soft=±p (winning vote fraction). Only for mv7.')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Save resumable state here and resume from it if present.')
    parser.add_argument('--checkpoint_every_s', type=float, default=120.0)
    # v2 protocol (ACL 2027): same rules as the static rows; see BODEGA utils/per_example.py
    parser.add_argument('--protocol', type=str, default='legacy', choices=['legacy', 'v2'])
    parser.add_argument('--update_mode', type=str, default='chosen', choices=['chosen', 'all'],
                        help="'all' = score every defence on the final text and update all actions.")
    parser.add_argument('--explore_mode', type=str, default='query', choices=['query', 'example'],
                        help="'example' = one explore/exploit draw per attacked example (v2 only).")
    parser.add_argument('--split', type=str, default='attack', choices=['attack', 'dev'],
                        help='dev = model selection for the ACL-2027 variants (never the attack split).')
    parser.add_argument('--max_queries', type=int, default=0,
                        help='Cap victim queries per example (LimitedAttacker); 0 = no cap.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Run seed: global RNGs and agent/defence seeds. None = legacy fixed seeds.')
    # Testing only: restrict the dataset / simulate a kill after N examples.
    parser.add_argument('--limit', type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--stop_after', type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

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

    # Load dataset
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
    dataset_list = list(dataset)
    keep = subset_indices(len(dataset_list), args.split, args.limit)
    if keep is not None:
        dataset_list = [dataset_list[k] for k in keep]

    print(f"Dataset size: {len(dataset_list)}")

    results = {}
    for attack_name in args.attackers:
        print(f"\n{'='*60}")
        print(f"ONLINE RL vs {attack_name}")
        print(f"{'='*60}")

        # Fresh online agent for each attacker
        if args.seed is not None:
            set_global_seeds(args.seed)
        online_victim = OnlineRLDefenseSelector(
            base_victim,
            seed=42 if args.seed is None else 42 + args.seed,
            lr=args.lr,
            max_eps=args.max_eps,
            min_eps=args.min_eps,
            warmup_examples=args.warmup,
            pretrained_path=args.pretrained,
            verbose=False,
            label_source=args.label_source,
            explore_mode=args.explore_mode,
            update_mode=args.update_mode,
            reward_mode=args.reward_mode,
        )

        with no_ssl_verify():
            attacker = create_attacker(attack_name, device)
        if args.max_queries > 0:
            attacker = LimitedAttacker(attacker, args.max_queries)

        ckpt_path = ckpt_meta = None
        if args.checkpoint_dir:
            v2_tag = '' if args.protocol == 'legacy' else (
                f"_v2q{args.max_queries}s{args.seed if args.seed is not None else 'x'}"
                + ('' if args.split == 'attack' else f"_{args.split}{len(dataset_list)}")
                + ('' if args.explore_mode == 'query' else f"_x{args.explore_mode}")
                + ('' if args.update_mode == 'chosen' else f"_u{args.update_mode}"))
            ckpt_path = pathlib.Path(args.checkpoint_dir) / (
                f"online_{task}_{args.victim_model}_{attack_name}_"
                f"{args.label_source}_{args.reward_mode}{v2_tag}.pt")
            ckpt_meta = {
                'script': 'eval_online', 'task': task, 'victim': args.victim_model,
                'attack': attack_name, 'label_source': args.label_source,
                'reward_mode': args.reward_mode, 'pretrained': args.pretrained,
                'lr': args.lr, 'max_eps': args.max_eps, 'min_eps': args.min_eps,
                'warmup': args.warmup, 'semantic_scorer': args.semantic_scorer,
                'dataset_len': len(dataset_list),
            }
            if args.protocol != 'legacy':   # legacy checkpoints keep their exact meta
                ckpt_meta.update({'protocol': args.protocol, 'max_queries': args.max_queries,
                                  'seed': args.seed, 'split': args.split,
                                  'explore_mode': args.explore_mode,
                                  'update_mode': args.update_mode})

        with no_ssl_verify():
            res = run_online_attack(
                attacker, online_victim, dataset_list, task, device,
                semantic_scorer=args.semantic_scorer,
                ckpt_path=ckpt_path, ckpt_meta=ckpt_meta,
                ckpt_every_s=args.checkpoint_every_s, stop_after=args.stop_after,
                protocol=args.protocol,
            )

        results[attack_name] = res
        action_stats = online_victim.get_action_statistics()

        print(f"\nResults for {attack_name}:")
        print(f"  Success:   {res['success']:.4f}")
        print(f"  Semantic:  {res['semantic']:.4f}")
        print(f"  Character: {res['character']:.4f}")
        print(f"  BODEGA:    {res['BODEGA']:.4f}")
        print(f"  Queries:   {res['queries']:.1f}")
        print(f"  Time:      {res['time']:.1f}s")
        print(f"  Defense selections:")
        for name, stats in action_stats.items():
            if stats['count'] > 0:
                print(f"    {name:20s}: {stats['count']:5d} ({stats['pct']:.1f}%)")

        # Learning curve
        curve = online_victim.get_learning_curve(window=20)
        if curve:
            print(f"  Learning curve (reward, window=20):")
            print(f"    Start: {curve[0]:.3f}")
            print(f"    End:   {curve[-1]:.3f}")
            print(f"    Peak:  {max(curve):.3f}")

        # Save results
        out_file = output_dir / f"results_{task}_False_{attack_name}_{args.victim_model}_online_rl.txt"
        with open(out_file, 'w') as f:
            f.write("# Experiment Configuration\n")
            f.write(f"Task: {task}\n")
            f.write(f"Attack: {attack_name}\n")
            f.write(f"Victim: {args.victim_model}\n")
            f.write(f"Defense: online_rl\n")
            f.write(f"LR: {args.lr}\n")
            f.write(f"Max eps: {args.max_eps}\n")
            f.write(f"Min eps: {args.min_eps}\n")
            f.write(f"Warmup: {args.warmup}\n")
            f.write(f"Pretrained: {args.pretrained or 'none'}\n")
            f.write(f"Semantic scorer: {args.semantic_scorer}\n")
            if args.protocol != 'legacy':
                f.write(f"Label source: {args.label_source}\n")
                f.write(f"Reward mode: {args.reward_mode}\n")
                f.write(f"Protocol: {args.protocol}\n")
                f.write(f"Max queries: {args.max_queries}\n")
                f.write(f"Seed: {args.seed}\n")
                f.write(f"Split: {args.split}\n")
                f.write(f"Explore mode: {args.explore_mode}\n")
                f.write(f"Update mode: {args.update_mode}\n")
            f.write(f"\n# Results\n")
            f.write(f"Subset size: {res['n_total']}\n")
            f.write(f"Success score: {res['success']}\n")
            f.write(f"Semantic score: {res['semantic']}\n")
            f.write(f"Character score: {res['character']}\n")
            f.write(f"BODEGA score: {res['BODEGA']}\n")
            f.write(f"Queries per example: {res['queries']}\n")
            f.write(f"Total attack time: {res['time']}\n")
            hits = getattr(online_victim, 'pseudo_hits', [])
            if args.protocol != 'legacy' and hits:
                f.write(f"Pseudo-label accuracy: {sum(hits) / len(hits)}\n")
            f.write(f"\n# Defense Action Distribution\n")
            for name, stats in action_stats.items():
                f.write(f"{name}: {stats['count']} ({stats['pct']:.1f}%)\n")
            f.write(f"\n# Learning Curve (window=20)\n")
            for j, val in enumerate(curve):
                f.write(f"{j},{val:.4f}\n")
        if args.protocol != 'legacy':
            write_per_example(per_example_path(out_file), res['scorer'],
                              labels=[d['y'] for d in dataset_list], queries=res['q_list'])
            dpath = pathlib.Path(str(per_example_path(out_file)).replace('perex_', 'diag_'))
            with open(dpath, 'w') as f:
                f.write("idx\tlabel\tfirst_pred\tfinal_pred\n")
                for j, (d, (fp, fn)) in enumerate(zip(dataset_list, res['d_list'])):
                    f.write(f"{j}\t{d['y']}\t{fp}\t{fn}\n")

        # Save trained online model
        model_out = output_dir / f"online_model_{task}_{args.victim_model}_{attack_name}.pth"
        online_victim.save(str(model_out))
        if ckpt_path is not None:
            ckpt.mark_done(ckpt_path)

        del attacker, online_victim
        gc.collect()

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY: Online RL Defense on {task}/{args.victim_model}")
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


if __name__ == '__main__':
    main()
