"""Online RL defense selector that learns during the attack.

Unlike the offline selector (frozen policy), this one updates its
policy network after each attacked example, adapting in real-time to
the attacker's strategy.

Flow per example:
  1. Attacker queries victim multiple times to craft adversarial text
  2. Each query goes through our selector → picks defense based on features
  3. After the full attack on this example, we observe the outcome
  4. Update the policy network with this experience
  5. Next example benefits from the updated policy

Requires BODEGA in PYTHONPATH.
"""

import random
from typing import List, Optional

import numpy as np
import torch
import OpenAttack

from agent.features import TextFeatureExtractor
from agent.policy_network import DefensePolicy
from agent.replay_buffer import ReplayBuffer
from agent.defense_env import DEFAULT_ACTION_SPACE, get_action_names, DEFENSE_COSTS
from defenses.preprocessing import get_defense


class OnlineRLDefenseSelector(OpenAttack.Classifier):
    """Adaptive defense selector that learns online during attacks.

    Each call to get_prob/get_pred:
      - Extracts text features
      - Selects defense via epsilon-greedy
      - Tracks the (features, action) for later reward assignment

    Call `observe_result(true_label)` after each attacked example to
    inject the reward and update the policy network.
    """

    def __init__(
        self,
        victim: OpenAttack.Classifier,
        action_space=None,
        seed: int = 42,
        lr: float = 1e-3,
        max_eps: float = 1.0,
        min_eps: float = 0.05,
        warmup_examples: int = 50,
        batch_size: int = 16,
        buffer_size: int = 5000,
        pretrained_path: Optional[str] = None,
        verbose: bool = False,
        label_source: str = 'oracle',
        reward_mode: str = 'hard',
        mv_k: int = 7,
        mv_perturb_prob: float = 0.1,
        explore_mode: str = 'query',
        update_mode: str = 'chosen',
    ):
        # label_source: 'oracle' uses the gold label; 'mv7' derives a pseudo-label
        # from a MajorityVote(k=mv_k) wrapper on the base victim (no gold access).
        # reward_mode: 'hard' → ±1; 'soft' → ±p where p is the winning vote fraction.
        # ACL-2027 candidates (no gold access either; chosen on the dev split):
        #   'scmv3' - pseudo-label from spellcheck_mv@3 (strongest static defence);
        #   'ens'   - majority of the 8 action defences' decisions on the final text.
        if label_source not in ('oracle', 'mv7', 'scmv3', 'ens'):
            raise ValueError(f"label_source must be oracle|mv7|scmv3|ens, got {label_source}")
        if reward_mode not in ('hard', 'soft'):
            raise ValueError(f"reward_mode must be 'hard' or 'soft', got {reward_mode}")
        self.label_source = label_source
        self.reward_mode = reward_mode
        # explore_mode: 'query'   - epsilon-greedy at every victim query (original MACABEU);
        #               'example' - one explore/exploit draw per attacked example: with prob eps a
        #                           random defence is fixed for the whole example, otherwise greedy.
        #                           The attacker can no longer sample the weakest defence by re-querying.
        if explore_mode not in ('query', 'example'):
            raise ValueError(f"explore_mode must be 'query' or 'example', got {explore_mode}")
        self.explore_mode = explore_mode
        # update_mode: 'chosen' - learn only from the served action (original MACABEU);
        #              'all'    - full-information update: every defence is scored on the final
        #                         text, as in offline training (defense_env), so no exploration
        #                         has to be served to the attacker.
        if update_mode not in ('chosen', 'all'):
            raise ValueError(f"update_mode must be 'chosen' or 'all', got {update_mode}")
        self.update_mode = update_mode
        self._forced_action = None
        self._first_pred = -1        # -1 = not tracking (legacy); None = waiting for 1st query

        self.victim = victim
        self.action_space = action_space or DEFAULT_ACTION_SPACE
        self.verbose = verbose
        self.batch_size = batch_size
        self.feature_extractor = TextFeatureExtractor()

        n_features = TextFeatureExtractor.NUM_FEATURES
        n_actions = len(self.action_space)
        action_names = get_action_names(self.action_space)

        # Policy network
        self.policy = DefensePolicy(
            n_features=n_features,
            n_actions=n_actions,
            action_names=action_names,
            lr=lr,
            max_eps=max_eps,
            min_eps=min_eps,
            warmup_steps=warmup_examples
        )

        # Load pretrained weights if available (warm start)
        if pretrained_path:
            self.policy.load(pretrained_path)
            # Reset epsilon for online exploration
            self.policy.eps = max_eps
            self.policy.step_count = 0
            self.policy.warmup_steps = warmup_examples

        self.replay_buffer = ReplayBuffer(capacity=buffer_size)

        # Pre-create defense wrappers
        self.defenses = {}
        for i, (defense_name, param) in enumerate(self.action_space):
            if defense_name == 'none':
                self.defenses[i] = victim
            else:
                self.defenses[i] = get_defense(
                    defense_name, victim, param=param,
                    seed=seed, verbose=False
                )

        # Pseudo-label estimator for true-online mode. Independent from the
        # action-space MV to keep the two RNGs decoupled.
        self.mv_estimator = None
        if self.label_source == 'mv7':
            self.mv_estimator = get_defense(
                'majority_vote', victim, param=mv_k,
                seed=seed + 1000, verbose=False)
            self.mv_estimator.perturbation_prob = mv_perturb_prob
        elif self.label_source == 'scmv3':
            self.mv_estimator = get_defense(
                'spellcheck_mv', victim, param=3,
                seed=seed + 1000, verbose=False)
        # Diagnostics only (never used in the reward): did the pseudo-label match gold?
        self.pseudo_hits = []

        # Tracking for current example
        self._current_features = None
        self._current_action = None
        self._current_text = None

        # Statistics
        self.action_counts = np.zeros(n_actions, dtype=int)
        self.example_count = 0
        self.total_reward = 0.0
        self.reward_history = []

    def get_pred(self, input_: List[str]) -> np.ndarray:
        return self.get_prob(input_).argmax(axis=1)

    def get_prob(self, input_: List[str]) -> np.ndarray:
        """Select defense per text and apply it.

        Tracks the most recent (features, action) for reward assignment.
        """
        all_probs = []
        for text in input_:
            features = self.feature_extractor.extract(text)
            if self.explore_mode == 'example':
                action = (self._forced_action if self._forced_action is not None
                          else self.policy.select_action(features, greedy=True))
            else:
                action = self.policy.select_action(features, greedy=False)
            self.action_counts[action] += 1

            # Track for reward assignment (keep last seen)
            self._current_features = features
            self._current_action = action
            self._current_text = text

            if self.verbose:
                print(f"[ONLINE_RL] eps={self.policy.eps:.3f} "
                      f"action={self.policy.action_names[action]} "
                      f"| {text[:50]}...")

            prob = self.defenses[action].get_prob([text])
            all_probs.append(prob[0])
            if self._first_pred is None:     # attacker's first query = the original text
                self._first_pred = int(np.argmax(prob[0]))

        return np.array(all_probs)

    def start_example(self):
        """Called before each attacked example (v2 protocol)."""
        self._first_pred = None
        if self.explore_mode == 'example':
            self._forced_action = (random.randrange(self.policy.n_actions)
                                   if random.random() < self.policy.eps else None)

    def observe_result(self, true_label: int, prediction_after_attack: int):
        """Called after each attacked example to provide reward.

        Args:
            true_label: Ground truth label for this example
            prediction_after_attack: What the defended victim predicted
                                     for the final adversarial text
        """
        if self._current_features is None:
            return

        votes = None
        if self.update_mode == 'all' or self.label_source == 'ens':
            # each defence's decision on the final text (the served one keeps its decision)
            votes = np.array([int(prediction_after_attack) if (self.update_mode == 'all' and a == self._current_action)
                              else int(np.argmax(self.defenses[a].get_prob([self._current_text])[0]))
                              for a in range(len(self.defenses))])
        if self.label_source != 'oracle':
            # Deployment-realistic pseudo-label: no gold access.
            if self.label_source == 'ens':
                counts = np.bincount(votes, minlength=2)
                pseudo_label = int(np.argmax(counts))
                p = float(counts[pseudo_label]) / len(votes)
            else:
                # MV(k) / sc_mv@3 give a vote-fraction distribution on the last-seen text.
                probs = self.mv_estimator.get_prob([self._current_text])[0]
                pseudo_label = int(np.argmax(probs))
                p = float(probs[pseudo_label])
            self.pseudo_hits.append(int(pseudo_label == true_label))
            match = (prediction_after_attack == pseudo_label)
            if self.reward_mode == 'soft':
                correct = p if match else -p
            else:
                correct = 1.0 if match else -1.0
        else:
            pseudo_label, p = true_label, 1.0
            correct = 1.0 if prediction_after_attack == true_label else -1.0
        cost = DEFENSE_COSTS.get(self._current_action, 0.0)
        reward = correct - cost

        # Store experience
        if self.update_mode == 'all':
            for a in range(len(self.defenses)):
                m = (votes[a] == pseudo_label)
                c = (p if m else -p) if (self.reward_mode == 'soft' and self.label_source != 'oracle') \
                    else (1.0 if m else -1.0)
                self.replay_buffer.push(self._current_features, a, c - DEFENSE_COSTS.get(a, 0.0))
        else:
            self.replay_buffer.push(
                self._current_features,
                self._current_action,
                reward
            )

        self.total_reward += reward
        self.example_count += 1
        self.reward_history.append(reward)

        # Learn from replay buffer
        if len(self.replay_buffer) >= self.batch_size:
            f_batch, a_batch, r_batch = self.replay_buffer.sample(self.batch_size)
            loss = self.policy.update(f_batch, a_batch, r_batch)

            if self.verbose and self.example_count % 20 == 0:
                avg_recent = np.mean(self.reward_history[-20:])
                print(f"[ONLINE_RL] Example {self.example_count} | "
                      f"loss={loss:.4f} | eps={self.policy.eps:.3f} | "
                      f"avg_reward(20)={avg_recent:.3f}")

        # Reset tracking
        self._current_features = None
        self._current_action = None

    def get_action_statistics(self) -> dict:
        total = max(self.action_counts.sum(), 1)
        stats = {}
        for i, name in enumerate(self.policy.action_names):
            count = int(self.action_counts[i])
            stats[name] = {'count': count, 'pct': round(count / total * 100, 1)}
        return stats

    def get_learning_curve(self, window: int = 20) -> List[float]:
        """Return moving average of rewards over time."""
        if len(self.reward_history) < window:
            return self.reward_history
        curve = []
        for i in range(window, len(self.reward_history) + 1):
            curve.append(np.mean(self.reward_history[i - window:i]))
        return curve

    def get_modifications(self):
        return []

    def save_modifications(self, path: str):
        pass

    def clear_modifications(self):
        pass

    def finalise(self):
        if hasattr(self.victim, 'finalise'):
            self.victim.finalise()

    def save(self, path: str):
        self.policy.save(path)
