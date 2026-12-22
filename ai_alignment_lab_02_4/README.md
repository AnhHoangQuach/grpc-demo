# AI Engineering Lab 02.4 — DPO
Python 3.10+ and NumPy only. Reuses the actual 7,218-parameter fixed-window MLP from Lab 02.3 (not a Transformer). Synthetic facts and manually constructed preferences; not for real decisions.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
python ai_alignment_lab_02_4.py --test
python ai_alignment_lab_02_4.py --output my_alignment
python ai_training_lab_02_3.py --load alignment_output/dpo.npz --ask "vpn access requires receipts ?"
```

Default beta=0.5, full-batch SGD, lr=0.03, 160 steps. Frozen SFT reference; actual DPO sequence log probabilities incl EOS; manual gradients, no reward model or PPO training. Base and SFT checkpoints included unchanged. metrics.json contains pairwise likelihood rankings and greedy exact match on 8 training and 6 prompt-disjoint test preference pairs, plus prior SFT and held-out regression checks. One test prompt was a prior held-out evaluation example, not a training prompt. These small synthetic datasets use overlapping vocabulary and closely related variants; not independent evidence of production alignment. Pair lengths differ, so sequence ranking can be affected by length. Included DPO checkpoint fails a reasonable generative-quality deployment gate; it is educational, not a release candidate.

Experiment: change --beta, --lr or --steps and compare frozen test data, not only training loss. For real hyperparameter selection use a separate validation set, protect the final test set from repeated tuning.
