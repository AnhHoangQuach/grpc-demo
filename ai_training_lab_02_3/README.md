# AI Engineering Lab 02.3 — Pre-training & SFT

Python 3.10+ and NumPy only. No API key. Educational fixed-window MLP with manual backpropagation, **not a Transformer**. All information is synthetic, including HR/VPN/expense examples.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
python ai_training_lab_02_3.py --test
python ai_training_lab_02_3.py --output my_checkpoints
python ai_training_lab_02_3.py --load checkpoints/instruct.npz --ask "what is vpn policy ?"
```

Windows: activate via `.venv\Scripts\activate` in CMD or `.venv\Scripts\Activate.ps1` in PowerShell.
The included checkpoints and metrics are from the default run on CPU using NumPy 2.3.5. Training with default seed is reproducible within numerical differences across platforms. No internet needed after installing NumPy.

- base.npz: after next-token pretraining.
- instruct.npz: initialized from base, updated with assistant-only next-token SFT.
- metrics.json: loss and exact-match results (seen and near-variant held-out prompts).
- Code: learned embedding, fixed 8-token context, tanh MLP, softmax, cross-entropy, explicit SGD, greedy decoding, training and checkpoint tests.

The toy dataset is tiny and deliberately limited. High seen accuracy is memorization, not evidence of production generalization. Held-out prompts are only 4 nearby variants. Do not use the toy model to answer real policy questions. Train on your own synthetic examples to experiment.
