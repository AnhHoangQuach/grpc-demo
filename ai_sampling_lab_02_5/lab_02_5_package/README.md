# Lab 02.5 — Inference & Sampling Parameters
Python 3.10+, NumPy, CPU only. No API fees or hosted calls.
Reuses actual Base, SFT (instruct), DPO checkpoints from labs 02.3–02.4.
MiniLM is a fixed-window MLP, not a Transformer; tokenizer is tiny and English only.

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python ai_sampling_lab_02_5.py --test
python ai_sampling_lab_02_5.py --benchmark --report benchmark.json
python ai_sampling_lab_02_5.py --ask "what is vpn policy ?" --tier precise
python ai_sampling_lab_02_5.py --ask "what is vpn policy ?" --tier creative
python ai_sampling_lab_02_5.py --ask "what is vpn policy ?" --tier aligned
```

Windows activation: .venv\Scripts\activate (or Activate.ps1 in PowerShell).

Import SamplingConfig, distribution, sample, generate, Choices, structured, make_gateway
to experiment. Filter order: repetition, frequency/presence, masks, temperature,
top-k, top-p; at zero temperature choose argmax immediately after penalties/masks.
All penalties consider generated token IDs only. Seed per request for local reproducibility.
Top-k 0 and top-p 1 disable respective filters. A positive repetition penalty >1 discourages repetition.
Stop sequences are exact token ID suffixes, not general streaming text matching.
Raw output token count includes EOS and stop IDs; visible tokens exclude them.
Input count is full encoded prompt, although only the last 8 IDs are fed to the MLP.

The structured example masks output using a finite set of known answer strings,
maps the completed choice to an enum, and serializes JSON with Python. It is not
a general JSON grammar or semantic validator. An unknown question can yield an
incorrect but schema-valid answer. Incomplete generation is rejected.
Do not use for real policy decisions. Gateway is local/in-process, not an HTTP server;
the old Request contract has no sampling fields, so versioned tier policies select
the checkpoint and sampler. Existing Result does not include finish_reason.
The toy chat template has no system role; nonempty system prompts are rejected.
asyncio.to_thread avoids blocking the main event loop but cancellation cannot
interrupt active NumPy work. Production deployment needs resource limits, validation,
observability and tests with realistic golden data.

## Benchmark
100 fixed seeds for the same seen VPN question per checkpoint/configuration.
Held-out: 4 prompts x 10 seeds, exact match with synthetic reference answers.
Greedy repeats identical seeds, so not independent examples. Small dataset only.
See benchmark.json for measured results. The nine unit tests exercise the sampler,
stop handling, constrained completion and gateway integration.
