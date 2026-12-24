# Lab 02.6 — Adaptive Reasoning Router
Python 3.10+, standard library only. Offline; no API keys, no GPU, no billed requests.
Reuses the actual Gateway/Adapter contract from Lab 01.5. Does NOT call or benchmark a real LLM.

## Run
```bash
python ai_reasoning_lab_02_6.py --test
python ai_reasoning_lab_02_6.py --benchmark --report benchmark.json
python ai_reasoning_lab_02_6.py --vote
python ai_reasoning_lab_02_6.py --case case-19
python ai_reasoning_lab_02_6.py --case case-09
python ai_reasoning_lab_02_6.py --case case-29
```
Use --strategy all-standard or all-reasoning for comparisons. Both baseline strategies
route image inputs to the same vision stub. For arbitrary new tasks, copy golden.json
and pass --dataset custom.json; expected answers are only used during evaluation.

## Design
- Typed Task extends Request, UsageResult extends Result.
- Rule-based router: intent, presence of image, multistep recovery / itinerary constraints.
- On invalid SLM output, escalate once to standard; aggregate usage for both calls.
- Schema check is not semantic verification. UNKNOWN means missing policy lookup.
- Provider stubs are deterministic Python functions. Standard math intentionally omits
  recovery and standard planning intentionally ignores constraints; reasoning stubs perform
  the full computation. SLM deliberately only accepts the narrow booking format.
  Image stub counts cells in tiny grayscale matrices, not actual multimodal inference.
- Synthetic token counts are regex proxies; reasoning tokens are assigned estimates,
  not observed hidden model output. Prices are hypothetical USD/1M tokens, delay uses
  asyncio.sleep; latency measures the local orchestration plus that delay, not an API.
  Output tokens include reasoning tokens; application error envelope is not billed.
- All-reasoning / adaptive accuracy reaches 100% by construction on this small
  teaching fixture. Golden examples are developer-authored, not held-out production data.
- No real provider credentials, no HTTP server, no model training, no streaming TTFT.
- Vote demo samples a toy distribution with 60% probability for correct answer per
  sample. 1,000 seeded trials per N. Independence is an illustrative assumption.
- Production needs real adapters and token usage, modality validation, isolated
  test sets, timeout/budget enforcement, quality checks, actual cost data, security.
  This demo only has one target per tier; gateway retry/fallback is deliberately disabled
  in benchmark (max_attempts=1) and quality escalation is separate.
