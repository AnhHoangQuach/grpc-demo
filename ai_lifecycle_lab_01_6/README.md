# Lab 06 — AI release lifecycle (Python 3.10+)

Self-contained extension of lab 1.5. No dependencies, keys, or network for the demo.
The included gateway.py is the earlier multi-model gateway. All releases in
this lab use PolicyMock, with scripted business-answer codes and simulated faults.
Neither accuracy nor latency represents a real LLM benchmark.

Run from this folder:
    python -m unittest -v
    python lifecycle.py evaluate --candidate candidate
    python lifecycle.py evaluate --candidate bad --report reports/bad.json
    python lifecycle.py demo

The bad candidate should return exit status 1. Reports are JSON.
The demo evaluates stable and candidate on ten cases, rejects a bad release,
routes synthetic sessions by SHA256 buckets, expands from 10% to 50%,
promotes, manually rolls back and separately demonstrates automatic rollback.

Release objects bind model id, prompt content, knowledge content, output contract
and max tokens to a SHA256 fingerprint. CI checks the evaluation of the selected
candidate; deployment start checks report fingerprints and dataset hash.
Report objects are trusted local lab values, not signed provenance.
In actual production use immutable content digests, image/commit digest,
provider/model snapshot, decoding/tool settings, eval/judge version, retrieval
index snapshot and authenticated build artifacts. Verify approvals and time windows.

Copy all files (including .github) to the root of your own GitHub repository.
Workflow runs unit tests and offline evaluation before simulated rollout.
It does not deploy to GitHub, Kubernetes or a live endpoint. The simulate-rollout
job independently reruns the local evaluation. Set branch protection / required
checks yourself before relying on merge blocking. Pin reviewed action commit SHAs
in a real production repo.

Integration: ReleaseService.answer() invokes Gateway.generate() using a target
pinned to the release model id. For live inference, construct the approved
OpenAIAdapter/AnthropicAdapter from gateway.py with the actual snapshot ID;
adjust the expected structured-output contract and evaluation. Do not send real
customer data from the demo. Use a service lifespan to retain Gateway clients and
breaker state per release; close clients at shutdown. Deploy state is purely
in-memory and the canary traffic is synthetic. Real deployment needs durable
version aliases/traffic control, monitoring windows with sample minima, state
coordination, audit and approvals. Do not reuse stale online reports for rollout.

The simple exact-match evaluator works only for controlled canonical codes.
It does not evaluate free text, semantic correctness, grounding, or real safety.
No latency/cost thresholds are used in the mock gate. Add real benchmarks and
critical safety/security checks before using any release gate in production.
