# Constrained LLM Routing Engine

A drop-in, **OpenAI-compatible gateway** that minimizes LLM inference cost subject to a bounded quality loss — built as a chain of four cost off-ramps (exact cache → error-bounded semantic cache → learned router → cascade verifier), so the expensive frontier model is only ever the last resort.

Built and evaluated entirely offline against **[RouterBench](https://arxiv.org/abs/2403.12031)** (36,497 prompts × 11 models of pre-recorded inference outcomes) — zero API spend, fully deterministic, every figure in this README reproducible from the scripts in this repo.

**Headline result** (held-out workload, weak = `mistral-7b-chat`, strong = `gpt-4-1106-preview`): the full system serves **95% of always-GPT-4 quality at 70% of its cost**, with every semantic-cache hit certified under a user-set error bound δ = 0.05 — **zero incorrect cache hits observed** across every evaluation drive.

---

## The idea as one optimization

The whole system is a single constrained optimization over a routing policy π:

```
min_π  E_q[ cost_π(q) ]
s.t.   p99(latency_π) ≤ L_SLO
       E_q[ Δquality_π(q) ] ≤ Y
```

Each component removes probability mass from the expensive term without violating the constraints, and each exposes one interpretable dual-variable-like knob:

| Component | What it does | Knob |
|---|---|---|
| Semantic cache (vCache-style) | answers repeats without any model call, under a *certified* error bound | **δ** — max P(incorrect hit) |
| Predictive router | decides weak vs strong tier *before* generation | **α** — cost threshold on P(strong ≻ weak \| q) |
| Cascade verifier | scores the weak tier's actual answer; escalates failures | **τ** — acceptance gate on g(q, a) |

## Architecture

```
                          ┌─────────────────────────────────────────┐
                          │              OFFLINE (build)             │
                          │  RouterBench (~401k inference outcomes)  │
                          │        │                                 │
                          │        ├─▶ train router (MF bilinear)    │
                          │        ├─▶ calibrate cache thresholds    │
                          │        └─▶ fit cascade verifier gate     │
                          └───────────────────┬──────────────────────┘
                                              │ artifacts (weights, thresholds)
                                              ▼
   REQUEST                          ┌──────────────────────┐
     │                              │   FastAPI Gateway     │
     ▼                              │ (OpenAI-compatible)   │
 ┌───────────────┐   miss   ┌───────┴────────┐   miss   ┌──────────────┐
 │ [1] Exact     │─────────▶│ [2] Semantic   │─────────▶│ [3] Router    │
 │     cache     │          │     cache      │          │  (difficulty  │
 │ (Redis O(1))  │◀── hit   │ (embed + ANN,  │◀── hit   │  classifier)  │
 └──────┬────────┘  return  │  vCache gate)  │  return  └──────┬───────┘
        │                   └────────────────┘                 │
        │                                          weak tier ◀──┤──▶ strong tier
        │                                              │        │        │
        │                                              ▼        │        ▼
        │                                    ┌──────────────────┐   ┌──────────┐
        │                                    │ [4] Verifier g(·) │   │ [5] Strong│
        │                                    │  pass → return    │   │   model   │
        │                                    │  fail → escalate ─┼──▶│ (frontier)│
        │                                    └──────────────────┘   └─────┬─────┘
        │                                                                 │
        └──────────────────────────┬──────────────────────────────────────┘
                                    ▼
                        ┌───────────────────────────┐
                        │   Telemetry / eval store   │
                        │ route · cost · TTFT · p99  │
                        └───────────────────────────┘
```

**Decision rules.**
- **Router** — route to strong iff `P_θ(strong ≻ weak | q) ≥ α`. `P_θ` is a matrix-factorization bilinear head over frozen MiniLM embeddings (RouteLLM-style), collapsed to `σ(v_q·w + b)` so serving is numpy-only.
- **Cascade** — an *external* verifier `g(q, a) ∈ [0,1]` (an MLP over `[v_q, v_a, v_q⊙v_a, |v_q−v_a|]` — never the weak model's self-assessment, which hallucinates confidence) accepts the weak answer iff `g ≥ τ`, else escalates and honestly pays for both calls.
- **Semantic cache** — instead of one global cosine threshold (the GPTCache convention, shown below to be unsafe), *per-entry* admission thresholds are learned offline under `max hit-rate s.t. P(incorrect hit) ≤ δ`, each region certified with an exact one-sided Clopper–Pearson bound. Where cosine similarity saturates (sim = 1.0), a verified-duplicate ramp settles identity by string equality — zero-risk by construction.
- **Route first, cascade within the tier** — cascades add a serial round-trip, so the predictive router keeps them off the latency-critical path.

## How it was built — five phases

| Phase | What was built | Key artifact |
|---|---|---|
| **0 — Offline simulation** | RouterBench loading + schema discovery; always-weak / always-strong / random baselines; oracle upper bounds; first Pareto plot. Proved the premise: the pair oracle beats always-GPT-4 on *both* axes. | `run_phase0.py`, `results/phase0_pareto.png` |
| **1 — Gateway + dual cache** | Async FastAPI gateway with OpenAI-compatible `/v1/chat/completions` (non-streaming + SSE), exact-match Redis cache, semantic cache (FAISS + MiniLM, static θ), per-request telemetry, live dashboard. A replay backend answers from RouterBench's recorded responses — zero spend, deterministic. | `gateway/`, `run_gateway.py` |
| **2 — Learned router + cascade** | MF router trained on preference labels (BCE), FrugalGPT-style cascade with an external verifier MLP; (α, τ) calibrated on a validation split, test split reserved for reported numbers; both gates wired into the gateway behind config flags. | `artifacts/router/`, `artifacts/verifier/`, `results/phase2_*.png` |
| **3 — Adaptive semantic cache** | vCache-style per-entry thresholds with Clopper–Pearson certification at δ; shadow-labeling pipeline that adjudicates every would-be hit against ground truth for free; verified-duplicate ramp for sim = 1.0. Exposed that **no static θ is safe on this data** (>50% of static hits are wrong at every θ). | `artifacts/cache_thresholds.json`, `results/phase3_cache_curve.png` |
| **4 — Evaluation & write-up** | Redundancy sweep proving the cache scales safely; end-to-end ablation drives (cache / router / cascade / full) on one identical seeded workload; master Pareto frontiers for cost and tail latency; this README. | `scripts/run_final_benchmarks.py`, `results/phase4_*` |

## Repository structure

```
run_gateway.py               start the gateway (checks Redis first) — OpenAI-compatible on :8000
run_phase0.py                offline baselines + the first Pareto figure
requirements.txt             pinned deps (pandas <3 required by the RouterBench pickle)

routing/                     offline library (no FastAPI dependency)
  data.py                    RouterBench download, schema discovery, RoutingDataset
  metrics.py                 cost/quality evaluation, threshold sweeps, Pareto front
  routers.py                 Router protocol + always-weak/strong, random, prompt-length baselines
  learned.py                 MF router: torch training → collapsed numpy weights; AUC
  verifier.py                cascade verifier: feature map + numpy MLP + trainer
  cascade.py                 offline (α, τ) policy evaluation and grid sweep
  vcache.py                  Clopper–Pearson bound, region certification, calibration hierarchy
  embeddings.py              batch corpus embedding with content-hash on-disk cache
  plotting.py                shared palette + Phase 0 Pareto figure

gateway/                     online serving (components know nothing about FastAPI; app.py orchestrates)
  app.py                     the request path: ramps [1]→[2]→[3]→[4]→[5], telemetry, SSE
  config.py                  GatewayConfig — every field overridable via GATEWAY_* env vars
  schemas.py                 OpenAI-compatible pydantic models
  backends.py                ModelBackend protocol; ReplayBackend (RouterBench) + EchoBackend (tests)
  router.py                  RouterGate: serves P ≥ α → strong (numpy-only)
  verifier.py                VerifierGate: g(q, a) ≥ τ → accept weak, else escalate
  telemetry.py               per-request trace (route, cost, sim, TTFT, escalation) → JSONL + /stats
  dashboard.html             self-contained live dashboard at /dashboard
  cache/
    exact.py                 Redis exact-match cache, key = sha256(model + messages + params)
    embedding.py             lazy sentence-transformers embedder (all-MiniLM-L6-v2)
    semantic.py              FAISS cosine index + per-entry bounds + verified-duplicate ramp

scripts/                     entrypoints (each documents its own usage)
  check_env.py               Redis health check with fix-it hints
  train_router.py            → artifacts/router/ + phase2_router_pareto.png
  train_verifier.py          → artifacts/verifier/ + phase2_cascade_pareto.png
  drive_cache_workload.py    seeded replay workload through the real gateway (--dup-rate re-asks)
  calibrate_vcache.py        telemetry → certified per-entry thresholds (artifacts/cache_thresholds.json)
  eval_cache.py              adaptive-δ vs static-θ ablation on the held-out split
  sweep_redundancy.py        hit rate vs injected redundancy at pinned δ
  run_final_benchmarks.py    ablation drives + matrix + the two Pareto figures below

artifacts/                   trained weights + calibrated thresholds (committed: the repo serves without retraining)
results/                     every figure and CSV referenced here
tests/                       56 tests: cache semantics, gate math, CP bound, e2e flows incl. ablation flags
```

## Results

All configurations are evaluated on the **identical seeded workload**: the held-out test split (7,298 requests, stratified by eval set, seed 42) streamed with 30% Zipf-popular re-asks carrying jittered sampling parameters — traffic that dodges the exact cache and lands on the semantic layer, exactly what a semantic cache exists to monetize. Two built-in cross-checks pass: the driven router-only point lands *exactly* on its offline evaluation (Δquality = 0.00000), and the full system's cache-error count is 0.

### Cost vs quality — the headline frontier

![Cost vs quality frontier](results/phase4_pareto_cost.png)

The cascade family (violet) dominates both the random baseline and the router-only family across the whole cost range. The **full system** (★) sits *left of the offline cascade frontier* at identical quality — that horizontal gap is the semantic cache's contribution: certified-duplicate hits remove cost without touching quality. The learned router's flat segment (blue) is its documented dead band — scores cluster per eval set, and the cascade is what fills it.

| Config | $/query vs always-strong | Quality vs always-strong | Notes |
|---|---|---|---|
| always-weak | 1.4% | 40.9% | |
| random mix (traffic-matched, p=0.85) | 85.6% | 91.0% | the bar to clear |
| router only (at joint α=0.641) | 10.6% | 54.4% | collapses alone — see below |
| router + cascade | 80.3% | 95.0% | 67.6% of requests escalate |
| **full system (cache + router + cascade)** | **70.1%** | **95.0%** | 22.3% hit rate, **0 cache errors** |
| oracle (pair) — upper bound | 59.8% | 103.6% | perfect per-query routing |

Full matrix with p50/p95/p99, traffic shares, and escalation rates: [`results/phase4_ablation.csv`](results/phase4_ablation.csv).

Two readings worth calling out:

- **The layers only work together.** At the deployed joint α = 0.641 the router alone sends just 17.5% of traffic strong and quality collapses to 54.4% — that same α delivers 95.0% in the full system because the verifier escalates the weak tier's failures. The ablation quantifies the dependency instead of asserting it.
- **Measured against the ceiling:** the pair oracle can at best cut cost to 59.8% here, so the full system captures **~74% of the maximum achievable savings** — with a deliberately lightweight router (test AUC 0.572). The remaining gap is router headroom, not cache or cascade slack.

### Tail latency vs quality

![Tail latency vs quality](results/phase4_pareto_latency.png)

The replay backend has no real serving latency, so model time is **simulated** from completion-token counts (`TTFT + tokens/throughput`; weak 150 ms + 80 tok/s, strong 600 ms + 30 tok/s; escalations serialize both stages), while cache hits use *measured* in-process gateway time. The honest finding: the cost-optimal operating point pays for its savings in the tail — 52% of full-system requests escalate serially, putting p95 ~24% *above* always-strong. Latency-lean operating points exist on the same violet frontier (e.g. ~86% quality at less than half of always-strong's p95); choosing one is a dial turn (raise α), not a code change.

### The cache: hit rate is meaningless without a false-positive rate

| Policy | Hit rate | P(incorrect \| hit) | Wrong answers served |
|---|---|---|---|
| static θ=0.90 (GPTCache convention) | 52.4% | **0.539** | 2,059 |
| static θ=0.995 (best static error) | 45.7% | 0.500 | 1,666 |
| **adaptive δ=0.05 (deployed)** | **22.2%** | **0.0000** | **0** |

**No static θ ∈ [0.80, 0.995] gets error below 50% on this workload** — over half of every static configuration's "hits" serve an answer the model would not have given, behind $17.89 of claimed "savings". The reason is structural, not a tuning miss: high-similarity neighbors in a deduplicated benchmark are **template twins** (same MCQ scaffold, different question), so correctness *falls* as similarity rises — the signal a static cache trusts most is where the wrong answers live. Worse, MiniLM's 256-token window collapses 5,959 different grade-school-math problems (shared few-shot prefix) onto one entry at sim ≈ 1.0 with 0% answer equivalence. Per-entry certified gating + the string-equality ramp is what survives this; a global threshold cannot.

### The cache scales safely with redundancy

![Hit rate vs redundancy](results/phase4_redundancy.png)

Sweeping the injected re-ask fraction at pinned δ = 0.05: hit rate scales with the redundancy actually present (7.4% → 22.2% → 32.1%) while **measured error stays 0.0000 at every point**, and the system-invariant number — ~74% of injected re-asks recovered — holds across levels. Hit rate is a property of the traffic; the recovery rate and the held bound are properties of the system. Certification uses an exact one-sided Clopper–Pearson bound (`k=0` errors needs ≥ 59 clean observations at δ = 0.05) — trust is earned discretely, and when nothing certifies, the cache declines to answer rather than silently violating δ.

## Limitations (known and quantified)

- **The router is a weak learner** (test AUC 0.572): a linear probe on 384-d MiniLM embeddings barely predicts "will GPT-4 beat mistral-7b" before generation. The verifier (AUC 0.666) is the real signal — scoring an actual answer beats predicting failure in advance. A stronger backbone (RoBERTa head) is the highest-leverage upgrade.
- **Tail latency is traded for cost** at the deployed operating point (serial escalations); a latency-SLO dual-price policy over the same frontier is the natural next step.
- **Semantic hit rates depend on workload redundancy** — deduplicated benchmark traffic is near-uncacheable (that finding is preserved and quantified), so re-ask redundancy is injected explicitly and reported as a swept variable, never hidden in an average.
- **Latency figures are model-based** (token counts × documented per-tier constants), since the replay backend has no real serving latency; measured in-process gateway overheads (0.7 ms exact hit, ~87 ms semantic hit, ~71–111 ms router/verifier path) are reported separately in `results/phase4_summary.json`.

## Getting started

```bash
# Python 3.13 venv + Redis (sudo service redis-server start)
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/check_env.py

# run the gateway (replay backend — no API keys needed; dashboard at /dashboard)
.venv/bin/python run_gateway.py

# talk to it like OpenAI
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "gpt-4", "messages": [{"role": "user", "content": "..."}]}'

# run the tests
.venv/bin/python -m pytest        # 56 tests
```

Reproduce the figures end-to-end (RouterBench downloads automatically, ~100 MB; drives take tens of minutes on CPU):

```bash
.venv/bin/python run_phase0.py                                  # baselines
.venv/bin/python scripts/train_router.py                        # router artifacts
.venv/bin/python scripts/train_verifier.py                      # verifier artifacts
.venv/bin/python scripts/drive_cache_workload.py --fresh --dup-rate 0.3   # calibration workload
.venv/bin/python scripts/calibrate_vcache.py                    # certified thresholds
.venv/bin/python scripts/eval_cache.py                          # cache ablation
.venv/bin/python scripts/sweep_redundancy.py                    # redundancy figure
.venv/bin/python scripts/run_final_benchmarks.py                # final matrix + Pareto figures
```

Every layer is a config switch — the ablations are reproducible by flag: `GATEWAY_CACHE_ENABLED`, `GATEWAY_VCACHE_ENABLED` (adaptive ↔ static θ), `GATEWAY_ROUTER_ENABLED`, `GATEWAY_CASCADE_ENABLED`; operating knobs: `GATEWAY_ROUTER_ALPHA`, `GATEWAY_VERIFIER_TAU`, `GATEWAY_VCACHE_DELTA`.

## Tech stack

FastAPI (async, OpenAI-compatible) · Redis (exact cache + payloads) · FAISS `IndexFlatIP` (exact cosine) · sentence-transformers MiniLM (embeddings) · PyTorch (training only — serving is pure numpy) · pandas/numpy/matplotlib · pytest.

## License

[MIT](LICENSE)

## References

- **FrugalGPT** — Chen, Zaharia, Zou. [arXiv:2305.05176](https://arxiv.org/abs/2305.05176). Cascade + post-query quality scoring.
- **RouteLLM** — LMSYS. [github.com/lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM). MF router over preference data.
- **RouterBench** — withmartian. [arXiv:2403.12031](https://arxiv.org/abs/2403.12031). ~405k precomputed inference outcomes.
- **GPTCache** — Zilliz. [github.com/zilliztech/GPTCache](https://github.com/zilliztech/GPTCache). Reference semantic cache (static threshold).
- **vCache** — Schroeder et al. (UC Berkeley Sky Lab). [arXiv:2502.03771](https://arxiv.org/abs/2502.03771). Verified semantic caching with per-embedding error bounds.
- **RouterWise / OmniRouter** — constrained routing via Lagrangian dual prices (arXiv:2604.10907).
