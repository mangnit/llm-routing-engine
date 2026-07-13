# Constrained LLM Routing Engine

A drop-in, OpenAI-compatible gateway that minimizes inference cost subject to a tail-latency SLO and a bounded quality loss. Four off-ramps — exact cache, error-bounded semantic cache, learned predictive router, cascade verifier — ordered cheapest-first, so the frontier model is only ever the last resort.

**Headline (held-out RouterBench workload, 30% redundancy):** the full system serves **95.0% of always-strong quality at 70.1% of its cost**, with **every cache hit certified at δ = 0.05 and zero incorrect hits observed** — where a traffic-matched random mix needs 85.6% of the cost to reach only 91.0% quality. The honest price is the tail: serial escalations put p95 latency ~24% above always-strong at this operating point, so this configuration buys cost, not tail latency (§4).

Built and evaluated entirely offline against **RouterBench** (36,497 prompts × 11 models of pre-recorded outcomes) — zero API spend, every number reproducible from the scripts below.

---

## 1. Problem framing: one constrained optimization

The whole system is a single optimization over a routing policy π:

```
min_π  E_q[ cost_π(q) ]
s.t.   p99(latency_π) ≤ L_SLO
       E_q[ Δquality_π(q) ] ≤ Y
```

Every component is a mechanism for taking probability mass away from the expensive term without violating the constraints: caches shrink `E[cost]` at (certified) zero quality loss, the router allocates queries across tiers *before* generation, and the cascade verifier buys back the router's mistakes at the price of a serial round-trip on escalations. In practice this is solved as a dual-price relaxation (per-model prices, route to maximize utility net of price) — the RouterWise / OmniRouter Lagrangian-dual formulation; here the dual variables surface as three interpretable knobs: the router's cost threshold **α**, the verifier gate **τ**, and the cache error bound **δ**.

## 2. Architecture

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

Decision rules (spec §2):
- **Router** — route to strong iff `P_θ(strong ≻ weak | q) ≥ α`, with `P_θ` a matrix-factorization bilinear head over frozen MiniLM embeddings, collapsed to `σ(v_q·w + b)` for numpy-only serving.
- **Cascade** — an *external* verifier `g(q, a) ∈ [0,1]` (MLP over `[v_q, v_a, v_q⊙v_a, |v_q−v_a|]` — never the weak model's self-assessment) accepts the weak answer iff `g ≥ τ`, else escalates and honestly pays for both calls.
- **Semantic cache** — per-entry admission thresholds learned offline under a user-set error bound: `max hit-rate s.t. P(incorrect hit) ≤ δ` (vCache-style), instead of one global cosine threshold θ.

Route first, cascade only within a tier: cascades add a serial round-trip, so the predictive router keeps them off the TTFT-critical path.

## 3. The Pareto frontier (headline artifact)

![Cost vs quality frontier](results/phase4_pareto_cost.png)

Every configuration is evaluated on the **identical seeded workload**: the held-out test split (7,298 requests, stratified by eval set, seed 42) streamed with 30% Zipf-popular re-asks — re-asks carry jittered sampling params so they dodge the exact cache and land on the semantic layer, exactly the traffic a semantic cache exists to monetize. Swept families (random mix, router α-sweep, cascade (α,τ) front) are computed offline from the same per-query outcomes; the marked points are real end-to-end drives through the gateway.

![Tail latency vs quality](results/phase4_pareto_latency.png)

**Latency is simulated where it must be:** the replay backend answers from recorded outcomes and has no real serving latency, so model time is modeled as `TTFT + completion_tokens / throughput` with fixed per-tier constants (weak: 150 ms + 80 tok/s; strong: 600 ms + 30 tok/s — representative public endpoint numbers), escalations serialize weak + strong, and cache hits use *measured* in-process gateway latency. The measured overhead table in §9 separates what is real from what is modeled.

## 4. Results vs baselines

Held-out workload (7,298 requests, 30% redundancy), deployed operating point (α=0.641, τ=0.427, δ=0.05):

| Config | $/query | vs strong | Quality | % strong-q | p50 / p95 / p99 (s) | Strong traffic | Hit rate | P(err \| hit) | Escalations |
|---|---|---|---|---|---|---|---|---|---|
| always-weak | 0.000047 | 1.4% | 0.3191 | 40.9% | 0.16 / 2.48 / 3.74 | 0% | — | — | — |
| random mix (p=0.85, traffic-matched) | 0.002869 | 85.6% | 0.7104 | 91.0% | 0.63 / 7.77 / 11.60 | 85.1% | — | — | — |
| always-strong | 0.003353 | 100% | 0.7802 | 100% | 0.63 / 8.14 / 11.83 | 100% | — | — | — |
| static θ=0.90 cache (Phase 1) | 0.000895 | 26.7% | 0.5887 | 75.5% | 0.06 / 0.82 / 5.00 | 100% of misses | 52.4% | **0.539** | — |
| cache only (adaptive δ=0.05) | 0.002934 | 87.5% | 0.7802 | **100.0%** | 0.76 / 8.12 / 11.77 | 100% of misses | 22.3% | 0.000 | — |
| router only (at joint α=0.641) | 0.000356 | 10.6% | 0.4244 | 54.4% | 0.27 / 2.58 / 3.81 | 17.5% | — | — | — |
| router + cascade | 0.002692 | 80.3% | 0.7413 | 95.0% | 0.87 / 9.91 / 15.00 | 85.1% | — | — | 67.6% |
| **full system** | **0.002352** | **70.1%** | **0.7413** | **95.0%** | 1.03 / 10.09 / 15.10 | 84.8% of misses | 22.3% | **0.000** | 52.2% |
| oracle (pair) — upper bound | 0.002004 | 59.8% | 0.8085 | 103.6% | 0.63 / 7.30 / 10.87 | 57.1% | — | — | — |

7,298 requests each; driven rows went through the real gateway, baseline/oracle rows are computed offline on the same stream. Escalation cost is honestly double-counted (the discarded weak call is paid for). Two built-in cross-checks pass: the driven router-only point lands **exactly** on the offline α-sweep evaluation (Δquality = 0.00000, Δcost = 0.000% — the stream alignment is airtight), and the full system's semantic error count is 0.

How to read it:

- **The cache's contribution is pure cost removal at held quality.** Full system and router+cascade have *identical* quality (0.7413); the cache removes 10.2 points of cost (80.3% → 70.1%) because its hits are certified duplicates of what the pipeline would have produced anyway.
- **The layers only work together.** "Router only" runs at the *deployed joint* α=0.641, which sends just 17.5% of traffic strong — alone, quality collapses to 54.4%. That same α delivers 95.0% in the full system because the verifier escalates the weak tier's failures (67.6% of requests in router+cascade). The router-only family at its *own* best α lives on the blue curve in the frontier plot (α=0.475: 95.2% quality at 88.2% cost — Phase 2). The joint operating point is a genuinely different policy, not a tuned-down router.
- **The static-θ row is the fake-economics case quantified end-to-end:** it posts the cheapest system cost (26.7%) and the best p50 (0.06 s) — while destroying a quarter of the quality (75.5% vs the adaptive cache's 100.0%), because 53.9% of its hits serve wrong answers. Cheap, fast, and wrong.
- **Measured against the ceiling, not against marketing numbers.** The pair oracle — perfect per-query routing — cuts cost to 59.8% on this workload; the full system's cut to 70.1% captures **~74% of the maximum achievable pair savings** ($0.00100 of $0.00135 per query), and the oracle does it while *raising* quality. The remaining gap is almost entirely router headroom (test AUC 0.572, §7) — not cache or cascade slack.
- **Latency is the honest trade.** At this α, 52.2% of full-system requests pay a serial weak+strong round-trip, pushing p95/p99 past always-strong. The system as configured optimizes cost under a quality floor; a latency-SLO operating point would pick a higher α (fewer escalations) from the same frontier — that dial is the plot's violet curve, not a code change. Medians also reflect the token-count latency model: RouterBench MCQ answers from the strong model are one letter (~0.63 s), while the weak tier's verbose answers stream longer (~1.0 s).

## 5. Cache: hit rate is meaningless without a false-positive rate

The static-threshold semantic cache (GPTCache convention, θ=0.90) posts a *better hit rate* than the adaptive cache — and it is fake:

| Policy | Hit rate | P(incorrect \| hit) | Hits | Wrong answers served |
|---|---|---|---|---|
| static θ=0.90 (Phase 1 baseline) | 52.4% | **0.539** | 3,822 | 2,059 |
| static θ=0.995 (best static error) | 45.7% | 0.500 | 3,335 | 1,666 |
| adaptive δ=0.10 | 22.6% | 0.0012 | 1,645 | 2 |
| **adaptive δ=0.05 (deployed)** | **22.2%** | **0.0000** | 1,620 | **0** |

No static θ ∈ [0.80, 0.995] achieves error below 50% on this workload — over half of every static configuration's "hits" serve an answer the model would not have given, behind $17.89 of claimed "savings" on the test split. The adaptive cache held its certified bound at every δ tested.

### The redundancy sweep: the cache scales safely

![Hit rate vs redundancy](results/phase4_redundancy.png)

| Injected re-ask fraction | Hit rate | Recovered re-asks | P(incorrect \| hit) | Saved |
|---|---|---|---|---|
| 0.1 | 7.4% | 74.3% (542 / 730) | **0.0000** | $1.02 |
| 0.3 | 22.2% | 74.0% (1,620 / 2,189) | **0.0000** | $3.01 |
| 0.5 | 32.1% | 64.2% (2,341 / 3,649) | **0.0000** | $5.11 |

The right way to quote the cache is not "22% hit rate" but **"~74% of injected re-asks recovered at zero measured error, invariant across redundancy levels."** Hit rate is a property of the traffic; the recovery rate and the held bound are properties of the system. Two footnotes on the 0.5 point: Zipf popularity concentrates deep re-asks onto the hottest prompts — including the gsm8k truncation twins the identity check correctly refuses (§7) — which is what pulls recovery from 74% to 64%; and 63 re-asks drew duplicate jittered temperatures and were caught upstream by the exact cache (counting those, 65.9%). Every semantic hit at every rate was a verified duplicate; the dup=0.3 drive byte-reproduces the Phase 3 eval (1,620 hits, 0 errors) — the pipeline is deterministic.

### Why the certification is discrete (and why that's a defense, not a bug)

Admission regions are certified with a one-sided **Clopper–Pearson exact upper bound** on the binomial error rate: a region with `k` errors in `n` observations is admissible only if `BetaInv(0.95; k+1, n−k) ≤ δ` (hand-rolled bisection on the binomial CDF — no scipy). At `k=0` this closes to `1 − 0.05^(1/n)`, so certifying δ=0.05 takes **≥ 59 clean observations** — an explicit, auditable price for trust. Two consequences:

1. **The adaptive curve is a staircase by construction.** Each step is a discrete hypothesis test clearing the CP bar; nearby δ values certify the same regions and coincide. A smooth adaptive curve would mean the system was interpolating trust it hadn't earned.
2. **Refusing to certify is correct behavior.** On this workload the pooled fallback threshold never certifies (the spec's assumption that θ=0.99 is "conservative" is *false* here — see §7), so unmapped entries get `FALLBACK_DISABLED` rather than a silently unsafe constant. The cache that cannot prove itself safe declines to answer.

Where sim = 1.0, cosine cannot adjudicate identity (see Template Twins below), so a **verified-duplicate ramp** settles the claim by string equality against the entry's stored prompt — zero-risk by construction, and the only ramp that certifies at δ=0.05 on this deduplicated benchmark.

## 6. Ablations

The matrix in §4 *is* the ablation study — every layer is a config flag (`GATEWAY_CACHE_ENABLED`, `GATEWAY_VCACHE_ENABLED`, `GATEWAY_ROUTER_ENABLED`, `GATEWAY_CASCADE_ENABLED`), and each row is the same seeded stream through a different flag combination (`results/phase4_ablation.csv`). The decomposition, holding the deployed operating point fixed:

| Turning on… | buys | costs |
|---|---|---|
| adaptive cache (over nothing) | −12.5% cost | 0.0 quality points (hits certified) |
| cascade (over router-only, same α) | +40.6 quality points (54.4% → 95.0% of strong) | 67.6% of requests double-pay a weak call |
| cache (over router+cascade) | −10.2% cost, escalations drop 67.6% → 52.2% | ~87 ms embed+lookup per request |
| static→adaptive threshold | error rate 0.539 → 0.000 | hit rate 52.4% → 22.3% (the fake hits) |

**Static vs adaptive threshold is not two points on one curve — it is two different frontiers.** The static-θ family sweeps a dial that does not order correctness on this workload (correctness *falls* as similarity rises: 5.5% correct at sim ≥ 0.9, 0.6% at ≥ 0.9999), so its entire frontier crawls along a 50–61% error band. The adaptive family holds δ everywhere it operates. Wherever "fewer than half the hits are wrong" matters, the static family is dominated outright — a stronger statement than winning on a shared curve. (Phase 3 curve: `results/phase3_cache_curve.png`.)

## 7. Honest failure cases

**Template Twins.** On natural (non-redundant) RouterBench traffic, 29.3% of requests "hit" at θ=0.90 with **94.5% of hits response-incorrect** — and correctness *decreases* as similarity increases. High-similarity neighbors in a deduplicated benchmark are not paraphrases; they are **template siblings**: same MCQ scaffold, same few-shot preamble, different question. The similarity signal a static cache trusts most is precisely where the wrong answers live.

**The 256-token truncation collapse.** grade-school-math prompts share a 910-char instruction+few-shot prefix at 1,000–1,250 chars total. MiniLM's 256-token window sees mostly the shared prefix, so **5,959 different math problems collapse onto one cache entry at sim ≈ 1.0 with 0% response equivalence**. No global threshold can filter these — they sit at the *top* of the similarity range. This is the strongest argument for per-embedding gating found in the wild, and it also caps the adaptive hit rate: ~570 legitimate gsm re-asks tie with twin embeddings and are (correctly) refused by the identity check.

**Cluster pooling broke out-of-sample.** Pooling sparse entries into k-means neighborhoods certified δ=0.05 in-sample (2.85%) but ran **8.55% on held-out traffic** — cluster-level regions alone were 72% wrong while the entry-level and fallback tiers stayed within bound. Within-cluster exchangeability is the assumption that failed; pooling is now opt-in (`--clusters`), off by default, and preserved as a labeled ablation (`results/phase3_cache_curve_clusters.png`).

**The router is a weak learner.** A linear probe on 384-d MiniLM embeddings predicts "will GPT-4 beat mistral-7b" at test AUC 0.572 — barely better than chance, with scores clustered per eval set (a dead band mid-frontier where one big cluster flips at once). It beats random everywhere (the Phase 0 gate — prompt length couldn't), but the verifier (AUC 0.666) is the real signal: scoring an *actual* answer beats predicting failure in advance, which is why the cascade fills the router's dead band. MCQ answers are single letters after unwrapping, so `g(·)` leans on query difficulty there — the AUC includes that handicap.

**What we'd fix next:** a longer-window embedder (or template-prefix stripping) to un-poison gsm8k-style traffic; vCache's online exploration/re-verification loop (thresholds currently calibrate offline); a stronger router backbone (RoBERTa head) if the extra serving cost earns its keep.

## 8. Decisions & trade-offs

- **MF over RoBERTa; MiniLM-MLP verifier over a DistilBERT judge.** CPU-only 3.7 GB box: both train in minutes, serve as pure numpy, and reuse the embedding the gateway already computes. With two models the bilinear form collapses to one vector at inference; the MF structure is kept at train time for spec fidelity and >2-model extension.
- **FAISS in-process over Redis Stack.** The box's Redis 5.0.7 has no vector modules; `IndexFlatIP` on normalized vectors is *exact* cosine at this scale, and direct index control is what made per-embedding thresholds and the verified-duplicate ramp possible.
- **Replay backend over live APIs.** Misses are answered from RouterBench's recorded responses with recorded costs — zero spend, deterministic, and the shadow-labeling trick (adjudicating every would-be cache hit against ground truth for free) only exists because of it. A live adapter implements a 1-method Protocol.
- **Response equivalence as cache correctness.** A hit is correct iff the cached text equals what the same model would produce for the new query. δ therefore bounds a precise, checkable event — "the cache returned something a fresh call would not have" — not a vibe about similarity.
- **Route first, cascade within the tier.** Cascades add serial latency; the router keeps them off the critical path, and the cascade repairs the router's dead band. The joint (α, τ) optimum differs from the router-only α — calibrated on the validation split only, test split reserved for reported numbers.
- **Honest accounting everywhere.** Escalations pay for both calls (`cost_wasted_usd` is logged); rejected weak answers are never cached; replay stubs are never cached; thresholds calibrate on train+val telemetry only.

## 9. Measured gateway overhead (appendix)

Real in-process numbers on this box (WSL2, CPU-only), from live drives — these are measurements, unlike the modeled serving latency in §3:

| Gateway path (measured) | p50 | p95 |
|---|---|---|
| exact-cache hit (Redis GET) | 0.7 ms | 0.9 ms |
| semantic-cache hit (embed + FAISS + Redis) | 87 ms | 125 ms |
| miss + router (embed + MF dot product) | 71 ms | 146 ms |
| miss + router + verifier (weak answer scored) | 111 ms | 175 ms |
| full-system miss (cache probe + router + verifier + shadow labeling) | 302 ms | 440 ms |

The full-system miss row includes shadow-labeling work (a ground-truth replay lookup per request) that exists only in evaluation mode; the production path is the router/verifier rows. All CPU — a GPU embedder or an embedding-reuse plumbing change (the query is embedded twice: cache probe, then router) would roughly halve the miss overhead.

## 10. Reproducing everything

```bash
# environment: Python 3.13 venv, redis-server running (sudo service redis-server start)
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/check_env.py

# Phase 0 — offline baselines + first Pareto plot
.venv/bin/python run_phase0.py                       # → results/phase0_pareto.png

# Phase 2 — train router + verifier (CPU, minutes; corpus embedding cached)
.venv/bin/python scripts/train_router.py             # → artifacts/router/, results/phase2_router_pareto.png
.venv/bin/python scripts/train_verifier.py           # → artifacts/verifier/, results/phase2_cascade_pareto.png

# Phase 3 — calibration workload, vCache calibration, cache ablation
.venv/bin/python scripts/drive_cache_workload.py --fresh --dup-rate 0.3   # ~50 min
.venv/bin/python scripts/calibrate_vcache.py         # → artifacts/cache_thresholds.json
.venv/bin/python scripts/eval_cache.py               # → results/phase3_cache_curve.png

# Phase 4 — redundancy sweep + final benchmarks (this README's figures)
.venv/bin/python scripts/sweep_redundancy.py         # → results/phase4_redundancy.png
.venv/bin/python scripts/run_final_benchmarks.py     # → results/phase4_pareto_*.png, phase4_ablation.csv

# gateway, live
.venv/bin/python run_gateway.py                      # OpenAI-compatible on :8000, dashboard at /dashboard
pytest                                                # 56 tests

# NOTE (4 GB box): run drives/training unpiped and one at a time — a piped
# `| tail` masks OOM SIGKILLs as exit 0, and two torch processes OOM.
```

Repo layout:

```
routing/     offline: data, metrics/Pareto, MF router, verifier, cascade eval, vCache math, embedding cache
gateway/     online: FastAPI app, exact/semantic caches, router+verifier gates, telemetry, config
scripts/     train/calibrate/drive/evaluate entrypoints (each documents its own usage)
artifacts/   router + verifier weights, calibrated cache thresholds (δ=0.05)
results/     every figure and CSV referenced here, plus raw telemetry JSONL
tests/       56 tests: cache semantics, gate math, CP bound, e2e flows (incl. ablation flags)
```

Ablation switches (env vars): `GATEWAY_CACHE_ENABLED`, `GATEWAY_VCACHE_ENABLED` (static-θ fallback), `GATEWAY_ROUTER_ENABLED`, `GATEWAY_CASCADE_ENABLED`; knobs: `GATEWAY_ROUTER_ALPHA`, `GATEWAY_VERIFIER_TAU`, `GATEWAY_VCACHE_DELTA`.

## References

- **FrugalGPT** — Chen, Zaharia, Zou. arXiv:2305.05176. Cascade + post-query quality scoring.
- **RouteLLM** — LMSYS. github.com/lm-sys/RouteLLM. MF router over preference data, OpenAI-compatible server.
- **RouterBench** — withmartian. arXiv:2403.12031. ~405k precomputed inference outcomes for offline routing eval.
- **GPTCache** — Zilliz. github.com/zilliztech/GPTCache. Reference semantic cache (static threshold).
- **vCache** — Schroeder et al. (UC Berkeley Sky Lab). arXiv:2502.03771. Verified semantic caching; per-embedding thresholds under a user-set error bound.
- **RouterWise** — arXiv:2604.10907. Joint routing + resource allocation under a latency SLO via dual prices.
- **OmniRouter** — constrained multi-LLM routing via Lagrangian dual decomposition.
