# Predict first, then run. Nulls included.

> **Write-up of notebooks 01-04, dated 2026-08-24.** It has been corrected since where the
> 2026-09 audit (`docs/defects-from-radar-2026-09-04.md`) found errors. Notebooks 05 and 06
> are noted in the open section. Notebook 07 and the GLiClass arms of notebook 04 are
> covered in `README.md` and `LESSONS.md`, not here. Every number
> below traces to a committed file, named inline. None of it is read off a notebook cell.
> The recomputation source is the per-query score files. Where a widely-taught technique
> failed here, the failure is the content, not an embarrassment to edit out.

## The one-paragraph version

Four notebooks run the standard RAG retrieval playbook on
[NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus): dense baseline, BM25, RRF
fusion, reranking. The corpus ships 323 queries with human relevance labels. **The
prediction and its mechanism are written down before each experiment runs.**

Notebook 01 builds and calibrates the scoring instrument *first*. Every system's
per-query scores are committed to `results/scores/*.json`. The closing ledger
(`LESSONS.md`) recomputes every headline number from those files rather than trusting
the notebook that printed them.

Two of the three celebrated techniques did nothing or worse here. The repo reports that
with the same confidence intervals as the one that worked.

## The scoreboard

From `LESSONS.md`, all deltas vs the dense baseline (MiniLM-L6), paired bootstrap over
323 queries:

| intervention | nDCG@10 | verdict |
|---|---|---|
| dense baseline (nb 02) | 0.3167 | the bar: per-query scores committed so later systems can be *paired* against it |
| BM25 (nb 03) | 0.2678 (−0.049, p ≈ 0) | **loses everywhere**: "lexical is strong on domain terminology" did not survive contact |
| RRF fusion (nb 03) | 0.3093 (every CI straddles zero) | **null**: fusion only beat its *weaker* parent, the trivial direction |
| LLM-judge rerank (nb 04) | **0.4052** (+0.0885, CI +0.071 – +0.106) | the only nb 01–04 intervention that beat the baseline |
| zerank-1-small, 1.7B (nb 04) | 0.3881 (+0.0714) | ~80% of the LLM's lift with no per-query API cost (runs locally on a laptop; tens of seconds per query) |
| UIBK-Embedding-v1, first stage alone (`ragexp run uibk-first-stage`, 2026-11-07) | **0.3894** (+0.0727, CI +0.054 – +0.092) | **ties zerank** (+0.0013, CI −0.017 – +0.020) with no reranker; no difference shown vs the LLM judge (−0.0158, CI −0.036 – +0.004); recall@50 0.2508 → 0.2976 (+0.047, CI +0.029 – +0.065), the metric no reranker here could move |
| Haiku-written query passage, HyDE form (`ragexp run dense-hyde`, lane `query-rewrite`, 2026-11-17) | **0.3609** (+0.0442, CI +0.030 – +0.058) | the first query-side change to beat dense, against a predicted null: one passage per query, averaged with the query vector, $0.11 for 323 calls; recall@50 +0.027, recall@300 +0.054; still under the LLM judge (−0.044, CI −0.062 – −0.027). The Query2doc form (`q [SEP] p`) gives 0.3521 (+0.0354, CI +0.016 – +0.055) |

The UIBK row was added on 2026-11-07, after this write-up, from a committed prediction
(`predictions/uibk-first-stage.md`). What it does not claim: the predicted recall@50 range
(0.30 to 0.34) missed by 0.0024; the LLM-judge gap is not shown to be zero or nonzero; and the
model card says its development decisions were taken on BEIR, NFCorpus included, so 0.3894 is
not a held-out number. Re-derive it with `ragexp check uibk-first-stage` in the `uibk` venv
(pyproject extra), about 13 minutes on two CPU threads.

The query-rewrite row was added on 2026-11-17 from a committed prediction (`predictions/query-rewrite.md`),
which leaned null and was refused. What it does not claim: NFCorpus queries are NutritionFacts page titles and its
labels are the studies those pages cite, so a model that has read the pages may be recalling the source rather than
rewriting the query. That is untested, and 0.3609 is not a held-out number. Re-derive with `ragexp check query-rewrite-hyde`
(no model call: the passages are committed and pinned by sha256).

## Five receipts

### 1. The ruler was calibrated before anything was measured

Notebook 01 builds the instrument and demonstrates two ways it can lie, on purpose.

Scoring undefined queries as `0.0` instead of dropping them understated a demo mean by
~40%. Undefined is `None`, never zero.

On the same data with a true Δ of +0.03, the **paired** bootstrap says p ≈ 0 while the
independent-bootstrap CIs overlap. The choice of statistical test changes the verdict.
The repo therefore standardizes on paired before any system comparison happens, and
every later claim inherits that calibration.

### 2. A prediction that held to the last bit

Notebook 04's pre-registered prediction: *nDCG rises, recall@50 does not move*. A
reranker permutes a fixed 50-doc pool, so it cannot change what's in the pool.

The result: nDCG moved (+0.0885, p ≈ 0) and recall@50 stayed **bit-for-bit identical at
0.2508 across all three systems**, per-query max |Δ| exactly 0.0. The invariant is now
the repo's built-in bug detector. If that metric ever moves under a reranker, something
is broken rather than improved.

### 3. The perfect score containing zero information

Scoring the LLM-reranked ranking against the *LLM judge's own* relevance grades yields
**nDCG@10 = 1.0000** (a mean over 317 of the 323 queries: 6 got all-zero judge grades and score as undefined). Against the human labels, the same ranking scores 0.4052.

Both numbers sit side by side in `LESSONS.md`, because the pair is the lesson. When the
labeler and the reranker share a model, the metric measures self-agreement, not quality.
Anchor evaluation in a measurement the evaluated system cannot influence.

### 4. Folklore, tested: "RRF helps on BEIR-type data" — not here

The notebook 03 prediction was registered as **genuinely unsure**, with the mechanism
arguments for both directions written down. BM25 should like bio-medical terminology.
The source system this repo generalizes had seen RRF *hurt*.

The run resolved it. BM25 loses to dense on every metric (recall@50 −0.072, p ≈ 0).
The loss is not uniform. On the 103 single-term queries BM25 ties dense (+0.0008
nDCG@10, p = 0.95); on the 96 queries of five or more words it loses by 0.104. That
split was run afterwards, so it is exploratory. RRF hands back roughly the stronger
parent, a null on all three metrics.

Both verdicts are with an untuned BM25 (library defaults, no stemming). The README's note on
RRF says what a tuned one changed on two other corpora.

A secondary measurement made the fusion-depth choice empirical rather than
conventional.

- depth=1000 is indistinguishable from full rankings.
- depth=100 measurably clips recall@50 (−0.007, p = 0.03).

### 5. The 50-doc rerank pool is not where first-stage recall stops

Every reranker in notebook 04 sorts the top 50 dense docs. Recall@50 is 0.2508: the average query
gets a quarter of its judged-relevant docs into that pool. The prediction, committed before the
run (`predictions/pool-depth-*.md`, origin [arXiv 2610.24478](https://arxiv.org/abs/2610.24478)),
was that NFCorpus does not saturate by top-300.

- Dense: recall@300 is 0.4242. That is +0.1734 over recall@50, 95% CI [+0.1553, +0.1929],
  n = 323 paired queries. The kill line was a CI upper bound below 0.05, so it did not fire.
- BM25: +0.1160 over the same depth range, and lowest at every depth.
- RRF: refused. It was predicted to pull ahead of dense past rank 50. It trails dense at @100
  and @200 (CIs exclude 0) and ties it at @300.
- UIBK-Embedding-v1 (`predictions/pool-depth-uibk.md`): recall@300 is 0.4791, +0.1815 over its own
  recall@50, CI [+0.1619, +0.2023]. Its lead over dense does not shrink with depth, which was
  predicted and refused: +0.0468 at @50, +0.0549 at @300, CI [+0.0297, +0.0797], excluding 0 at
  every depth. A deeper rerank pool should come from uibk, not dense.

The rise is not an artefact of queries with more than 50 relevant docs. Dense gains +0.1745 on the
262 queries with 50 or fewer and +0.1689 on the other 61 (post-hoc split,
`python experiments/pool_depth_qrels.py`).

What this does not show: that nDCG@10 rises with a deeper pool. Recall bounds what a reranker can
see, not where it ranks it. A 300-doc rerank is the run this opens. It has not been run.


## What is honestly open

- **Notebooks 05 and 06 have run.** In notebook 05, pooling beat title-only (nDCG@10
  +0.0255, p=0.0002) but nulled against title+text over 323 queries. The adapter nulled
  on 107 held-out queries (nDCG@10 -0.0063, p=0.28). In notebook 06, on MSLR-WEB10K
  Fold 1, LambdaMART beat the best single feature: 0.327 to 0.492, +0.165,
  CI [+0.155, +0.175], over 1,928 defined test queries. Two things stay open there. MSLR
  has no text to relabel, so the LLM-label question is untested. The run covers one fold
  with fixed settings.
- **One corpus, one embedder.** Every verdict above is a fact about NFCorpus × MiniLM-L6
  with human qrels. The README says explicitly that the source production system's
  results did *not* transfer wholesale, and that the difference is the lesson. No claim
  here should be quoted without that scope.
- **The LLM judge's gain costs per-query inference.** The ledger prices the trade: the
  1.7B cross-encoder keeps ~80% of the lift with no API cost (local inference, tens of seconds per query).

## Why this transfers

Nothing above depends on NFCorpus. The portable part is the order of operations.

- Calibrate the ruler before measuring.
- Write the prediction and its mechanism before the run.
- Commit per-query scores so comparisons can be paired.
- Pick one metric the intervention *cannot* legitimately move, and treat any movement
  in it as a bug report.
- Never score a system against labels it produced.

The notebooks show that this ordering is cheap: four experiments, one laptop, and the
nulls reported alongside the win.

---

*Numbers: `LESSONS.md` (recomputed from `results/scores/*.json`). Method and scope:
`README.md`. Per-experiment detail: `notebooks/01–04`.*
