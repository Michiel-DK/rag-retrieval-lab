# rag-retrieval-lab

![python](https://img.shields.io/badge/python-3.12-3f5f7f)
![dataset](https://img.shields.io/badge/dataset-NFCorpus%20(BEIR)%2C%20323%20queries-3f5f7f)
![notebooks](https://img.shields.io/badge/notebooks-7%20of%207%20run-8a97a6)
![tests](https://github.com/Michiel-DK/rag-retrieval-lab/actions/workflows/tests.yml/badge.svg)

**Retrieval methods, explained by running them: predictions written down first.**
**The write-up of notebooks 01 to 04, with receipts, plus the rows added in November 2026: [`SHOWCASE.md`](SHOWCASE.md).**

Every RAG tutorial shows you hybrid search, RRF fusion, and an LLM reranker, then tells
you they help. This repo runs each one on a real benchmark and reports what actually
moved, including when the answer is "nothing".

Built from experiments originally run on a production investor-matching system, re-run
here on [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) so you can execute
every claim yourself.

![nDCG@10 per method with 95% bootstrap CI](docs/img/ndcg10-by-method.png)

## Results

Recomputed from the committed per-query score files (`results/scores/*.json`, 323
queries, human qrels) by `experiments/make_readme_chart.py`; the same numbers are in
[`LESSONS.md`](LESSONS.md). Deltas are paired bootstrap against the dense baseline,
10,000 resamples, 95% CI.

| method | nDCG@10 | Δ vs dense (95% CI) | recall@10 | recall@50 |
|---|---|---|---|---|
| dense (MiniLM-L6, title+text) | 0.3167 | baseline | 0.1550 | 0.2508 |
| BM25 (untuned, see note) | 0.2678 | −0.049 (−0.072 to −0.027), p ≈ 0 | 0.1241 | 0.1792 |
| RRF (dense + BM25) | 0.3093 | −0.007 (−0.024 to +0.009), null | 0.1477 | 0.2521 |
| GLiClass v3 rerank of the dense top-50 | 0.2781 | −0.039 (−0.060 to −0.018), p < 0.001 | 0.1245 | 0.2508 |
| GLiClass v4 rerank of the dense top-50 | 0.3218 | +0.005 (−0.015 to +0.025), null | 0.1529 | 0.2508 |
| zerank-1-small rerank of the dense top-50 | 0.3881 | +0.071 (+0.055 to +0.089), p ≈ 0 | 0.1819 | 0.2508 |
| LLM-judge rerank of the dense top-50 | **0.4052** | +0.089 (+0.071 to +0.106), p ≈ 0 | 0.1865 | 0.2508 |
| HyDE: one Haiku-written passage per query, averaged with the query vector (November run) | 0.3609 | +0.044 (+0.030 to +0.058), p ≈ 0 | 0.1747 | 0.2777 |
| UIBK-Embedding-v1 as the first stage alone, no reranker (November run) | 0.3894 | +0.073 (+0.054 to +0.092), p ≈ 0 | 0.1859 | 0.2976 |

Note on BM25: the index is built with `.lower().split()`, no stemming, no stopword
list and no punctuation stripping (`ragexp/retrieve.py`). Over the 323 test queries,
73 of the 1,064 query tokens start or end with a non-alphanumeric character, such as
`cancer?`. A token like that matches only an identically punctuated document token.
The 0.2678 is a ceiling for that preprocessing, not a
verdict on BM25.

Note on RRF: it is fused with this same BM25, so its null is a null with an untuned BM25,
not a verdict on fusion. No tuned-BM25 run exists on NFCorpus yet. A published run with the
same dense model and a stemmed BM25 reports the opposite sign at recall@100 (`LITERATURE.md`,
Bruch et al. row). The sibling lab [rag-transfer-lab-public](https://github.com/Michiel-DK/rag-transfer-lab-public) measured the difference on
two other corpora. On FiQA, RRF lost to dense with the untuned BM25 (Δ nDCG@10 −0.0800,
CI [−0.1034, −0.0572]) and tied it with a stemmed one (−0.0015, CI [−0.0207, +0.0173]). On
WixQA, RRF with a Lucene-style BM25 beat dense (+0.0512, CI [+0.0075, +0.0957]). Those rows
are in its `LESSONS.md` (`fiqa-baselines`, `fiqa-stemmed-bm25`, `wixqa-hybrid-lucene`).

Note on recall@50: the rerankers permute the dense top-50, so their
recall@50 is identical to dense by construction; recall@10 moves because the reranker
changes which of those 50 reach the top-10.

Note on the last two rows: they were run in November 2026 with `ragexp run`, each from a
committed prediction, and they are not rerankers. They change what the first stage retrieves,
so their recall@50 moves. Neither is a held-out number. The UIBK model card says its
development decisions were taken on BEIR, NFCorpus included. For HyDE, NFCorpus queries are
NutritionFacts page titles and the labels are the studies those pages cite, so the model may
be recalling the source; that is untested. See "Runs after the notebooks" below.

---

## The rule: predict first, then run

Every notebook **states its prediction and the mechanism behind it before running the
experiment**. Then it runs and reports what happened, including when the prediction was
wrong. That is the whole method. A prediction written down afterwards is a story rather
than a prediction. Since November 2026, `ragexp run` refuses to write a result until its
prediction is committed (see "The `ragexp` command").

This matters because the source system's results **do not automatically transfer**. It
ran on 1,147 investor profiles with a specific lexical field; NFCorpus is bio-medical
abstracts. Some mechanisms carry over, some don't, and the difference is the lesson.

- **A mechanism that should transfer.** If your query and your document are embedded by
  the *same model*, they already live in the same space. An adapter exists to fix
  cross-space misalignment. There isn't any here, so training one can't help. That
  argument doesn't mention the corpus, so it should hold. (Notebook 05, prediction:
  null.) The source system had already measured this null: its trained adapter did
  not beat a mean-pool blend. So notebook 05 tests whether a known null replicates;
  it is not an independent bet. Its pooling arm reuses that system's blend (¼ title,
  ¾ pooled body) unchanged, with no tuning for NFCorpus.
- **A result that probably won't transfer.** RRF fusion did not help on the source
  system. (Notebook 03's registered text calls that result both "hurt recall" and a
  "null". The system is private, so this repo holds no number for it.) But BM25 is
  strong on domain-specific terminology, which is exactly what
  NFCorpus is made of. RRF is also widely reported to help on BEIR-type data. The
  original null may have been a fact about that corpus, not about RRF. (Notebook 03,
  prediction: genuinely unsure, and that's the honest answer) What the run could settle
  is narrower: it fused with an untuned BM25, so its answer holds for that BM25 only
  (note on RRF under the Results table).

All seven notebooks have run, and the predictions for notebooks 03 to 07 have all
**resolved**. The notebooks carry the numbers and the readings.

## The dataset

**NFCorpus** is BEIR's bio-medical retrieval set, chosen deliberately:

| property | value | why it matters |
|---|---|---|
| corpus | 3,633 docs | embeds in <1 min on a laptop; every notebook re-runs from scratch |
| queries | 323 (judged) | enough for a paired bootstrap to say something |
| judgments | 12,334 (~38/query) | densely judged; you can tell "not retrieved" from "not judged" |
| grades | 1 and 2 (+ implicit 0) | **graded, not binary**: nDCG and learning-to-rank need this |
| doc structure | `title` + `text` | lets notebook 05 ask summary-vs-body, the real RAG question |

Most BEIR sets are binary. SciFact ships 339 judgments *all scored 1*. nDCG still
computes with binary gains, but with so few relevant documents per query it behaves
close to a reciprocal-rank measure, and graded LTR is not possible. Picking the dataset
is part of the method, so it gets a table.

## Notebooks

Each one: a concept, a **prediction with a mechanism**, an experiment, and whatever
actually happened. In order.

| # | Notebook | Concept | Prediction (as pre-registered) | Outcome |
|---|---|---|---|---|
| 01 | `the-ruler` | recall@k, nDCG@k, paired bootstrap | *No prediction; this builds the instrument.* Shows why undefined must be `None` not `0.0`, and why two overlapping CIs don't mean "no difference" | ✅ run; both demos land (zero-poisoning understates 40%; paired p≈0 where independent CIs overlap) |
| 02 | `dense-baseline` | embed, rank by cosine | *No prediction; this is the bar.* | ✅ run; nDCG@10 0.317; per-query scores committed |
| 03 | `lexical-and-fusion` | BM25, Reciprocal Rank Fusion | **Unsure.** Hurt on the source system; BM25 should be strong on bio-medical terminology, so it may help here. Genuinely open | **Resolved, with an untuned BM25:** BM25 loses to dense everywhere (BM25 here is `.lower().split()`, no stemming or stopwords, no punctuation stripping, so this is a preprocessing ceiling, not a verdict on BM25); **RRF nulls vs dense** with that same BM25. Here fusion only beats the weaker parent. A tuned BM25 is not tested on NFCorpus; on FiQA and WixQA it changed the fusion verdict (note on RRF under the Results table) |
| 04 | `reranking` | LLM reranker, off-the-shelf reranker | **nDCG rises, recall@50 doesn't move.** Reranking permutes a fixed 50-doc pool, so it cannot change which docs are in the pool. recall@10 can move, because reranking changes which pool docs reach the top-10. Pre-registered 2026-07-21 (`6608a3a`) as "recall@k does not move"; narrowed to recall@50 on 2026-09-02 (`765595a`) after recall@10 had moved. That narrowing is a post-hoc correction, not part of the pre-registration | **Held, both halves:** nDCG@10 0.317→0.405 (LLM, p≈0) / 0.388 (zerank); recall@50 frozen bit-for-bit at 0.2508; recall@10 moved +0.032 (LLM) / +0.027 (zerank). Bonus: judge grading its own homework scores a meaningless 1.0. Third arm (GLiClass, pre-registered 2026-10-29): **half failed**, 0.278, below dense (−0.039, CI below 0). Fourth arm (GLiClass v4-edge, pre-registered 2026-10-29): **half failed**, 0.322, level with dense (+0.005, CI [−0.015, +0.025]), below zerank |
| 05 | `pooling-vs-summary` | title-embed vs chunk-pooling; trained adapter | **Pooling helps** (the body carries signal the title doesn't). **Adapter nulls**: same encoder, nothing to align | **Split:** pooling helps held against title-only: chunk-pool nDCG@10 +0.0255 (p=0.0002). It nulled against `dense` (title+text) on all three metrics over 323 queries. Adapter nulls held on the 107 held-out queries: nDCG@10 -0.0063 (p=0.28), though recall@50 -0.0245 (p=0.0112) is a significant loss |
| 06 | `learning-to-rank` | XGBoost / LambdaMART on MSLR-WEB10K | **LambdaMART beats the best single feature** on Fold 1 test nDCG@10 (paired-bootstrap CI excludes 0). Refined on 2026-10-29, before running, from the first wording "LambdaMART wins", which named no baseline. A published null exists ([Elsevier](https://github.com/elsevierlabs-os/build-ltr-models-using-llm)) but it used LLM-generated labels; MSLR has no text to relabel, so that question stays a caveat | **Held:** test nDCG@10 0.327 (best feature, picked on vali) → 0.492 (LambdaMART), +0.165, CI [+0.155, +0.175], p ≈ 0, 1,928 defined test queries. One fold, fixed settings |
| 07 | `contextual-retrieval` | chunk text: plain vs title-prefixed vs LLM context line (Claude Haiku) | **The LLM context line beats plain chunks, but not the title.** Arm 3 vs arm 1 paired nDCG@10 CI above 0; arm 3 vs arm 2 CI includes 0. Pre-registered 2026-10-29, before any context line was written | **Failed, first half:** arm 3 (Haiku context) vs arm 1 (plain) nDCG@10 +0.0051, CI [−0.0011, +0.0117], p = 0.11. Second half held: vs arm 2 (title) +0.0025, CI includes 0. Every chunk arm ties title+text dense (0.3167): 0.3140 / 0.3166 / 0.3191. Chunk-level follow-up (pre-registered): **held**, context beats plain chunks when each chunk is ranked alone (+0.0238), and the title prefix matches it |

### The thread running through all of them

**Notebook 04 is the spine.** Suppose an LLM writes your relevance labels, an LLM
reranks your results, and the score goes up. Did the system improve, or did the judge
agree with itself?

A better prompt does not answer that. A measurement the optimizer *cannot* game
does. Reranking only reorders a fixed candidate pool, so it cannot change which
documents are in the pool. **recall at the pool depth (recall@50 here) is therefore
immune to reranker self-agreement.** recall@10 is not: reranking changes which pool
docs reach the top-10, and it did move (+0.032 for the LLM judge). Any movement in
recall@50 has to come from somewhere real, or from a bug.

Find a measurement the thing being tested can't influence. That idea is the whole repo,
and it generalises well past retrieval.

## Setup

```bash
pyenv virtualenv 3.12.9 rag-retrieval-lab && pyenv local rag-retrieval-lab
pip install -r requirements.txt   # = pip install -e ".[gliclass,notebooks,dev]"; core only: pip install -e .
python -c "from ragexp.data import load_nfcorpus; print(load_nfcorpus().summary())"
# NFCorpus: 3633 docs, 323 queries, 12334 judgments (38.2/query), grade distribution {1: 11758, 2: 576}
```

`pyproject.toml` caps torch below 2.15. On macOS 14, torch 2.15.0 aborts when
a model encodes on the Apple GPU (MPS); 2.14.1 passes the full test suite there. Linux is not
affected, so the cap can go once a later torch passes on macOS 14.

Notebook 06 needs MSLR-WEB10K, which you download by hand from Microsoft Research's MSLR
page. Its licence does not allow redistribution, so it is not in this repo. The notebook
reads Fold 1 from `~/data/mslr-web10k/extracted/Fold1`, or from the path in the
`MSLR_FOLD` environment variable.

No notebook needs an API key. Notebook 04's LLM judge ran through headless Claude Code
(`claude -p`, subscription login, see `ragexp/rerank.py`), and its grades are committed to
`results/rerank/`, so everything downstream reproduces without re-running it.

Provenance of the judge row: the grades were committed on 2026-08-15 and came through the
CLI's `opus` alias (Claude Opus; the exact model version behind the alias was not
recorded). The 0.4052 figure reproduces from the committed grades; the grades themselves
cannot be regenerated against the same model, since the alias moves. The zerank row can
be re-run locally against the named checkpoint `zeroentropy/zerank-1-small` (not
revision-pinned).

## The `ragexp` command

`pip install -e .` puts a `ragexp` command on your path (also `python -m ragexp`). It has
three subcommands. Two of them read only the committed files.

```bash
ragexp diff dense rerank_llm        # paired bootstrap between two committed score files
# ndcg@10  dense -> rerank_llm   n=323 paired queries
#   delta (b - a)            +0.0885   95% CI [+0.0715, +0.1057]   p=0.0000
ragexp check --all                  # recompute every registered method, compare with results/
# OK  bm25  323 queries identical
ragexp run rrf --name rrf_depth100 --param depth=100   # a new run: needs a committed prediction
```

`diff` needs no corpus. It bootstraps in corpus query order, kept in `results/query_order.json`,
so its CIs match the published ones.

`check` exits 1 if any per-query value moved: recall@k must match exactly, nDCG@k within 1e-12.
A file written by `run` is rebuilt from its manifest, a notebook-era file from the registered
method of the same name (`bm25`, `dense`, `rrf` so far).

`check --all` also covers every run that has a manifest. Two of them, `uibk-first-stage` and
`pool-depth-uibk`, need the `uibk` extra (`pip install -e '.[uibk]'`, in its own venv: pylate
pins an older torch). This is read from the code, not re-run for this note: without pylate the
method stops with "uibk-first-stage needs pylate", so in the default install check the other
runs by name.

`run` enforces the rule above. Writing into `results/` needs `predictions/<name>.md`, with a
`## Prediction` and a `## Mechanism` section, committed before the run (format in
`predictions/README.md`). It refuses an existing scores file, since committed results are never
regenerated. Each run also writes `results/manifests/<name>.json`: method, parameters, repo
commit, prediction commit, package versions and the scores file's sha256.

Want to try something without that ceremony? Point `RAGEXP_RESULTS` at a scratch folder. The run
is then exploratory: no gate, and the output says it is not evidence.

To add a method, give it a `name`, `params()` and `rank(corpus)` as a dataclass in
`ragexp/methods.py` and register it in `REGISTRY`. It holds eight today: `bm25`, `dense`, `rrf`,
`uibk-first-stage`, and four that exist only as named runs (`gated-rerank`, `dense-prf`,
`dense-hyde`, `dense-q2d`). The notebook rerankers, chunking and LTR are not ported
yet. Their inputs include LLM sweeps that are committed and not re-run.

## Layout

```
ragexp/          the library: importable, unit-testable, no notebook magic
  metrics.py     recall@k, nDCG@k, paired bootstrap        [done]
  data.py        NFCorpus loader                            [done]
  embed.py       sentence-transformers wrapper              [done]
  retrieve.py    dense / bm25 / rrf / pooling               [done]
  runs.py        per-query scoring + committed score files  [done]
  rerank.py      LLM judge, zerank, GLiClass rerankers      [done]
  adapter.py     linear query adapter (InfoNCE), nb 05      [done]
  ltr.py         LETOR loading + LambdaMART helpers, nb 06  [done]
  contextualize.py  LLM context lines for chunks, nb 07     [done]
  paths.py       where results/ and predictions/ resolve
  methods.py     Method protocol + registry (bm25, dense, rrf, uibk-first-stage;
                 run-only: gated-rerank, dense-prf, dense-hyde, dense-q2d)
  gate.py        per-query rerank gate (the rerank-gate-oracle runs)
  rewrite.py     one model-written passage per query (the query-rewrite runs)
  compare.py / check.py / runner.py / predictions.py / manifest.py
                 the `ragexp diff | check | run` command (cli.py)
notebooks/       the teaching layer: narrative, plots, lessons (all seven run)
experiments/     scripts that produce the committed numbers
predictions/     written-first predictions that `ragexp run` requires
results/         committed snapshots (so notebooks don't need to re-run everything)
                 scores/, rerank/, context/, query-rewrite/, manifests/, query_order.json
tests/           pytest suite (200 tests; the CI gate runs the 189 outside test_integration.py;
                 12 carry the integration marker and need local HF caches)
LESSONS.md       every experiment: what / number / verdict / lesson  [done]
```

Logic lives in `ragexp/`, not in notebook cells. Notebooks import it. That way the
claims are testable and the notebooks stay readable.

## Status

All seven notebooks have run, with outputs committed, and every pre-registered prediction
has resolved. `LESSONS.md` and its predictions→results table cover all seven. Seven later
experiments (November 2026) are listed under "Runs after the notebooks"; `LESSONS.md` has a row for each.

- 03: with an untuned BM25, BM25 loses to dense and RRF nulls against it.
- 04: both rerankers lift nDCG while recall@50 stays frozen, as it structurally must. The two
  GLiClass arms do not beat dense: v3 is below it, v4 ties it.
- 05: pooling beats title-only but nulls against dense, and the adapter nulls.
- 06: LambdaMART beats the best single feature.
- 07: LLM-written context lines null against plain chunks when chunks are pooled. Ranked chunk
  by chunk, they help, and a free title prefix helps just as much.

Notebook 04's LLM-judge grades, zerank scores and GLiClass scores are committed under
`results/rerank/`, so everything reproduces without an API key or a GPU.

Scope: every NFCorpus verdict is a fact about one small corpus, one small embedder
(MiniLM-L6) and an untuned BM25. Notebook 06 is one MSLR fold with fixed settings.

### Scope of the repo (decided 2 Nov 2026)

One dataset, one question. This repo stays NFCorpus retrieval; no second dataset or second modality
lands in this tree. A new lab case gets its own repo that copies this skeleton (a small package with
data loader and metrics, one `experiments/run_<method>.py` per method, committed `results/*.json`,
predictions registered before a run, unit tests as the CI gate, lane args in `CLAUDE.md`). The first
sibling is `telemetry-anomaly-lab` (ESA-ADB satellite telemetry, not public). The second is
[rag-transfer-lab-public](https://github.com/Michiel-DK/rag-transfer-lab-public): the same methods and the same ruler on FiQA, WixQA and MTRAG, to
see which of the findings here hold on other corpora. Shared
tooling is not extracted until a third lab shows what is actually shared.

### Later arms (pre-registered 2026-10-29, all resolved)

**Notebook 04, third reranker arm: GLiClass. Pre-registered 2026-10-29 (`bdc024b`), run the same day.**
[`knowledgator/GLiClass`](https://github.com/Knowledgator/GLiClass) (Apache-2.0) is a zero-shot
classifier: it scores one text against a list of labels. Its paper claims ~10× a cross-encoder at
comparable quality. Setup, fixed before running: `knowledgator/gliclass-modern-base-v3.0`, one pass
per (query, doc) pair, with the doc as the text (cut to 1,200 chars, zerank's cut) and the query as
the only label. The score is that label's probability. Same 50-doc dense pool, same 323 queries,
`paired_bootstrap` in corpus order. Scores go to `results/rerank/gliclass_scores.json`.
**Prediction: GLiClass beats the dense baseline (paired nDCG@10 CI above 0) but loses to zerank
(paired CI against zerank below 0).** A base-size zero-shot classifier should not match a 1.7B model
trained to rank. Falsified if either CI includes 0 or lies on the other side. Structural check:
recall@50 bit-identical at 0.2508. The one-pass mode behind the speed claim (query as text, the 50
docs as labels) is not tested; wall-clock time is recorded.
**Result: half failed.** GLiClass scored nDCG@10 0.2781, *below* the dense pool it reorders
(−0.0386, CI [−0.0601, −0.0177], p = 0.0004), and below zerank (−0.1100). It is not a broken
harness: a random shuffle of the pools scores 0.114. See the end of notebook 04.

**Notebook 04, fourth reranker arm: GLiClass v4. Pre-registered 2026-10-29, before any NFCorpus pair
was scored.** The literature check after the v3 run (end of notebook 04) found that v3 had no retrieval
training. [`knowledgator/gliclass-v4-edge`](https://huggingface.co/knowledgator/gliclass-v4-edge)
(0.4B, Apache-2.0, released 2026-10-16) is the first public GLiClass whose card shows reranking, with
an instruction prompt. Setup, fixed before running: the same 50-doc dense pools, one pass per
(query, doc) pair, the doc as the text (cut to 1,200 chars, as for zerank and v3), the query as the
only label, the card's prompt `"Does the passage answer the query?"`, threshold 0, ties broken by
dense order. Scores go to `results/rerank/gliclass_v4_scores.json`.
**Prediction: GLiClass v4 beats the dense baseline (paired nDCG@10 CI above 0) but loses to zerank
(paired CI against zerank below 0).** Falsified if either CI includes 0 or lies on the other side.
Reported, not bet on: v4 against v3, recall@10, and recall@50 bit-identical at 0.2508. Known
confound: the checkpoint and the prompt both change from v3, so a win cannot be split between them.
**Result: half failed.** v4 scored nDCG@10 0.3218, level with the dense pool (+0.0050,
CI [−0.0147, +0.0251], p = 0.63), and below zerank (−0.0664, CI [−0.0835, −0.0498]). It beats v3
(+0.0436, reported). recall@50 stayed frozen. 1,917 tied scores fall back to dense order. The sweep
took 31,036 s on a shared laptop CPU. See the end of notebook 04.

**Notebook 07, chunk-level arm. Pre-registered 2026-10-29, before any chunk-level score was
computed.** Notebook 07 pooled chunk vectors into one document vector. The Anthropic post ranks
chunks on their own. Setup, fixed before running: nb 07's chunks (400-char windows, 80 overlap),
encoder and committed Haiku lines, no new LLM calls. Each chunk is its own vector, and a document
scores as its best chunk (max cosine). Arm A: plain chunks. Arm B: Haiku context line, a newline,
the chunk.
**Prediction: in chunk-level retrieval the context line beats plain chunks (B vs A paired nDCG@10
CI above 0).** ConTEB's NanoBEIR null was measured at about one chunk per document; here documents
split into about five, and in max mode chunks after the first carry no title. Falsified if the CI
includes 0 or lies below it. Reported, not bet on: a title-prefix max arm, every max arm against
`dense` and against its pooled nb 07 twin.
**Result: held.** Haiku context against plain chunks, max-scored: nDCG@10 +0.0238, CI [+0.0123,
+0.0358]. The free title prefix gains the same (+0.0245; context against title −0.0006, CI includes 0).
See the end of notebook 07.

### Runs after the notebooks (November 2026)

Seven later experiments, all through `ragexp run`, each from a prediction committed first
(`predictions/`). The full rows, with every refused sub-claim, are in `LESSONS.md`. Deltas are paired bootstrap, 95% CI,
n = 323.

- **`uibk-first-stage` (7 Nov). Held, one range missed.** UIBK-Embedding-v1 as the first stage
  alone, no reranker: nDCG@10 0.3894, +0.0727 vs dense, CI [+0.0541, +0.0921]. It ties the zerank
  rerank (+0.0013, CI [−0.0169, +0.0197]). recall@50 is 0.2976, +0.0468 vs dense, CI [+0.0291,
  +0.0646], which is 0.0024 under the predicted floor of 0.30. Not a held-out number: the model
  card says development decisions were taken on BEIR, NFCorpus included.
- **`pool-depth` (7 Nov). Dense and BM25 held, RRF refused.** Predicted: recall does not saturate
  by top-300. Dense recall@50 0.2508 → recall@300 0.4242, +0.1734, CI [+0.1553, +0.1929]. BM25 is
  lowest at every depth. RRF was predicted to pull ahead of dense past rank 50. With the untuned
  BM25 it trails at @100 (−0.0126, CI [−0.0254, −0.0007]) and @200 (−0.0185, CI [−0.0354, −0.0025])
  and ties at @300 (−0.0033, CI [−0.0185, +0.0116]).
- **`pool-depth-uibk` (7 Nov). Held, one half refused.** recall@300 is 0.4791, +0.1815 over its
  own recall@50, CI [+0.1619, +0.2023]. Its lead over dense was predicted to shrink with depth. It
  did not: +0.0468 at @50, +0.0549 at @300, CI [+0.0297, +0.0797].
- **`rerank-gate-oracle` (9 Nov). Killed.** Can one pre-rerank feature tell where the LLM rerank
  will not help, so that at least 30% of the calls can be skipped? The judge lowers nDCG@10 on 27
  of the 323 queries, so skipping exactly those would gain +0.0065. The gates lose instead, against
  the full rerank: top-1 score −0.0219, CI [−0.0304, −0.0140]; score gap −0.0215, CI [−0.0304,
  −0.0135]. recall@50 stayed at 0.2508 in all six runs.
- **`canary-drift` (10 Nov). Held.** A fresh dense run after the gate code landed reproduces
  `pool-depth-dense`: the two score files are byte-identical (Δ recall@300 +0.0000).
- **`query-prf` (17 Nov). Null held.** The query vector averaged with its top-3 dense hits, then
  one more search: nDCG@10 −0.0048, CI [−0.0162, +0.0067]; recall@50 +0.0144, CI [−0.0021,
  +0.0303]. Only recall@300 moved: +0.0300, CI [+0.0104, +0.0493].
- **`query-rewrite` (17 Nov). Predicted null, refused: both arms help.** One Haiku-written passage
  per query. HyDE (passage vector averaged with the query vector): nDCG@10 0.3609, +0.0442,
  CI [+0.0304, +0.0581]. Query2doc (`query [SEP] passage`): 0.3521, +0.0354, CI [+0.0163, +0.0545].
  HyDE stays under the LLM-judge rerank (−0.0444, CI [−0.0617, −0.0274]). Contamination is
  untested: NFCorpus queries are NutritionFacts page titles and the labels are the studies those
  pages cite. The sibling lab reran HyDE on FiQA, where the labels are answer posts: +0.0351,
  CI [+0.0218, +0.0491] ([rag-transfer-lab-public](https://github.com/Michiel-DK/rag-transfer-lab-public), `LESSONS.md`, row `fiqa-hyde`).

### Next

**A hosted explainer, not built yet.** `SHOWCASE.md` is the write-up of notebooks 01 to 04 plus
the November rows; the sibling repo
[rlvr-lab](https://github.com/Michiel-DK/rlvr-lab) hosts the same kind of page on GitHub
Pages (`testing-the-tests.html`) and links it from its README. The plan is the same here, from
`SHOWCASE.md` plus the GLiClass rows. Nothing is hosted for this repo today.
Quote only numbers scored against the human qrels; never the judge-labelled 1.0000 as a result.
