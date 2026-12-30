# Verification-First Applied AI: Controlled Evaluation of Local Grounded Question Answering and Industrial Surface Defect Inspection

**Author:** Filipe Lyrio  
**Affiliation:** Independent Research & Engineering Portfolio · Prospective M.Sc. Thesis Student (CS / AI / ECE, Winter 2028 — Canada)  
**Code & Artifacts:** [github.com/filipelyrio/GenerativeAI](https://github.com/filipelyrio/GenerativeAI) · [github.com/filipelyrio/industrial-defect-detection](https://github.com/filipelyrio/industrial-defect-detection) · [github.com/filipelyrio/Data_Science](https://github.com/filipelyrio/Data_Science)

---

## Abstract

Applied machine learning systems deployed in high-consequence settings fail most dangerously when evaluation hides upstream bottlenecks behind aggregate headline metrics. This technical report consolidates two reproducible, self-contained **Study / Research Exploration** systems designed to isolate failure modes across two complementary domains: (1) **local retrieval-augmented question answering (RAG) with deterministic citation verification** on SQuAD 2.0, and (2) **leakage-guarded industrial steel surface defect inspection** comparing a PyTorch CNN baseline against Ultralytics YOLO with controlled OpenCV contrast-normalization ablations on NEU-DET. In the RAG pilot, hybrid retrieval (BM25 + BGE-small + Reciprocal Rank Fusion) achieved 100% span recall@3 (span MRR@10 = 0.938; paired paragraph-clustered bootstrap difference vs. BM25 = +0.0097, 95% CI [−0.0202, +0.0402]), yet strict lexical verification rejected 6/6 generated responses because the local 1.5B generator omitted or prefixed citation labels—exposing a stark decoupling between retrieval quality, output formatting, and semantic support. For industrial vision, we formalize a duplicate-guarded (SHA-256 + 64-bit dHash) stratified evaluation protocol separating image-level classification from localized bounding-box detection and isolating OpenCV CLAHE contrast enhancement; full NEU-DET training metrics are left explicitly marked `[TBD after running eval]` until executed on downloaded dataset archives. Together, these studies—alongside a geographic out-of-distribution regression check (+39.2% MAE degradation on held-out spatial cells)—motivate thesis research on verifiable generation and reliability-oriented industrial vision.

---

## 1. Problem Statement & Motivation

In industrial and enterprise AI deployments, aggregate test-set accuracy rarely explains *why* a pipeline fails in production:

1. **Conflated failure points in RAG:** When a grounded question-answering system returns an incorrect or abstained output, standard end-to-end F1 cannot distinguish whether (a) retrieval missed the relevant document, (b) chunking split the answer span out of the top-$k$ evidence window, (c) the generator hallucinated, or (d) a strict parser rejected a factually grounded answer due to formatting drift.
2. **Hidden leakage and preprocessing confounders in industrial computer vision:** Public manufacturing benchmarks frequently contain near-duplicate surface crops (e.g., byte-identical duplicates in NEU-DET) and strong illumination drift. Random image splits silently inflate mAP/accuracy via leakage, while unablated preprocessing hides whether contrast equalization helps low-contrast micro-cracks or merely amplifies metallic background grain.

This report documents two reproducible engineering and experimental frameworks built with deterministic seeds, strict licensing hygiene (no proprietary data, no dataset redistribution), offline unit-test suites, and explicit separation of verified empirical findings from unexecuted benchmarks.

---

## 2. Methodology

### 2.1 Study 1 — Local Hybrid RAG & Citation Verification (`GenerativeAI`)

The QA system operates 100% locally without external API credentials over a deterministic sample of SQuAD 2.0 development paragraphs (seed 42; 160 paragraphs → 276 BGE WordPiece chunks of 128 tokens with 24-token overlap):

- **Hybrid Retrieval:** Lexical scoring (`BM25Okapi`, top-50 positive scores) combined with dense retrieval (`BAAI/bge-small-en-v1.5` via ONNX Runtime CLS embeddings + exact `FAISS IndexFlatIP`) using Reciprocal Rank Fusion:
  $$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{BGE}\}} \frac{1}{60 + \text{rank}_r(d)}$$
- **Bounded Generation & Verification:** `Qwen2.5-1.5B-Instruct` (`Q4_K_M` via `llama.cpp`, greedy decoding, max 32 tokens) generates an answer span with bracketed passage citation (`[n]`). ChatML control tokens are tokenized separately (`special=True`) from untrusted evidence and question text (`special=False`) to prevent control-token injection.
- **Deterministic Verifier & Diagnostics:** A lexical verifier checks citation index validity and word-boundary span containment (allowing trailing punctuation and internal whitespace normalization). On rejection, the control loop classifies the cause (`abstained`, `missing_citation`, `leading_citation`, `invalid_citation_index`, `malformed_citation`, `unsupported_span`, or `no_evidence`) and, in `full` mode, executes at most one bounded retry over unseen dense passages before abstaining. Two post-hoc recovery policies (`align_uncited` and `allow_leading_citation`) are exposed strictly as **opt-in flags** and remain disabled in all reported pilot benchmarks.

### 2.2 Study 2 — Industrial Steel Surface Defect Inspection (`industrial-defect-detection`)

*Note: PyTorch components in this study are explicitly designated as **Study / Research Exploration**.*

Targeting the six-class **NEU-DET** hot-rolled steel surface benchmark (`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`; 1,800 grayscale 200×200 images with Pascal VOC XML bounding boxes):

1. **Leakage-Free Splitting Protocol:** Prior to stratified 70 / 15 / 15 train/val/test splitting (`seed = 42`), `dataset.py` removes exact SHA-256 byte duplicates and clusters near-duplicates by 64-bit perceptual difference hash (dHash) so visually identical crops cannot cross split boundaries. An automated `verify_no_leakage()` assertion checks zero overlap in sample IDs, SHA-256 digests, and dHash clusters.
2. **Controlled OpenCV Preprocessing Ablation:** Every model is evaluated under two deterministic preprocessing variants on the exact same frozen split: `raw` grayscale versus local Contrast-Limited Adaptive Histogram Equalization (`clahe`, `clipLimit = 2.0`, `tileGridSize = 8×8`), isolating illumination-normalization effects without altering bounding-box geometry.
3. **Baseline CNN vs. Object Detector:**
   - **PyTorch `DefectCNN` Baseline (*Study / Research Exploration*):** Compact 4-block Conv–BatchNorm–ReLU–MaxPool network with global average pooling trained from scratch on image-level primary defect labels (`128×128`, AdamW, cosine decay, best validation macro-F1 checkpoint).
   - **Ultralytics YOLO (`yolo11n`):** Fine-tuned object detector (`320×320`, `deterministic = True`) evaluated via COCO-style `mAP@0.5` and `mAP@0.5:0.95`, per-class precision/recall, and automated localized false-positive / false-negative extraction (`extract_error_cases`, flagging localized class confusions when IoU ≥ 0.50 with mismatched class labels).

---

## 3. Experimental Setup & Reproducibility Controls

| Control | Study 1 (`GenerativeAI`) | Study 2 (`industrial-defect-detection`) |
| :--- | :--- | :--- |
| Dataset & License | SQuAD 2.0 `dev-v2.0.json` (CC BY-SA 4.0) | NEU-DET (non-commercial academic research; not redistributed) |
| Determinism | `seed = 42`, SHA-256 artifact checks, `uv.lock` | `seed = 42`, frozen `manifest.json`, deterministic split & training flags |
| Hardware (Observed Runs) | Shared AMD EPYC 9V74, 2 vCPU quota, 8 GiB RAM, no GPU | Offline synthetic CI verified on Linux x86-64 CPU; full NEU-DET run `[TBD]` |
| Automated Verification | `ruff` (`E,F,I,B,UP`) + 29 `pytest` tests + Docker check | `ruff` (`E,F,I,B,UP`) + 8 `pytest` tests (incl. PyTorch CNN train step) |

---

## 4. Empirical Results & Diagnostic Findings

### 4.1 Study 1 — Retrieval Performance (SQuAD 2.0 Pilot, $n = 100$ queries, 160 paragraphs)

| Retrieval Method | Span Recall@1 | Span Recall@3 | Span MRR@10 | Paragraph Recall@5 | Paragraph MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 | 88% | 97% | 0.929 | 100% | 0.941 |
| BGE-small (Dense / FAISS) | 85% | 99% | 0.921 | 100% | 0.943 |
| **Hybrid (RRF, $k=60$)** | **88%** | **100%** | **0.938** | **100%** | **0.953** |

**Statistical sensitivity check:** Paragraph-level Recall@5 saturated at 100% across all methods, concealing cases where a retrieved chunk belonged to the annotated paragraph without containing the exact annotated answer offsets (e.g., query `5725ca4389a1e219009abeb6`). Using the stricter answer-window metric and 5,000-draw cluster bootstrap resampling over the 79 question-bearing paragraphs, Hybrid outperformed BM25 by **+0.0097 span MRR@10**, with a 95% confidence interval of **[−0.0202, +0.0402]**. Because the interval spans zero, this pilot does not establish a statistically reliable ranking advantage over BM25.

### 4.2 Study 1 — Generation & Verification Ablation ($n = 6$ answerable queries)

| Condition | Answered | Exact Match | Token F1 | Mean Tokens | Latency p50 / p95 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Closed book | 1/6 | 0.000 | 0.037 | 46.0 | 2.7 / 27.3 |
| BM25 | 2/6 | 0.167 | 0.181 | 396.5 | 33.4 / 40.7 |
| Dense (BGE) | 1/6 | 0.000 | 0.013 | 392.7 | 12.0 / 15.9 |
| Hybrid (RRF) | 3/6 | 0.167 | 0.306 | 392.2 | 18.2 / 36.6 |
| Hybrid + strict verifier | 0/6 | 0.000 | 0.000 | 392.2 | 13.6 / 21.1 |
| Verifier + routed dense retry | 0/6 | 0.000 | 0.000 | 811.5 | 18.6 / 34.9 |

**Key diagnostic finding:** In the context-bounded abstention test (6 answerable + 6 unanswerable questions with ground-truth paragraphs provided directly), the strict verifier abstained on 12/12 inputs (coverage = 0.00, precision = 0.50, recall = 1.00, F1 = 0.667). Manual audit of the three nonempty hybrid answers revealed that **all three were supported by the first retrieved window**, yet failed strict verification purely due to output formatting: one omitted the `[n]` tag despite an exact reference match, and two placed `[n]` *before* the answer while the parser required a trailing label. Furthermore, triggering a dense retrieval retry after a formatting failure more than doubled mean token consumption (392.2 → 811.5 tokens) with zero recovery. This directly motivated adding structured rejection diagnostics (`diagnostics`) and an opt-in `allow_leading_citation` policy for controlled follow-up experiments.

### 4.3 Study 2 — Industrial Surface Defect Inspection (NEU-DET Protocol)

Full training and evaluation on downloaded NEU-DET archives have not yet been executed in this CPU-only environment. Per our strict anti-fabrication policy, benchmark entries remain explicit placeholders:

| Model | Preprocessing | Accuracy / Macro-F1 | mAP@0.5 | mAP@0.5:0.95 | Latency p50 / p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| PyTorch `DefectCNN` *(Study)* | `raw` | `[TBD after running eval]` | N/A | N/A | `[TBD after running eval]` |
| PyTorch `DefectCNN` *(Study)* | `clahe` | `[TBD after running eval]` | N/A | N/A | `[TBD after running eval]` |
| Ultralytics `yolo11n` | `raw` | N/A | `[TBD after running eval]` | `[TBD after running eval]` | `[TBD after running eval]` |
| Ultralytics `yolo11n` | `clahe` | N/A | `[TBD after running eval]` | `[TBD after running eval]` | `[TBD after running eval]` |

### 4.4 Supporting Validation & Algorithmic Foundations (`Data_Science`)

- **Geographic Out-of-Distribution Check (California Housing):** Holding out 11 geographic cells ($n = 6{,}230$ test rows) instead of random rows caused Random Forest MAE to rise by **+39.2%** (\$32,719 → \$45,556), illustrating how random splits underestimate deployment error under spatial shift.
- **ML-Oriented Algorithmic Scaling (`notebooks/foundations/`):** On $n = 100{,}000$ scored candidates ($k = 10$, Python 3.12, seed 42), bounded min-heap Top-K (`O(n log k)`) ran in **11.473 ms** versus **75.147 ms** for full sorting (`O(n log n)`), and binary search threshold lookup (`O(log n)`) ran in **10.43 µs** versus **3,483.50 µs** for linear scan (`O(n)`).

---

## 5. Limitations & Threats to Validity

1. **Pilot sample size in Study 1:** Generation ablations used $n = 6$ answerable questions due to CPU-only inference cost (~18s p50 per query); results diagnose failure mechanisms rather than establishing statistically powered model rankings.
2. **Lexical verification is not semantic entailment:** Exact span containment can reject faithful paraphrases (observed on query `57096f37200fba1400367fe9`) and cannot detect when a copied span answers the wrong question.
3. **Small candidate pool ceiling effect:** Sampling 160 paragraphs makes passage retrieval substantially easier than open-domain corpora.
4. **Pending GPU benchmark in Study 2:** While the leakage-free splitter, OpenCV CLAHE pipeline, PyTorch `DefectCNN`, mAP evaluator, and FastAPI service are fully verified by automated offline tests, real NEU-DET metrics and multi-seed variance await execution on downloaded dataset archives.

---

## 6. Future Work (M.Sc. Thesis Directions)

1. **Grammar-constrained decoding vs. post-hoc citation repair:** Compare GBNF-constrained JSON answer+citation decoding against flexible leading/trailing citation parsing on a larger held-out SQuAD 2.0 sample ($n \ge 200$), measuring coverage–precision trade-offs and avoiding wasteful retrieval retries on pure format failures.
2. **Lightweight semantic faithfulness verification:** Pair deterministic span checks with a calibrated cross-encoder NLI verifier and double-blind human annotation to quantify lexical vs. semantic error rates.
3. **Multi-seed industrial defect calibration:** Execute the frozen NEU-DET ablation across three seeds (`42`, `123`, `2026`), report mean ± std for `raw` vs. `clahe`, calibrate operating thresholds for ≥95% industrial defect recall, and benchmark ONNX Runtime edge deployment latency.

---

## References

- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
- Rajpurkar, P., Jia, R., & Liang, P. (2018). Know what you don't know: Unanswerable questions for SQuAD. *ACL*.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*.
- Song, K., & Yan, Y. (2013). A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects. *Applied Surface Science*, 285, 858–864.
- Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged resources to advance general Chinese embedding (BGE). *arXiv:2309.07597*.
