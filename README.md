# Big Data & Blockchain in the Public Sector — A BERTopic Systematic Literature Review

This repository contains the **systematic literature review (SLR) pipeline** built for a PhD dissertation on designing a blockchain-based big data value chain system for Iran's public sector. It combines a PRISMA-guided search strategy with **BERTopic** neural topic modeling to map the research landscape across ~29,000 screened academic records spanning four related corpora.

> **Dissertation (Persian):** «طراحی نظام زنجیره کلان‌داده بخش عمومی ایران مبتنی بر فناوری بلاکچین»
> **Working English title:** *Designing an Iranian Public-Sector Big Data Value Chain System Based on Blockchain Technology*
> **Author:** Soheil Paidar

This repo covers only the **SLR / topic-modeling component** of the dissertation (Chapter 3 methodology, Chapter 4 results). The dissertation's parallel qualitative arm — social media/news content analysis and expert interviews — is described in the dissertation text but is not part of this codebase.

---

## Table of Contents

- [Research questions this SLR supports](#research-questions-this-slr-supports)
- [Methodology](#methodology)
- [Corpora](#corpora)
- [Repository structure](#repository-structure)
- [Results summary](#results-summary)
- [Quality validation approach](#quality-validation-approach)
- [Getting started](#getting-started)
- [Data provenance & ethics](#data-provenance--ethics)
- [Citation](#citation)
- [License](#license)

---

## Research questions this SLR supports

The dissertation's central question is: *what is an appropriate blockchain-based architecture for Iran's public-sector big-data value chain that preserves data integrity and citizen privacy?* This SLR feeds two of the dissertation's sub-questions by systematically mapping:

1. What are the established use cases, challenges, and converging technologies for **big data in government / the public sector**?
2. What are the established use cases, challenges, and converging technologies for **blockchain in government / the public sector**?

The resulting thematic taxonomies (Section [Results summary](#results-summary)) were used as an empirical basis for the system design proposed later in the dissertation, alongside qualitative data (social media analysis and expert interviews, not included here).

## Methodology

The pipeline follows PRISMA reporting guidelines combined with a transformer-based topic model, as detailed in the dissertation's methods chapter:

```mermaid
flowchart LR
    A["Boolean search\nIEEE Xplore · ScienceDirect · Scopus"] --> B["Zotero export (CSV)"]
    B --> C["Deduplication\n(DOI match + fuzzy title match)"]
    C --> D["Abstract cleaning\n(copyright/publisher noise, short abstracts)"]
    D --> E["BERTopic\nSentence-Transformer embeddings\n+ UMAP + HDBSCAN + c-TF-IDF"]
    E --> F["Manual qualitative validation\n(representative papers per topic)"]
    F --> G["Thematic labeling\n+ topics-over-time trend analysis"]
```

1. **Systematic search** — Boolean queries (see [`resources_and_results/queries.txt`](resources_and_results/queries.txt)) run against **IEEE Xplore**, **ScienceDirect**, and **Scopus**, chosen for complementary coverage of engineering, public-management, and interdisciplinary literature, following Kitchenham & Charters' guidance on database selection. Journal and conference records from 2015 onward were exported from each database via Zotero.
2. **Deduplication** — [`scripts/duplicate_cleaner/duplicate_remover.py`](scripts/duplicate_cleaner/duplicate_remover.py) removes duplicate records by normalized DOI match and fuzzy title similarity (≥90%, `SequenceMatcher`).
3. **Abstract cleaning** — [`scripts/abstract_cleaning/cleaner.py`](scripts/abstract_cleaning/cleaner.py) strips publisher/copyright boilerplate (©, "All rights reserved", DOIs, publisher names) and normalizes whitespace; records with abstracts under 50 characters are dropped.
4. **Topic modeling** — [`scripts/bert/bertopic_analysis.py`](scripts/bert/bertopic_analysis.py) (generic, corpus-size-adaptive) and [`scripts/bert/bert_bd_g.py`](scripts/bert/bert_bd_g.py) (variant tuned for the big-data/government corpus) run [BERTopic](https://github.com/MaartenGr/BERTopic) (Grootendorst, 2022): Sentence-Transformer embeddings → UMAP dimensionality reduction → HDBSCAN clustering → class-based TF-IDF for topic keywords. Clustering parameters (min topic size, UMAP neighbors/components, vectorizer settings) scale with corpus size — see the `get_adaptive_parameters()` function in each script.
5. **Manual qualitative validation** — for every discovered topic, the top keywords and the five most representative papers were reviewed by the researcher to confirm conceptual coherence before assigning a final thematic label (see `topic_keywords_detailed.txt` per corpus).
6. **Temporal trend analysis** — BERTopic's `topics_over_time` was used to trace how attention to each theme evolved across the publication window.

## Corpora

Four literature corpora were built and modeled. `bd_g` and `bc_g` are the two primary SLRs reported in the dissertation's results chapter; `bd_bc` supports the technology-convergence discussion; `bdvc` was an exploratory pass on a much smaller, harder-to-cluster corpus (see [Results summary](#results-summary)).

| Corpus | Folder | Search focus | Records: IEEE / ScienceDirect / Scopus | Raw total | After dedup | Final corpus (post abstract-filter) |
|---|---|---|---|---|---|---|
| **bd_g** | [`resources_and_results/bd_g`](resources_and_results/bd_g) | Big data × government / public sector / smart city | 1,220 / 831 / 10,533 | 12,584 | 11,353 | 11,329 |
| **bc_g** | [`resources_and_results/bc_g`](resources_and_results/bc_g) | Blockchain (or distributed ledger) × government / smart city | 1,210 / 590 / 5,372 | 7,172 | 5,389 | ~5,389 |
| **bd_bc** | [`resources_and_results/bd_bc`](resources_and_results/bd_bc) | Big data × blockchain convergence | 3,041 / 469 / 4,565 | 8,075 | 6,548 | 6,536 |
| **bdvc** | [`resources_and_results/bdvc`](resources_and_results/bdvc) | Big data value chain / lifecycle | — / — / 1,431 (+858 other) | 2,289 | 2,128 | 2,123 |

Search window: journal + conference records from **2015 to 2025** (the `bd_bc` IEEE query was restricted to journals, 2020–2025). Exact Boolean strings per database are in [`resources_and_results/queries.txt`](resources_and_results/queries.txt).

## Repository structure

```
BERTopic/
├── requirements.txt
├── scripts/
│   ├── duplicate_cleaner/
│   │   └── duplicate_remover.py     # DOI + fuzzy-title deduplication
│   ├── abstract_cleaning/
│   │   └── cleaner.py               # Strips publisher/copyright noise from abstracts
│   └── bert/
│       ├── bertopic_analysis.py     # Generic, corpus-size-adaptive BERTopic pipeline
│       └── bert_bd_g.py             # Variant used for the big-data/government corpus
└── resources_and_results/
    ├── queries.txt                  # Boolean search strings per database, per corpus
    ├── bd_g/                        # Big data × government corpus + results
    ├── bc_g/                        # Blockchain × government corpus + results
    ├── bd_bc/                       # Big data × blockchain convergence corpus + results
    └── bdvc/                        # Big data value chain corpus + results
```

Each corpus folder also contains its own `Archive/` subfolder with earlier parameter-tuning and embedding-model experiments, kept alongside the final results for transparency into how the reported configuration was selected.

Each corpus folder follows the same layout:

```
bd_g/
├── bd_g.csv                    # Raw Zotero export
├── zotero_cleaned.csv          # After deduplication
├── duplicates_found.csv        # Removed records, with reason (DOI / title / both)
├── zotero_cleaned_corpus.csv   # After abstract cleaning — BERTopic input
├── notes.txt                   # Per-database record counts and dedup stats
└── bertopic_results_enhanced_*/
    ├── papers_with_topics.csv           # Full corpus with assigned topic + probability
    ├── topic_summary.csv                # Topic sizes and representative keywords
    ├── topic_keywords_detailed.txt      # Top 30 keywords + top 5 papers per topic
    ├── quality_metrics_comprehensive.txt
    ├── methods_for_dissertation.txt     # Auto-generated methods paragraph
    ├── topic_barchart.html / topic_map.html / topic_hierarchy.html / topic_heatmap.html
    ├── topics_over_time.html / topics_over_time_data.csv
    └── topic_distribution_enhanced.png
```

## Results summary

### bd_g — Big data in the public sector (9 topics, N=11,329)

| # | Theme |
|---|---|
| 0 | Blockchain & cryptography for security, privacy, and data exchange in public-sector big data |
| 1 | Big data in health and welfare service/policy improvement |
| 2 | Big data in public education: strategic tools, performance outcomes, ethical/security considerations |
| 3 | Big data for environmental protection and sustainable urban planning |
| 4 | Big data for urban management via image/video analytics |
| 5 | Big data applications in food safety |
| 6 | Socio-economic big data for post-COVID tourism crisis management |
| 7 | Big data analytics for detecting and preventing financial fraud |
| 8 | IoT-sensor big data for disaster planning, security, and management |

### bc_g — Blockchain in the public sector (9 topics, N=5,389)

| # | Theme |
|---|---|
| 0 | Transparent, sustainable, traceable supply chains via blockchain |
| 1 | Blockchain-based security and trust for IoT in smart cities |
| 2 | Blockchain for safety, security, and privacy in healthcare |
| 3 | Blockchain-based green economy and sustainable development |
| 4 | Digital democracy: e-voting and civic participation via blockchain |
| 5 | Blockchain-based land/property registration and transactions |
| 6 | Blockchain applications in waste management and recycling |
| 7 | Blockchain-based edge computing for smart-city mobile ecosystems |
| 8 | Blockchain for provenance and value creation from media big data |

### bd_bc & bdvc

`bd_bc` (technology-convergence corpus) resolved to 12 topics and was used to enrich the literature-review discussion of big-data/blockchain convergence rather than as a standalone SLR chapter. `bdvc` (big-data value-chain corpus) only resolved to 2 broad topics at N=2,123 — the corpus was too small and thematically narrow for HDBSCAN to separate into fine-grained clusters, so it was treated as an exploratory result (see `archive/Big data Value chain (Failed)/` for an earlier, even less separable run) rather than a reported finding.

Full keyword lists, representative papers, and interactive visualizations for every topic are in each corpus's `bertopic_results*/` folder.

## Quality validation approach

Per the dissertation's validity chapter, each trained model was assessed on six complementary metrics rather than optimized for any single score, since several of them trade off against each other (e.g., diversity vs. within-topic coherence) and some are known to read conservatively for transformer-embedding-based topic models on thematically narrow corpora (Grootendorst, 2022):

| Metric | What it measures | Target |
|---|---|---|
| Topic coherence | Semantic co-occurrence of a topic's top words | > 0.5 |
| Topic diversity | Distinctiveness / non-overlap across topics | > 0.7 |
| Silhouette score | How well-separated document clusters are | > 0.3 |
| Coverage (1 − outlier ratio) | Share of documents assigned to a topic (not `-1`) | > 0.85 |
| Cluster balance (1/(1+CV)) | Evenness of topic sizes | CV < 1.0 |
| Inter-topic distance | Embedding-space separation between topics | > 0.25 |

Quantitative scores were paired with manual qualitative review — reading representative papers per topic — before finalizing thematic labels, following recommended practice for validating topic models (Belford et al., 2018; Vayansky & Kumar, 2020; Mimno et al., 2011).

## Getting started

**Requirements:** Python 3.9+ and the packages in [`requirements.txt`](requirements.txt).

```bash
pip install -r requirements.txt
```

The scripts use hardcoded relative filenames (`INPUT_FILE` / `OUTPUT_FOLDER` constants at the top of each file) matching the layout of each corpus folder. To reproduce a corpus's results, run the pipeline from inside that corpus's folder (or copy/adjust the script's `INPUT_FILE` constant):

```bash
# 1. Deduplicate a raw Zotero export
python scripts/duplicate_cleaner/duplicate_remover.py     # reads <corpus>.csv -> zotero_cleaned.csv

# 2. Clean abstracts (strip publisher/copyright noise)
python scripts/abstract_cleaning/cleaner.py                # reads zotero_cleaned.csv -> zotero_cleaned_corpus.csv

# 3. Run BERTopic
python scripts/bert/bertopic_analysis.py                   # reads zotero_cleaned_corpus.csv -> bertopic_results_enhanced/
```

Model training on the largest corpus (~11,000 abstracts) takes roughly 15–45 minutes on CPU, depending on hardware; GPU acceleration for the Sentence-Transformer embedding step speeds this up considerably.

## Data provenance & ethics

- All records are bibliographic metadata and abstracts exported from IEEE Xplore, ScienceDirect, and Scopus via institutional access through Zotero — no full-text PDFs are stored in this repository.
- No personal data is contained in this repo. The dissertation's separate qualitative arm (Persian-language social media posts and expert interviews) is analyzed and reported in the dissertation text but is out of scope for this codebase.

## Citation

If you reference this work, please cite the dissertation:

```bibtex
@phdthesis{paidar_bigdata_blockchain,
  author = {Paidar, Soheil},
  title  = {Designing an Iranian Public-Sector Big Data Value Chain System Based on Blockchain Technology},
  note   = {Persian title: طراحی نظام زنجیره کلان‌داده بخش عمومی ایران مبتنی بر فناوری بلاکچین},
  year   = {2026},
  school = {<university name>},
  type   = {PhD dissertation}
}
```

*(Fill in the university and finalize the year/advisor fields before publishing — left as placeholders here.)*

Also cite the underlying topic-modeling method:

> Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv preprint arXiv:2203.05794*.

## License

All rights reserved — see [LICENSE](LICENSE). This repository is shared publicly for transparency and academic review of the dissertation's methodology and results; please contact the author before reusing the code or data.
