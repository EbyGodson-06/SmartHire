# SmartHire – Resume-to-Job Matching & Career Guidance Engine

[![Python](https://img.shields.io/badge/Python-3.13.1-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Classical%20Scikit--Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42.0%2B-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-61%20Passed%20(100%25)-brightgreen?style=flat&logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Corpus](https://img.shields.io/badge/Indexed%20Corpus-140%2C225%20Jobs-2563EB?style=flat)](https://github.com/EbyGodson-06/SmartHire)
[![Organization](https://img.shields.io/badge/Organization-Aenexz%20Tech%20Solutions-0F172A?style=flat)](https://github.com/EbyGodson-06/SmartHire)

An industrial-grade Machine Learning system combining supervised classification, high-throughput content-based recommendation, and unsupervised latent semantic modeling to deliver transparent, interpretable candidate-to-job matching, canonical skill-gap diagnostics, and grounded career guidance.

> **Project Type:** Industrial AIML Internship Project
> **Host Organization:** Aenexz Tech Solutions
> **Duration:** 3 Weeks
> **ML Paradigm:** Strictly Classical Machine Learning (No Large Language Models or Cloud Generative AI APIs)
> **Verified Environment:** Python 3.13.1 on Windows / Linux
> **Repository:** [https://github.com/EbyGodson-06/SmartHire.git](https://github.com/EbyGodson-06/SmartHire.git)

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Demo & Visual Walkthrough](#2-demo--visual-walkthrough)
3. [End-to-End System Architecture](#3-end-to-end-system-architecture)
4. [Machine Learning Models & Verified Benchmarks](#4-machine-learning-models--verified-benchmarks)
5. [Datasets, Sources & Reproduction Pipeline](#5-datasets-sources--reproduction-pipeline)
6. [Interactive Streamlit Dashboard (4-Tab Layout)](#6-interactive-streamlit-dashboard-4-tab-layout)
7. [Project Directory Structure](#7-project-directory-structure)
8. [Installation & Execution Guide (Windows PowerShell)](#8-installation--execution-guide-windows-powershell)
9. [Automated Test Suite & Verification](#9-automated-test-suite--verification)
10. [Technical Limitations & Ethical Safeguards](#10-technical-limitations--ethical-safeguards)

---

## 1. Project Overview & Problem Statement

### Problem Statement
Modern job applicants routinely submit resumes to commercial job portals without insight into how automated applicant tracking systems (ATS) categorize their qualifications or which specific technical competencies they lack for target positions. Concurrently, recruitment teams must screen tens of thousands of unstructured listings without verifiable vector similarity or explainable matching metrics.

SmartHire bridges this gap through **deterministic, auditable classical machine learning**:

- **No Hallucinations:** Employs proven mathematical vector models rather than opaque probabilistic generative text.
- **Explainable Decision Boundaries:** Outputs raw signed orthogonal hyperplane margins ($w^T x + b$) and exact cosine similarity scores.
- **Canonical Skill Alignment:** Evaluates candidate profiles against a curated 157-skill taxonomy with bidirectional alias resolution, preventing false rejections and false qualifications.
- **Global Pre-Top-N Candidate Filtering:** Applies location, experience, and similarity constraints across the **entire 140,225-job corpus** before selecting the Top-N recommendations, ensuring zero false-negative exclusions.

### Key Highlights
- **25 Career Categories Classified:** High-precision supervised categorization with `LinearSVC` achieving a Repeated 3-Fold CV Macro F1 of **0.8620 ± 0.0554** and Out-of-Fold Macro F1 of **0.871** (149/166 samples correct).
- **140,225 Job Corpus Indexed:** In-memory compressed sparse TF-IDF matrix ($140,225 \times 10,000$ dimensions, 326 MB) delivering sub-80 ms recommendation queries.
- **157 Canonical Skills Mapped:** Strict word-boundary regex patterns and alias unification (e.g., `NLP` $\leftrightarrow$ `Natural Language Processing`, `K8s` $\leftrightarrow$ `Kubernetes`).
- **Unsupervised Structure Audited:** MiniBatchKMeans ($K=6$) and NMF ($K=6$, Topic Diversity: 0.9889) uncover natural job clusters while transparently documenting web-scraping template artifacts.
- **Production-Ready Dashboard:** High-performance 4-tab Streamlit interface featuring a clean, responsive SaaS aesthetic with `@st.cache_resource` singleton loading.

---

## 2. Demo & Visual Walkthrough

### Analyzed Candidate Results & Recommendations
The primary dashboard view delivers an immediate candidate summary banner, ranked job matches with real-time cosine similarity and skill-overlap metrics, and expandable job cards detailing matching and missing competencies.

![SmartHire Streamlit Dashboard](reports/figures/streamlit_dashboard_analyzed.png)
*Figure 2.1: SmartHire Streamlit dashboard displaying candidate domain classification, KPI banner, pre-filtered recommendations, and skill overlap.*

### Clean Dashboard Landing View
When no document is loaded, SmartHire presents an intuitive intake interface supporting PDF, DOCX, plain text uploads, or direct text pasting, paired with architectural specification cards.

![SmartHire Landing View](reports/figures/streamlit_dashboard_landing.png)
*Figure 2.2: Initial application state with file uploader drop-zone, manual text paste area, and system specifications.*

### Supervised Classification Confusion Matrix (Model A)
Model A (`LinearSVC`) was evaluated using stratified cross-validation across all 25 career domains.

![Model A Confusion Matrix](reports/figures/confusion_matrix_model_a.png)
*Figure 2.3: Out-of-fold normalized confusion matrix for LinearSVC across 25 career categories (Macro F1 = 0.871).*

### Classifier Cross-Validation Benchmark Comparison
Comparison of LinearSVC against balanced Logistic Regression and the Majority-Class baseline across 15 total cross-validation folds.

![Model Comparison](reports/figures/model_comparison_cv.png)
*Figure 2.4: Repeated Stratified 3-Fold CV performance comparison across precision, recall, accuracy, and F1 scores.*

---

## 3. End-to-End System Architecture

```text
               Candidate Resume Input (PDF / DOCX / TXT / Paste)
                                      │
                                      ▼
        ┌───────────────────────────────────────────────────────────┐
        │        Text Extraction & Preprocessing Pipeline          │
        │   • Format parsing: pypdf, python-docx, utf-8 fallback    │
        │   • clean_text(): URL, email & punctuation stripping      │
        │   • Technical preservation: C++, C#, .NET, Node.js, R     │
        │   • Canonical extraction: 157 skills + alias unification  │
        └─────────────┬───────────────────────────────┬─────────────┘
                      │                               │
                      ▼                               ▼
        ┌───────────────────────────┐   ┌───────────────────────────┐
        │  Supervised Domain Model  │   │ Content-Based Recommender │
        │  • LinearSVC (Model A)    │   │  • TF-IDF (10k features)  │
        │  • 25 Career Categories   │   │  • Sparse Cosine Sim      │
        │  • Repeated 3-Fold: 0.8620│   │  • 140,225 Job Postings   │
        │  • Signed Decision Margins│   │  • Pre-Top-N Filtering    │
        └─────────────┬─────────────┘   └─────────────┬─────────────┘
                      │                               │
                      ▼                               ▼
        ┌───────────────────────────┐   ┌───────────────────────────┐
        │ Unsupervised K-Means (K=6)│   │   Unsupervised NMF (K=6)  │
        │  • MiniBatchKMeans        │   │  • Coordinate Descent     │
        │  • Inertia: 130,246.77    │   │  • Topic Diversity: 0.9889│
        │  • Grounded Job Families  │   │  • Raw W Document Loadings│
        │  • Crawler Artifact Audit │   │  • Latent Semantic Profile│
        └─────────────┬─────────────┘   └─────────────┬─────────────┘
                      │                               │
                      └───────────────┬───────────────┘
                                      │
                                      ▼
        ┌───────────────────────────────────────────────────────────┐
        │             Interactive Streamlit Dashboard               │
        │   Tab 1: 🎯 Recommended Jobs & Pre-Filtered Rankings     │
        │   Tab 2: 🔍 Skill-Gap Diagnostics & Actionable Guidance   │
        │   Tab 3: 📊 Career Clusters & NMF Latent Topics           │
        │   Tab 4: 📄 Resume Preview, Counters & Diagnostics        │
        └───────────────────────────────────────────────────────────┘
```

---

## 4. Machine Learning Models & Verified Benchmarks

### Verified Model Performance Summary

| Component | Algorithm / Framework | Configuration / Hyperparameters | Primary Metric | Benchmark Result | Comparative Baseline |
|---|---|---|---|---|---|
| **Domain Classifier** | `LinearSVC` (Model A) | `C=1.0`, `loss='squared_hinge'`, `class_weight='balanced'`, TF-IDF unigram+bigram (5,000 vocab) | Repeated Stratified 3-Fold Macro F1 | **0.8620 ± 0.0554** (Accuracy: 0.8918 ± 0.0388) | Logistic Regression: 0.8521 ± 0.0413<br>Majority Baseline: 0.0058 ± 0.0006 |
| **Domain Classifier (OOF)** | `LinearSVC` (Model A) | Out-of-fold cross-validation on 166 deduplicated samples | Out-of-Fold Macro F1 | **0.8710** (Accuracy: 0.8976, 149/166 correct) | Macro Precision: 0.887<br>Macro Recall: 0.879 |
| **Recommendation Engine** | Sparse TF-IDF Cosine Similarity | Sublinear TF, CSR Matrix ($140,225 \times 10,000$), Euclidean-normalized | Latency / Exact Pre-Filtering | **< 80 ms retrieval** over 140k rows | Exact geometric ranking with corpus-wide pre-filtering |
| **Job Clustering** | `MiniBatchKMeans` | $K=6$, `batch_size=2048`, `max_iter=100`, `n_init=3`, `random_state=42` | Inertia / Sampled Silhouette | **Inertia: 130,246.77**<br>Silhouette: $0.0163 \pm 0.0006$ | Grounded cluster profiling across 140,225 postings |
| **Topic Modeling** | `NMF` (Non-negative Matrix Factorization) | $K=6$, `init='nndsvda'`, `solver='cd'`, `beta_loss='frobenius'`, `max_iter=200` | Topic Diversity (Top-15 terms) | **0.9889** (89 distinct terms out of 90) | Frobenius error: 352.43<br>Fit time: 74.6 s (vs 175 s LDA) |
| **Skill-Gap Engine** | Canonical Dictionary Matcher | 157 canonical skills, 40+ alias pairs, strict regex word boundaries (`\bC\b`, `\bR\b`) | True Match Precision | **100% Deterministic** | Prevents false positives (`HR` hourly rate) and false negatives (`NLP`) |

---

### In-Depth Model Methodologies

#### 1. Supervised Domain Classifier (Model A)
- **Protocol:** Evaluated via Repeated Stratified 3-Fold Cross-Validation (3 splits $\times$ 5 repeats = 15 total folds, `random_state=42`) on the deduplicated 166-resume dataset across all 25 domains.
- **Why 3-Fold CV was Selected:** The least-populated class (`PMO`) has exactly 3 samples in the deduplicated corpus. A 5-fold CV split is mathematically invalid without dropping minority classes (which triggers `UserWarning: The least populated class in y has only 3 members, which is less than n_splits=5`). A 3-fold split is the maximal stratified partition that guarantees at least 1 sample per class in every validation fold, and 5 repeats ensure statistical stability.
- **Decision Margins:** Unlike probabilistic logistic models that squish predictions through a sigmoid function, LinearSVC outputs signed orthogonal distances ($w^T x + b$) from separating hyperplanes, which are presented directly to the user as geometric confidence margins.

#### 2. Content-Based Job Recommendation Engine
- **Corpus Matrix:** Ingests 140,225 unified postings transformed into a Compressed Sparse Row matrix (`scipy.sparse.csr_matrix`, $140,225 \times 10,000$ dimensions, 326 MB).
- **Pre-Top-N Candidate Filtering:** Evaluates candidate constraints (location substring, minimum experience level, minimum cosine threshold) against the **entire 140,225-job corpus before Top-N selection**. This guarantees that all eligible postings in the corpus are evaluated, preventing valid matching jobs from being hidden.

#### 3. Grounded Unsupervised Cluster Interpretations (K-Means, $K=6$)
- **Cluster 0:** *Accounting, Finance & Corporate Administration* (`accounting`, `financial`, `tax`, `audit`)
- **Cluster 1:** *Mixed Indian Postings (Naukri Web Scraping Boilerplate Dominant)* (`candidate profile`, `company profile`) — *Transparently audited and labeled as a scraping artifact.*
- **Cluster 2:** *Operations, Maintenance, Retail & Customer Support* (`maintenance`, `equipment`, `operations`, `customer`)
- **Cluster 3:** *Sales, Account Management & Digital Marketing* (`sales`, `business development`, `marketing`, `client`)
- **Cluster 4:** *Healthcare, Nursing & Clinical Care Services* (`patient`, `nursing`, `clinical`, `hospital`, `health`)
- **Cluster 5:** *Technical Engineering, Software Architecture & Data Systems* (`software`, `python`, `data`, `java`, `aws`)

#### 4. Grounded Latent Semantic Topics (NMF, $K=6$)
- **Topic 0:** *Mixed Business Mgmt, Sales & Financial Ops* (`business`, `management`, `financial`, `client`, `operations`)
- **Topic 1:** *Scraped Web / Naukri Template Artifact* (`candidate profile`, `company profile`, `keyskills`, `ug`, `pg`)
- **Topic 2:** *Healthcare, Nursing & Clinical Care* (`patient`, `nursing`, `care`, `registered nurse`, `clinical`, `hospital`)
- **Topic 3:** *Software Engineering & Technical Systems* (`software`, `development`, `design`, `engineering`, `technical`, `data`)
- **Topic 4:** *EEO & Legal Compliance Disclaimers* (`status`, `equal`, `opportunity`, `employer`, `disability`, `race`)
- **Topic 5:** *Mixed Customer Service, Retail & Facility Ops* (`customer`, `service`, `store`, `equipment`, `sales`, `safety`)
- **Topic Loading Interpretation:** Document-topic loadings ($W$) represent raw non-negative matrix weights, not probabilities. An audit revealed that 17.03% of corpus postings have a top-versus-second topic loading margin below 0.005, reflecting overlapping vocabulary, mixed responsibilities, or shared boilerplate content.

---

## 5. Datasets, Sources & Reproduction Pipeline

### Dataset Attribution & Kaggle Sources
In strict adherence to academic and legal standards, live scraping of commercial job platforms was avoided. Static public benchmark corpora were ingested:

1. **Updated Resume Dataset (Kaggle):**
   - **Source:** [Updated Resume Dataset by Gaurav Dutta](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset)
   - **Local Destination:** `data/raw/UpdatedResumeDataSet.csv`
   - **Scope:** 962 raw resume records across 25 career domains. Deduplicated to 166 unique resumes to remove cross-validation data leakage.
2. **Naukri.com Job Listings (Kaggle):**
   - **Source:** [Jobs on Naukri.com by PromptCloud](https://www.kaggle.com/datasets/promptcloud/jobs-on-naukricom)
   - **Local Destination:** `data/raw/naukri_com-job_sample.csv`
   - **Scope:** 22,000 Indian tech and enterprise job postings.
3. **LinkedIn Job Postings 2023–2024 (Kaggle):**
   - **Source:** [LinkedIn Job Postings by Arsh Kon](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
   - **Local Destination:** `data/raw/linkedin/` (contains `postings.csv`, `jobs/`, `mappings/`, `companies/`)
   - **Scope:** 123,849 global enterprise postings with aggregated skill mappings and company metadata.

### Verified Parquet & Model Artifacts

| Dataset / Artifact | Disk Location | Verified Records / Dimensions | Description |
|---|---|---|---|
| **Cleaned Resumes** | `data/processed/cleaned_resumes.parquet` | 166 records | Deduplicated, text-cleaned resumes across 25 labeled categories. |
| **Merged Job Corpus** | `data/processed/merged_job_corpus.parquet` | 140,225 records | Unified schema: `title`, `company`, `location`, `skills`, `description`, `experience`. |
| **Sparse Job TF-IDF Matrix** | `models/job_tfidf_matrix.npz` | 140,225 $\times$ 10,000 | Serialized Compressed Sparse Row matrix (~326 MB). |
| **Model A Classifier** | `models/classifier.pkl` | 1.00 MB | Serialized LinearSVC model fitted on 166 deduplicated resumes. |
| **Resume TF-IDF Vectorizer** | `models/tfidf_vectorizer.pkl` | 202 KB | 5,000-vocabulary vectorizer for resume text. |
| **Job TF-IDF Vectorizer** | `models/job_vectorizer.pkl` | 412 KB | 10,000-vocabulary vectorizer for job corpus. |
| **K-Means Model** | `models/kmeans_model.pkl` | 1.04 MB | Fitted `MiniBatchKMeans` ($K=6$). |
| **NMF Topic Model** | `models/nmf_model.pkl` | 480 KB | Fitted `NMF` model ($K=6$). |
| **Final Project Report** | `reports/final_report.pdf` | 11 pages | Comprehensive 11-page technical audit report. |

### End-to-End Reproduction Steps
To re-create processed datasets, vector spaces, and models from raw Kaggle files:

```powershell
# 1. Run Exploratory Data Analysis and data preprocessing
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb

# 2. Train and validate Model A LinearSVC classifier
jupyter nbconvert --to notebook --execute notebooks/02_resume_classifier.ipynb

# 3. Fit recommender vectorizer and construct sparse job matrix
jupyter nbconvert --to notebook --execute notebooks/03_recommender.ipynb

# 4. Train K-Means clustering and NMF topic models
jupyter nbconvert --to notebook --execute notebooks/04_clustering_topics.ipynb
```

---

## 6. Interactive Streamlit Dashboard (4-Tab Layout)

The interactive dashboard is implemented in [`app/streamlit_app.py`](file:///C:/SmartHire/app/streamlit_app.py) using a custom SaaS light theme configured via [`.streamlit/config.toml`](file:///C:/SmartHire/.streamlit/config.toml) (`#FFFFFF` background, `#0F172A` text, `#2563EB` primary blue, `#14B8A6` accent teal):

### Top KPI Summary Banner
- **Predicted Domain:** Highest-confidence career category from Model A.
- **Matching Jobs Found:** Total eligible postings satisfying all active filters across the entire 140,225-job corpus.
- **Top Cosine Similarity:** Maximum cosine similarity score formatted as a clean decimal ($[0.0, 1.0]$).
- **Extracted Skills:** Total number of identified canonical technical skills.

### Tab 1: 🎯 Recommended Jobs & Pre-Filtered Rankings
- **Global Pre-Filtering:** Applies location matching, experience filtering, and minimum similarity sliders across all 140,225 records before ranking.
- **Sortable Recommendations Table:** Displays `Rank`, `Job Title`, `Company`, `Location`, `Experience`, `Cosine Similarity`, and `Skill Overlap`.
- **Expandable Job Cards:** Shows matched canonical skills (emerald badges), missing skills (rose badges), posting metadata, and the full job description.

### Tab 2: 🔍 Skill-Gap Diagnostics & Actionable Guidance
- **Candidate Skill Inventory:** Badges for all canonical skills detected in the candidate's resume.
- **Role Inspector:** Interactive selector to inspect the skill alignment for any specific recommended job.
- **Aggregated Demand Priorities:** Identifies recurring missing skills across the candidate's top recommended roles.
- **Objective Career Guidance:** Suggests targeted skill development priorities based strictly on observed job requirements, avoiding fabricated courses.

### Tab 3: 📊 Career Clusters & NMF Latent Topics
- **Model A Decision Margins:** Displays top-3 signed LinearSVC distances ($w^T x + b$) from separating hyperplanes.
- **K-Means Job Family:** Reports the assigned cluster ID and grounded interpretation, transparently flagging scraping boilerplate artifacts.
- **NMF Latent Topic Profile:** Interactive chart and data table showing raw document-topic loadings ($W$) across all 6 latent topics.

### Tab 4: 📄 Resume Preview & Diagnostics
- **Source Designation:** Identifies intake format (uploaded file or manual paste).
- **Text Diagnostics:** Reports raw character count and cleaned word count.
- **Preprocessed Preview:** Displays sanitized resume text with stripped boilerplate and preserved technical tokens (`C++`, `C#`, `.NET`, `Node.js`, `R`).

---

## 7. Project Directory Structure

```text
SmartHire/
├── .streamlit/
│   └── config.toml              # SaaS light theme settings (white background, #2563EB primary)
│
├── app/
│   └── streamlit_app.py         # Complete 4-tab Streamlit dashboard interface
│
├── data/
│   ├── raw/                     # Original immutable public datasets
│   │   ├── UpdatedResumeDataSet.csv        (962 raw records across 25 domains)
│   │   ├── naukri_com-job_sample.csv       (22,000 Indian job postings)
│   │   └── linkedin/                       (123,849 global enterprise postings)
│   │       ├── postings.csv
│   │       ├── companies/
│   │       ├── jobs/
│   │       └── mappings/
│   ├── interim/                 # Temporary transformation files
│   └── processed/               # Production model-ready Parquet datasets
│       ├── cleaned_resumes.parquet          (166 deduplicated records)
│       └── merged_job_corpus.parquet        (140,225 canonical records)
│
├── models/                      # Serialized production ML model artifacts
│   ├── classifier.pkl           # Model A LinearSVC (1.00 MB)
│   ├── tfidf_vectorizer.pkl     # Resume TF-IDF Vectorizer (202 KB)
│   ├── job_vectorizer.pkl       # Job Corpus TF-IDF Vectorizer (412 KB)
│   ├── job_tfidf_matrix.npz     # Sparse TF-IDF CSR Matrix (326 MB)
│   ├── kmeans_model.pkl         # MiniBatchKMeans K=6 (1.04 MB)
│   └── nmf_model.pkl            # NMF Latent Topic Model K=6 (480 KB)
│
├── notebooks/                   # Documented research & benchmarking notebooks
│   ├── 01_eda.ipynb             # Exploratory Data Analysis & corpus distributions
│   ├── 02_resume_classifier.ipynb # Supervised classifier benchmarking (LR, RF, SVM)
│   ├── 03_recommender.ipynb     # Recommender construction & skill-gap evaluation
│   └── 04_clustering_topics.ipynb# K-Means clustering & NMF topic modeling audits
│
├── reports/                     # Audit logs, evaluations, and generated figures
│   ├── figures/                 # Confusion matrix, cluster charts, and dashboard views
│   │   ├── confusion_matrix_model_a.png
│   │   ├── model_comparison_cv.png
│   │   ├── streamlit_dashboard_landing.png
│   │   ├── streamlit_dashboard_analyzed.png
│   │   └── ... (21 verified PNG figures)
│   └── final_report.pdf         # Comprehensive 11-page final project report
│
├── src/                         # Production application modules
│   ├── __init__.py
│   ├── config.py                # Centralized paths, hyperparameters, constants
│   ├── pipeline.py              # High-level pipeline coordinating parsing, ML & filtering
│   ├── data/
│   │   ├── load_data.py         # Corpus ingestion utilities
│   │   └── preprocess.py        # clean_text(), deduplication, schema normalization
│   ├── features/
│   │   ├── text_features.py     # TF-IDF vectorizer builders & serializers
│   │   └── match_features.py    # Skill extraction, overlap & alias normalization
│   ├── models/
│   │   ├── classifier.py        # Model A LinearSVC training, prediction & margins
│   │   ├── recommender.py       # JobRecommender engine & Pre-Top-N filtering
│   │   ├── clustering.py        # MiniBatchKMeans fitting, profiles & SVD projection
│   │   └── topic_modeling.py    # NMF model fitting, topic profiles & loadings
│   └── parsing/
│       └── resume_parser.py     # PDF (pypdf), DOCX (python-docx), and TXT extractors
│
├── tests/                       # Automated test suite (61 tests, 100% passing)
│   ├── __init__.py
│   ├── test_classifier.py       # Supervised classification unit & integration tests
│   ├── test_clustering.py       # K-Means clustering, silhouette & profile tests
│   ├── test_features.py         # Text cleaning and skill overlap feature tests
│   ├── test_pipeline.py         # Parsing, Pre-Top-N filtering, and pipeline tests
│   ├── test_recommender.py      # Recommender ranking, skill edge cases & aliases
│   ├── test_streamlit_app.py    # Streamlit AppTest headless UI interaction tests
│   └── test_topic_modeling.py   # NMF topic modeling, synthetic fit & loadings tests
│
├── README.md                    # Comprehensive project documentation
└── requirements.txt             # Verified package dependencies
```

---

## 8. Installation & Execution Guide (Windows PowerShell)

Follow these beginner-friendly instructions to clone, set up, and run SmartHire on Windows PowerShell.

### Prerequisites
- **Operating System:** Windows 10/11 (or Linux / macOS)
- **Python Version:** `3.10` to `3.13` (tested on `Python 3.13.1`)
- **System Memory:** Minimum 4 GB RAM recommended (~2.2 GB active RAM during sparse matrix operations)

---

### Step 1: Clone the Repository
Open Windows PowerShell and clone the official project repository:

```powershell
git clone https://github.com/EbyGodson-06/SmartHire.git
cd SmartHire
```

---

### Step 2: Create a Virtual Environment
Create an isolated Python virtual environment named `venv`:

```powershell
python -m venv venv
```

---

### Step 3: Activate the Virtual Environment

#### In Windows PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

> **PowerShell Execution Policy Note:** If you see an error like `File ... cannot be loaded because running scripts is disabled on this system`, allow script execution for the current PowerShell process:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
> .\venv\Scripts\Activate.ps1
> ```

#### Alternative Platforms:
- **Windows Command Prompt (cmd.exe):**
  ```cmd
  .\venv\Scripts\activate.bat
  ```
- **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

---

### Step 4: Install Dependencies
Install all tested package requirements:

```powershell
pip install -r requirements.txt
```

---

### Step 5: Run Automated Tests
Verify that all 61 automated unit, integration, and UI tests pass:

```powershell
pytest tests -v
```

*Expected output: `61 passed in ~120s`.*

---

### Step 6: Launch the Streamlit Web Application
Start the local Streamlit dashboard server:

```powershell
streamlit run app/streamlit_app.py
```

Streamlit will launch the web server and display the local URL:
```text
Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
```

Open your web browser and navigate to `http://localhost:8501` to use SmartHire!

---

## 9. Automated Test Suite & Verification

SmartHire incorporates a rigorous testing pipeline spanning 61 automated tests across 7 test modules:

```powershell
pytest tests -v
```

| Test Module | Test Focus | Tests | Status |
|---|---|:---:|:---:|
| `tests/test_classifier.py` | Model A LinearSVC training, hyperparameter configuration, signed decision margins | 3 | **PASSED** |
| `tests/test_clustering.py` | MiniBatchKMeans fitting, silhouette scoring, cluster profiling, TruncatedSVD | 7 | **PASSED** |
| `tests/test_features.py` | Text cleaning, technical token preservation (`C++`, `R`), skill overlap calculations | 3 | **PASSED** |
| `tests/test_pipeline.py` | PDF/DOCX/TXT parsing, empty input handling, **Pre-Top-N corpus-wide filtering** | 18 | **PASSED** |
| `tests/test_recommender.py` | TF-IDF Cosine Similarity, 157 canonical skills, alias unification, false positive guards | 20 | **PASSED** |
| `tests/test_streamlit_app.py` | Headless Streamlit `AppTest` startup, intake switching, KPI metrics, filter warnings | 4 | **PASSED** |
| `tests/test_topic_modeling.py` | NMF topic modeling fitting, Frobenius error, topic profiles, document loadings ($W$) | 6 | **PASSED** |
| **Total** | **Comprehensive Regression Suite** | **61** | **61 / 61 PASSED** |

---

## 10. Technical Limitations & Ethical Safeguards

1. **Scanned Documents Without Text Layers:**
   - Text extraction relies on structural parsers (`pypdf`, `python-docx`). Scanned PDFs (pure raster images without an embedded OCR text layer) cannot be parsed. The system gracefully catches unextractable files and guides the user to supply plain text.
2. **Corpus Web-Scraping Artifacts:**
   - Because the 140,225-job corpus integrates raw portal postings from Naukri and LinkedIn, K-Means Cluster 1 and NMF Topic 1 capture portal boilerplate (`candidate profile`, `company profile`, `keyskills`) rather than career domains. Rather than masking these artifacts, SmartHire transparently documents and labels them.
3. **Memory Footprint:**
   - Storing 140,225 postings in a compressed sparse matrix requires ~326 MB on disk and ~2.2 GB of active system RAM. Memory allocation is executed once at startup via Streamlit's `@st.cache_resource` singleton pattern.
4. **Deterministic Classical ML Commitment:**
   - SmartHire strictly avoids Large Language Models (LLMs) and generative text APIs. Every recommendation, cluster assignment, topic loading, and skill gap is derived deterministically through reproducible linear algebra and maximum-margin mathematics, guaranteeing zero hallucinated credentials and zero external API dependencies.

---

## License & Attribution

Developed for the **Industrial AIML Internship** at **Aenexz Tech Solutions**.
Author: **Eby Godson** ([@EbyGodson-06](https://github.com/EbyGodson-06))
Repository: [https://github.com/EbyGodson-06/SmartHire.git](https://github.com/EbyGodson-06/SmartHire.git)
