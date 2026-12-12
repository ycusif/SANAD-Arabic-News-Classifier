# SANAD — Arabic News Classification & Summarization

**An end-to-end NLP project for Arabic news classification, semantic retrieval, and extractive summarization.**

SANAD explores traditional machine-learning approaches and neural word embeddings for seven-category Arabic news classification. It combines a reproducible experimental pipeline with a local interactive application.

## Project Overview

The project investigates how different text representations affect Arabic news classification and retrieval.

Given an Arabic news article, SANAD can:

- Classify it into one of seven news categories.
- Generate an extractive summary.
- Retrieve related articles from the training collection.
- Display learned Word2Vec word neighbours.
- Present evaluation results and model comparisons.

The application runs locally. **No external generative-AI or prediction API is used.**

## Results

The final evaluation uses a balanced dataset of 4,900 articles, with a fixed train/validation/test split.

### Classification

Test macro-F1, mean ± sample standard deviation across three seeds:

| Model | Test Macro-F1 |
|---|---:|
| Majority baseline | 0.0357 ± 0 |
| Bag-of-Words + Multinomial Naive Bayes | **0.9419 ± 0** |
| TF-IDF + Naive Bayes | 0.9283 ± approximately 0 |
| TF-IDF + SVM | 0.9280 ± 0 |
| Word2Vec (100 dimensions) + SVM | 0.9004 ± 0.0044 |

**Key finding:** Bag-of-Words with Multinomial Naive Bayes achieved the highest observed test macro-F1. The deployed classifier is the validation-selected TF-IDF + SVM configuration, rather than a model selected using test performance.

### Retrieval

Precision@5:

| Representation | P@5 |
|---|---:|
| TF-IDF | **0.8732** |
| Word2Vec | 0.8044 |
| Random baseline | 0.1469 |

Retrieval relevance is defined by shared category, not necessarily by coverage of the same news event.

### Summarization

Headline-proxy ROUGE-L:

| Method | ROUGE-L |
|---|---:|
| Lead baseline | 0.1257 |
| Scored extractive summarizer | 0.1348 |

These scores use article headlines as imperfect reference proxies, not human-written gold summaries. After excluding 113 articles whose bodies repeat their headlines, the scores are 0.0888 and 0.0938, respectively.

### Error Analysis

The project contains 53 genuine classification errors, with 12 detailed case studies and SVM margin-feature analysis.

The interpretations are analytical observations, not human annotations or proven explanations of model behaviour.

## Methodology

The experimental pipeline covers five NLP topics:

1. **Text Representation:** Bag-of-Words and TF-IDF.
2. **Word Embeddings:** Word2Vec trained using manually implemented NumPy Skip-Gram with Negative Sampling (SGNS).
3. **Text Classification:** Naive Bayes and Support Vector Machines.
4. **Semantic Retrieval:** Similarity-based document retrieval using sparse and dense representations.
5. **Text Summarization:** Extractive summarization with headline-proxy ROUGE evaluation.

### Experimental Design

- Fixed random split seed: `2026`.
- 3,430 training articles.
- 735 validation articles.
- 735 test articles.
- Seven balanced categories.
- Vocabulary, IDF, Word2Vec, and scaling are fitted using training documents only.
- Model selection is performed using validation data.
- Test data is reserved for final evaluation.
- Thirteen configurations are compared across three validation seeds, followed by fifteen final test runs.

Word2Vec uses 50- and 100-dimensional embeddings, a context window of 3, three training epochs, five negative samples, and a maximum vocabulary of 20,000 words.

## Dataset

The experiments use a subset of the Arabic SANAD news collection.

The selected source contains 46,900 articles across seven categories:

- Culture
- Finance
- Medical
- Politics
- Religion
- Sports
- Technology

A balanced sample of 4,900 articles was selected, with 700 articles per category.

The preprocessing pipeline includes exact-duplicate filtering, conflicting-group handling, short-document filtering, and near-duplicate detection using word-trigram Jaccard similarity.

The source collections contain overlapping records. Their individual record counts must not be added together as a unique dataset size.

**Dataset availability and licensing:** The original dataset archive is not included in this repository. No verified redistribution licence was identified. Obtain the dataset independently and verify its applicable terms before use.

## Interactive Demo

The Streamlit application provides:

- Arabic article input.
- Predicted news category.
- Extractive summary.
- Related-article retrieval.
- Word2Vec nearest-neighbour exploration.
- Evaluation tables and experimental results.

### Run Locally

Requirements: Python 3.12 and the dependencies in `requirements.txt`.

Clone the repository:

```bash
git clone https://github.com/ycusif/SANAD-Arabic-News-Classifier.git
cd SANAD-Arabic-News-Classifier
```

Install dependencies:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install packages:

```bash
pip install -r requirements.txt
```

The demo also requires the trained model bundle, which is intentionally excluded from the repository. Place the trusted `demo_bundle.joblib` at:

```text
models_external/demo_bundle.joblib
```

The launcher expects this directory beside the project folder, or you can configure the model path using the project's supported environment settings.

Launch:

```powershell
.\launch_demo.ps1
```

Open `http://localhost:8501` in your browser. Stop the application with `Ctrl+C`.

**Note:** The model bundle and original dataset are not distributed with this repository. The demo cannot run until the required model artifact is supplied.

## Repository Structure

```text
SANAD-Arabic-News-Classifier/
│
├── notebooks/
│   ├── 01_data_and_preprocessing.ipynb
│   ├── 02_text_representation_and_embeddings.ipynb
│   ├── 03_classification.ipynb
│   ├── 04_evaluation_and_analysis.ipynb
│   └── 05_demo.ipynb
│
├── src/
│   ├── preprocessing and data handling
│   ├── text representation and embeddings
│   ├── model training and evaluation
│   ├── retrieval and summarization
│   ├── Streamlit application
│   └── verification and testing
│
├── results/
│   ├── metrics and predictions
│   ├── experimental configurations
│   ├── evaluation plots
│   ├── dataset audits
│   └── error analysis and verification
│
├── report/
│   ├── technical report
│   └── presentation
│
├── contributions/
│
├── README.md
├── requirements.txt
├── setup.ps1
└── launch_demo.ps1
```

## Reproducibility and Verification

The repository includes saved experimental outputs, audit records, model comparisons, and verification evidence.

Run the project checks:

```bash
python src/test_system.py
python src/verify_delivery.py
```

To reproduce the experimental pipeline, obtain the original dataset archive and follow the instructions in the reproducibility documentation.

**Important:** Reproducing the complete pipeline can require substantial CPU time, particularly for Word2Vec training. Existing trained models are reused when available.

The notebooks include Google Colab bootstrap instructions. Their code cells were executed locally using the project artifacts; execution in an actual Google Colab environment has not been independently verified.

## Limitations and Outstanding Evaluation

- Thirty genuine human summary reviews have not yet been completed.
- Headline-proxy ROUGE is not a substitute for human summary evaluation.
- Dataset redistribution licensing has not been verified.
- The trained model bundle and raw dataset are not included.
- Google Colab service execution remains unverified.
- Contribution forms require actual student records and teammate co-signatures.

These limitations are disclosed rather than represented as completed experiments.

**SANAD — Arabic NLP, from text representation to an interactive classification and retrieval system.**
