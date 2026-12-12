D01 NEW TEAM 1 — ARABIC NEWS CLASSIFIER & SUMMARIZER (SANAD)
Final local delivery: 12 December 2026

TEAM
Youssef Mohamed Amin Mohamed Ahmed Amin — 202304504
Amr Khaled Said Ahmed Wedn — 202301964
Mohamed Mahmoud Adel Higazy — 202303750
Ziad Ibrahim Mohamed Abdelaziz Mohamed — 202303097

QUICK START ON THIS WINDOWS MACHINE
Open PowerShell and run:
  cd "C:\Users\Lenovo\Downloads\D01_New_Team_1\D01 New Team 1"
  powershell -ExecutionPolicy Bypass -File .\launch_demo.ps1
Then open http://localhost:8501 . Stop with Ctrl+C.
The launcher uses the existing parent .venv and models_external/demo_bundle.joblib.
The app predicts categories, extracts summaries, retrieves related training articles,
shows learned Word2Vec neighbours, and displays measured evaluation tables.
No external prediction API is used.

ON ANOTHER MACHINE
Use Python 3.12 (the measured environment); setup.ps1 creates a local environment
and installs requirements.txt. Package installation requires internet access.
Raw data and trained models are deliberately outside this submission ZIP.
Either transfer the existing trusted models_external folder beside the team folder,
or reproduce from the same local archive as described below. Only load trusted
joblib files. The exact observed environment is in results/verification/.

DATA AND PROVENANCE
Archive: ../data_external/Arabicdataset.zip
SHA256: e80a437e19db95fb455d6dee39602351fb953168fab09b9a2c65e75903364ef5
The archive contains Akhbarona.zip (78,428 records), Arabiya.zip (71,246),
Khaleej.zip (45,500), and SANAD_SUBSET.zip (110,900 overlapping records).
These are overlapping collections; their sum is NOT a unique SANAD size.
Use only SANAD_SUBSET/akhbarona: 46,900 articles, 6,700 in each category:
Culture, Finance, Medical, Politics, Religion, Sports, Tech.
Directory names supply the category. Files have Title and Body fields.
Only Body enters model input; titles are held-out headline-overlap references.
Publisher sources are not merged. The original partitions are pooled before a
new fixed split; these scores are not the original SANAD benchmark scores.
Full-source exact filtering removes 462 redundant records, 138 conflicting-group
records and 25 short representatives. Candidate near-duplicate filtering uses
word-trigram Jaccard >=0.85. The final balanced sample contains 4,900 articles:
3,430 train, 735 validation, 735 test (490/105/105 per class); split seed2026.
All selected records pass independent exact/near-duplicate checks. Semantic
paraphrases and articles about the same event may remain.
Missing fields, archive distributions and duplicates are in archive_audit.json
and dataset_audit.json. No release/licence file was present. Windows download
metadata identifies data.mendeley.com, but neither exact V2 nor a licence is
verified. Do not assume a redistribution licence or claim full-dataset results.

REPRODUCING THE MEASURED PIPELINE (OFFLINE DATA)
From the team folder, with its environment active:
  python src/run_pipeline.py
On this machine, this command preserves completed runs and evaluation locks.
On a fresh machine, place the existing Arabicdataset.zip in ../data_external/;
new metrics default to ../reproduction_results so shipped evidence stays intact.
Optional explicit directories:
  python src/run_pipeline.py --data "../data_external" --models "../models_external" --results "../reproduction_results"
Never use shipped final results as a fresh run's output directory when models
are absent. Do not delete test locks or retune using test-set performance.
The archive parser checks the exact SHA256 and refuses an undocumented version.
Vocabulary, IDF, Word2Vec and scaling are fit on training documents only.
The protocol compares 13 configurations at seeds13/37/73: 39 validation runs,
then five validation-selected classifier families at three seeds: 15 test runs.
Word2Vec is manual NumPy SGNS, dimensions50/100, window3, epochs3, negative5,
min_count3, max vocabulary20,000, at most200 tokens/article. CPU training can
take substantial time; existing models are reused whenever possible.

NOTEBOOKS
Run notebooks01 through05 in order. Each has a Colab bootstrap: mount Drive,
upload the submission ZIP, install dependencies, and reuse persistent paths.
Place the existing dataset in MyDrive/SANAD_D01/data_external/Arabicdataset.zip.
No notebook downloads a dataset. Fresh results go to reproduction_results.
Environment overrides: SANAD_PACKAGE, SANAD_DATA_DIR, SANAD_MODELS_DIR,
SANAD_RESULTS_DIR. Notebook05 starts Streamlit; stop its process after use.
All code cells were executed locally on the real SANAD artifacts using a
headless Python display adapter. This is not a Google Colab/Jupyter-kernel
verification; see results/verification/notebook_checks.json.

MEASURED RESULTS — TEST MACRO-F1, MEAN +/- SAMPLE SD OVER THREE SEEDS
Majority:                  0.035714 +/- 0
BoW Multinomial NB:         0.941911 +/- 0
TF-IDF NB (alpha0.1):       0.928338 +/- approximately0
TF-IDF SVM (no stemming):   0.928009 +/- 0
Word2Vec100 SVM:            0.900391 +/- 0.004355
Deployment is the validation-selected TF-IDF SVM/no-stem, seed13.
BoW NB has the highest observed test score; the test did not select deployment.
Removing stemming improves validation macro-F1 by0.005576. The bigram
experiment also increases vocabulary size, so it is not a one-factor ablation.
Retrieval P@5: TF-IDF0.873197, Word2Vec0.804444, random0.146939.
Relevance means shared category, not a shared news event.
Headline-proxy ROUGE-L: lead0.125698, scored0.134799 over735 articles.
113 bodies naturally repeat their headline. For the622 remaining articles:
lead0.088788, scored0.093759. This is NOT gold-summary quality evaluation.
Fifty-three genuine classification errors are saved; twelve have detailed
interpretations and exact SVM margin-feature contributions. Interpretations
are assistant analyses, not human annotations or proven causes.

SUBMISSION CONTENTS
notebooks/: the five required notebooks with real execution outputs.
src/: preprocessing, manual algorithms/Word2Vec, training, evaluation,
      local ingestion, demo, tests, document and ZIP generation.
results/: measured metrics, all test predictions, plots, configurations,
          audits, error analyses and verification evidence.
report/: 14-page technical report and 12-slide presentation.
contributions/: four unsigned individual contribution forms.
README.txt, links.txt, requirements.txt, setup.ps1, launch_demo.ps1.
Large models, raw text corpora, environments, caches and obsolete handoffs
are excluded. Brief error excerpts are retained only as required analysis.

VERIFICATION AND REBUILD
  python src/test_system.py
  python src/verify_delivery.py
  python src/build_documents.py
  python src/package_submission.py
The verifier checks real saved predictions, frozen data hashes, Streamlit
article/summary/retrieval/neighbours/input validation and source compilation.
Final notebook execution and package checks are also saved under verification/.
PDFs are raster-rendered: visually readable but their text is not selectable.

OUTSTANDING REQUIREMENTS THAT CANNOT BE FABRICATED
Thirty genuine human summary reviews and independent reference summaries:
../data_external/human_summary_review.csv is prepared, but no ratings are filled.
After actual review, run:
  python src/experiment.py summaries --reviews "../data_external/human_summary_review.csv" --results results
The four contribution PDFs require each student's actual historical work/hours
and teammate co-signature. Suggested responsibility is not claimed work history.
Exact dataset release/licence evidence, a real shared-drive dataset/model link,
and actual Google Colab service execution remain unverified or absent.
Automated technical deliverables are complete; these human/external requirements
remain disclosed in the report and delivery status. No results, hours, signatures,
licence, citations or shared links have been invented.
