# Predicting Academic Difficulties in Adolescents Using Explainable Machine Learning

**Dr. Mary Ann Moya-Prudencio**  
Asian Institute of Management (AIM), Postgraduate Program in Artificial Intelligence — Pillar 5 Capstone, December 2026.

**Research only — not clinically validated.** This project predicts an educational proxy (final Portuguese course grade below 10/20). It does not predict, diagnose or screen for any medical or developmental disorder. No clinical deployment or patient scoring is authorized.

## Research question

Can contextual information without earlier course grades identify students with low final course grades, and how do predictions compare with a grade-informed scenario? The study compares Model A (30 contextual predictors, grade-independent logistic regression) and Model B (37 predictors including G1/G2 and derived variables, balanced XGBoost).

The UCI Student Performance Portuguese-course subset contains 649 records, 100 positive (15.41%). One stratified 80/20 split (seed 42) produced 519 training records and 130 reserved holdout records (20 positives). Both scenarios used the same split. Model/feature tuning, preprocessing fits and threshold selection were confined to training; initial descriptive EDA used the entire dataset, a disclosed limitation.

## Preserved final holdout results

| Measure | Model A | Model B |
|---|---:|---:|
| Locked threshold | 0.45 | 0.50 |
| Accuracy | 0.7462 | 0.8846 |
| Precision | 0.3415 | 0.5862 |
| Recall | 0.7000 | 0.8500 |
| Specificity | 0.7545 | 0.8909 |
| F1 | 0.4590 | 0.6939 |
| ROC-AUC | 0.7900 | 0.9482 |
| Average precision | 0.3527 | 0.8385 |
| TP / FP / TN / FN | 14 / 27 / 83 / 6 | 17 / 12 / 98 / 3 |

Model B's observed ROC-AUC advantage (paired difference +0.158, 95% CI +0.065 to +0.262) was supported on this holdout; the recall difference interval included zero. An all-negative baseline would be 84.62% accurate but identify no positive cases. Model B requires later grade information; its higher discrimination does not establish earlier prediction or a causal effect of grades.

## Methods and responsible AI
- Four classifiers compared via stratified five-fold training cross-validation (94 candidate grid configurations per scenario). Original, engineered, SelectKBest (15) and PCA (90% variance) feature configurations were evaluated.
- Thresholds were locked at 0.45 and 0.50 using training-only evidence.
- Logistic regression coefficients and global/local SHAP on training records; explanations describe learned score associations, not causes.
- Exploratory subgroup audit by sex, age, residence, parental education and school with limited subgroup counts; fairness mitigation proposed but not tested.
- Wilson and paired stratified bootstrap intervals (5,000 draws) quantify conditional holdout uncertainty.
- Qualitative investigator-led Ethical Review Index (ERI) aligns with a non-deployment decision, not independent approval or certification. External validation, calibration, independent ethics/privacy review and accountable human oversight are required before prospective clinical research.

## Repository navigation

| Path | Purpose |
|---|---|
| [Final report](reports/Final_Capstone_Report.pdf) | Full manuscript; methods, results, limitations, governance and references |
| [data/](data/README.md) | Dataset acquisition, terms and attribution |
| [src/](src/) | Frozen model/data definitions, no-fit verification and independent final-configuration reproduction command |
| [notebooks/](notebooks/) | Read-only evidence notebook, technical slideshow, source-only historical Colab notebook |
| [models/](models/README.md) | Original trained joblib packages, configuration manifest, environment record |
| [reports/](reports/README.md) | Selected aggregate evidence tables and figures |
| [tests/](tests/) | Standard-library no-fit integrity tests |
| [requirements.txt](requirements.txt) | Original recorded direct dependencies; transitive dependencies not captured |

## Review the archived research without fitting anything

From the repository root with Python 3:

```bash
python -m src.verify_release
python -m unittest discover -s tests -v
```

The first command checks SHA-256 identities of the included preserved research files and the arithmetic of the stored confusion matrices. It does **not** fit, deserialize a model, or produce any new prediction. Open `notebooks/Review_Preserved_Research.ipynb` to read aggregate CSVs and inspect figures. It requires pandas and Jupyter; the stored outputs do not require re-training.

## Reproduction in a separate, explicitly authorized run

The original environment reported Python 3.13.18, pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1, XGBoost 3.4.1, SHAP 0.54.1 and joblib 1.6.0. These are recorded in the archive, not a complete dependency lock. Use a compatible new environment if possible:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional research-only independent experiment; this explicitly fits and evaluates new models.
python -m src.reproduce --fresh-run --out runs/independent_01 --training-cv
# Optional: add --local-csv data/student-por.csv if you downloaded the official CSV.
```

The optional command reconstructs the original target, row-preserving split, exact feature sets, preprocessing, locked final configurations and thresholds. By design, it writes **new** metrics only to a new `runs/` directory, which is ignored by Git. It does not overwrite original models, reports or predictions. Compare independently generated outputs with the preserved tables and report any differences. The full tuning, feature experiments, SHAP, uncertainty and fairness methods are documented in the source-only historical notebook; its original recovery stages depend on excluded private backups and it is not a clean one-click run. The streamlined reproduction command is limited to the two locked pipelines, not a full re-execution of the historical analysis. Fresh fitting/evaluation and full environment installation have not been repeated during repository preparation.

## Data and publication
Cite Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. The dataset source is CC BY 4.0; obtain it directly from UCI. See [data/README.md](data/README.md). No private recovery archive, whole research environment, raw records, individual prediction table, patient records or credentials are included in this candidate release. The report contains anonymized illustrative findings and aggregate investigator-reported clinical context; the author must review the report before public release. Confirm author/institution permission before public release.

## Generative AI disclosure
ChatGPT assisted with methodological learning, planning, Python/Colab code drafting, debugging and recovery, interpreting preserved research outputs, report drafting and repository preparation. The investigator executed the research notebook and reviewed the results. The original artifacts and numerical findings were preserved; repository preparation did not include new model training or holdout evaluation. The author retains responsibility for scientific and academic integrity.

## Intended use
Educational ML research and reproducibility demonstration only. No autonomous diagnosis, clinical prioritization, parent-facing risk labeling, exclusion from services or assessment, or clinical deployment. A future clinical study would require an approved local target and protocol, representative data, calibration and prospective evaluation, and human accountability.


## Research Version History and Data Clarification

The December 11, 2026 notebook is retained as a historical record of preliminary exploratory analysis and model development.

The December 16, 2026 finalized research artifacts supersede all preliminary model results. The final report, locked model configurations, preserved holdout results, and explainability analyses constitute the authoritative research outputs.

The preliminary notebook contains sample records from the publicly available UCI Student Performance dataset. These are not clinical or patient records. No complete raw dataset or private clinical dataset is distributed with this repository.

The finalized models remain research-only and have not been clinically validated.
