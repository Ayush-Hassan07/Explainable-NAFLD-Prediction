# Explainable NAFLD Prediction

### Explainable Ensemble Learning with Heterogeneous Clinical Data Fusion for Non-Alcoholic Fatty Liver Disease Prediction

**Clinical Data Fusion · SoftImpute · SMOTE · Logistic Regression · Random Forest · XGBoost · Stacking Ensemble · Weighted Soft Voting · SHAP Explainability**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Task-NAFLD%20Prediction-4C8BF5)
![Dataset](https://img.shields.io/badge/Dataset-21%2C203%20Records-0D9488)
![Ensemble](https://img.shields.io/badge/Methods-Stacking%20%7C%20Weighted%20Voting-2563EB)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-8A2BE2)

---

## TL;DR

This repository presents an explainable machine learning methodology for **Non-Alcoholic Fatty Liver Disease (NAFLD) prediction**, integrating heterogeneous clinical datasets, individual classifiers, stacking ensembles, weighted soft voting, and SHAP-based explainability.

Four publicly available liver-disease datasets containing **18,850 observations** were integrated with **2,353 hospital-derived clinical records from Bangladesh**, resulting in a unified dataset of **21,203 observations** represented by 97 modelling predictor columns.

Three base classifiers, **Logistic Regression (LR), Random Forest (RF), and XGBoost**, were developed and combined through validation-based stacking and several weighted ensemble configurations.

On the independent test set, XGBoost achieved an **MCC of 0.6310**, while the stacking ensemble achieved a **ROC-AUC of 0.9786**. Among the four representative weighted-voting configurations, equal-weight voting achieved the highest MCC (0.6042), while the proposed adaptive ensemble was evaluated to investigate the combined influence of model performance and prediction diversity.

SHAP analysis was incorporated to examine the contributions of input features and constituent models.

> **Research-use notice:** This repository documents an academic machine learning study. It is not a clinically validated diagnostic system. Raw hospital records, patient-level prediction files, and restricted model artifacts are not distributed.

---

## Highlights

- **Heterogeneous Clinical Data Fusion:** Integration of four public datasets with a custom hospital-derived clinical dataset.
- **Missing-Value Completion:** Training-derived low-rank matrix completion using SoftImpute.
- **Class Imbalance Handling:** Training-only SMOTE-based balancing.
- **Base Model Development:** Logistic Regression, Random Forest, and XGBoost.
- **Stacking Ensemble:** Logistic Regression-based meta-learning through validation-based holdout blending.
- **Weighted Soft Voting:** Evaluation of equal-weight, performance-aware, probability-diversity-aware, and adaptive weighting configurations.
- **Published Benchmark Comparison:** Adapted reproduction of methodologies from Alizargar et al., Yang et al., Xiao et al., and Bao et al.
- **Explainable Artificial Intelligence:** SHAP-based interpretation of XGBoost, stacking meta-features, and adaptive ensemble predictions.
- **Independent Test Evaluation:** Classification, discrimination, and probability-quality metrics.

---

## Method at a Glance

The research methodology consists of dataset integration, preprocessing, individual model development, ensemble evaluation, and explainability.

```mermaid
flowchart TD
    A["Four Public Datasets<br/>18,850 Observations"]
    B["Custom Clinical Dataset<br/>2,353 Observations"]

    A --> C["Feature Alignment<br/>and Dataset Fusion"]
    B --> C

    C --> D["Combined Dataset<br/>21,203 Observations"]

    D --> E["Stratified Data Split<br/>70% Train / 15% Validation / 15% Test"]

    E --> F["Training-Derived<br/>SoftImpute"]
    F --> G["Training-Only SMOTE<br/>and StandardScaler"]

    G --> H["Logistic Regression"]
    G --> I["Random Forest"]
    G --> J["XGBoost"]

    H --> K["Stacking Ensemble"]
    I --> K
    J --> K

    H --> L["Weighted Soft Voting"]
    I --> L
    J --> L

    K --> M["Independent Test Evaluation"]
    L --> M

    M --> N["SHAP Explainability"]
```

The proposed workflow evaluates two ensemble families: Logistic Regression-based holdout stacking and weighted soft voting.

---

## 1. Dataset

Five clinical datasets were integrated for the experiments.

| Dataset | Observations | Original Features |
|---|---:|---:|
| Custom Clinical Dataset (Bangladesh) | 2,353 | 13 |
| Indian Liver Patient Dataset (ILPD) | 583 | 11 |
| NAFLD Dataset | 605 | 61 |
| NAFLD1 Dataset | 17,549 | 7 |
| Non-Alcoholic Fatty Liver Dataset | 113 | 61 |
| **Total** | **21,203** | **97 modelling predictor columns after alignment** |

The integrated datasets contain demographic, anthropometric, biochemical, metabolic, and liver-related variables.

### Data Distribution

The final dataset is severely imbalanced:

| Class | Observations | Percentage |
|---|---:|---:|
| Class 0: NAFLD Negative | 381 | 1.80% |
| Class 1: NAFLD Positive | 20,822 | 98.20% |
| **Total** | **21,203** | **100%** |

### Train, Validation, and Test Split

The dataset was divided using stratified sampling with random seed `42`.

| Partition | Total | Class 0 | Class 1 |
|---|---:|---:|---:|
| Training (70%) | 14,842 | 267 | 14,575 |
| Validation (15%) | 3,180 | 57 | 3,123 |
| Testing (15%) | 3,181 | 57 | 3,124 |
| **Total** | **21,203** | **381** | **20,822** |

The training, validation, and test partitions were maintained separately during model development and evaluation.

### Data Availability

The custom clinical dataset originated from collaborating hospitals in Bangladesh and is not distributed publicly. Public datasets must be obtained independently according to their respective terms.

See `docs/DATA_ACCESS.md` for additional information.

---

## 2. Data Preprocessing

The integrated dataset contains approximately **91% missing predictor values**, primarily because the original sources contain different combinations of clinical measurements.

The preprocessing pipeline consists of the following stages.

### 2.1 Missing-Value Completion

A training-derived low-rank matrix completion approach based on **SoftImpute** was used to estimate missing values.

SoftImpute was fitted on the training partition. The training-derived feature means and low-rank representation were subsequently used to transform validation and test observations without refitting the imputation model.

### 2.2 Class Balancing

The **Synthetic Minority Oversampling Technique (SMOTE)** was applied only to the training data.

Logistic Regression and Random Forest used SMOTE-balanced training data. XGBoost was evaluated using SMOTE-based and class-weighted configurations, with the SMOTE-based configuration selected.

### 2.3 Feature Standardization

The `StandardScaler` was fitted to the balanced training matrix and applied to the corresponding evaluation data.

The original validation and test distributions were retained.

### 2.4 Data Leakage Prevention

- Data splitting was performed before learned preprocessing.
- SoftImpute was fitted on training data.
- SMOTE was restricted to training observations.
- Feature scaling used training-derived parameters.
- Ensemble weights and thresholds were fixed before final test evaluation.

---

## 3. Base Model Development

Three supervised machine learning classifiers were evaluated.

### Logistic Regression

Logistic Regression was used as a linear probabilistic baseline.

Selected configuration:

| Hyperparameter | Value |
|---|---|
| Regularization | L2 |
| C | 0.1 |
| Solver | LBFGS |
| Maximum Iterations | 1,000 |

### Random Forest

Random Forest was used to model nonlinear relationships between clinical variables.

| Hyperparameter | Value |
|---|---|
| Number of Trees | 500 |
| Maximum Depth | 20 |
| Minimum Samples Split | 5 |
| Minimum Samples Leaf | 2 |

### XGBoost

XGBoost was used as a gradient-boosting classifier.

| Hyperparameter | Value |
|---|---|
| Number of Estimators | 500 |
| Learning Rate | 0.05 |
| Maximum Depth | 4 |
| Subsample | 0.8 |
| Column Sampling | 0.8 |
| Selected Balancing Strategy | SMOTE |

---

## 4. Stacking Ensemble

A Logistic Regression-based stacking ensemble was developed using the predicted probabilities of the three base classifiers.

The meta-features were:

```text
xgb_probability
lr_probability
rf_probability
```

The implementation uses **validation-based holdout blending**.

The validation predictions were divided into meta-fitting and meta-selection subsets. A Logistic Regression meta-classifier was fitted using the meta-fitting observations, while the remaining validation subset was used for configuration and threshold selection.

The final meta-learner was evaluated on the held-out test partition using frozen base models.

### Stacking Ensemble Performance

| Metric | Test Result |
|---|---:|
| ROC-AUC | 0.9786 |
| Accuracy | 0.9880 |
| F1-score | 0.9939 |
| MCC | 0.5991 |
| Specificity | 0.4737 |
| Brier Score | 0.0104 |

The stacking approach achieved strong discrimination and low conventional Brier error, although its MCC remained below the selected XGBoost model.

**Methodological note:** The base classifiers had previously been selected using validation data. Consequently, the stacking procedure should not be interpreted as independent out-of-fold stacking.

---

## 5. Performance–Diversity-Aware Weighted Ensemble

Weighted soft voting combines the positive-class probabilities of Logistic Regression, Random Forest, and XGBoost using non-negative, normalized model weights.

Four representative configurations were selected for the main ablation study.

| Ensemble Method | Original Experiment Identifier | Weighting Strategy |
|---|---|---|
| Equal-Weight Soft Voting | `Equal` | Equal contribution from all classifiers |
| Performance-Aware Ensemble | `Performance_AUC` | Validation ROC-AUC skill |
| Probability Diversity-Aware Ensemble | `Diversity_Probability` | Mean absolute probability disagreement |
| Proposed Adaptive Ensemble | `Adaptive_Additive_Composite` | Composite performance and probability diversity |

The adaptive approach incorporates ROC-AUC skill, balanced Brier skill, and normalized probability diversity to determine model weights.

The weights and classification thresholds were obtained from validation data and frozen before independent test evaluation.

### Weighted Ensemble Ablation Results

| Ensemble | ROC-AUC | Accuracy | MCC | Specificity |
|---|---:|---:|---:|---:|
| **Equal-Weight Soft Voting** | **0.9790** | **0.9880** | **0.6042** | **0.4912** |
| Performance-Aware Ensemble | 0.9788 | 0.9877 | 0.5959 | 0.4912 |
| Probability Diversity-Aware Ensemble | 0.9786 | 0.9874 | 0.5821 | 0.4737 |
| Proposed Adaptive Ensemble | 0.9784 | 0.9874 | 0.5821 | 0.4737 |

Equal-weight voting achieved the highest ROC-AUC and MCC among the four representative weighted ensembles.

The adaptive ensemble provided a structured method for combining model performance and probability diversity, but did not consistently improve threshold-based classification over equal-weight soft voting.

Additional weighting configurations, including multiplicative alternatives, were also evaluated during model development.

---

## 6. Main Experimental Results

### Individual Models and Stacking

| Model | ROC-AUC | Accuracy | F1-Score | MCC | Specificity |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9745 | 0.9236 | 0.9596 | 0.3920 | 0.9298 |
| Random Forest | 0.9238 | 0.9198 | 0.9575 | 0.3699 | 0.8947 |
| **XGBoost** | 0.8417 | **0.9887** | **0.9942** | **0.6309** | 0.5263 |
| Stacking Ensemble | **0.9786** | 0.9880 | 0.9939 | 0.5991 | 0.4737 |

The results demonstrate that different classifiers achieve strengths in different evaluation metrics.

XGBoost provided the highest MCC and F1-score, while stacking provided stronger ROC-AUC discrimination. Logistic Regression and Random Forest achieved higher specificity.

---

## 7. Comparison with Published Methodologies

Four previously published NAFLD prediction methodologies were adapted and evaluated using the common dataset.

| Published Method | Main Techniques |
|---|---|
| Alizargar et al. | Median imputation, SMOTEENN, classification and voting |
| Yang et al. | Sequential feature selection, ADASYN, machine learning |
| Xiao et al. | LASSO feature selection and stacking |
| Bao et al. | Missingness screening, LASSO, Boruta and clinical classification |

The experiments compared Logistic Regression, Random Forest, and XGBoost under the adapted methodologies.

These comparisons were conducted to investigate the influence of preprocessing and model-development decisions under a consistent experimental setting, rather than to reproduce the original studies' numerical results.

The benchmark experiments demonstrated that the proposed preprocessing methodology did not consistently outperform all published alternatives.

---

## 8. Explainability Using SHAP

SHapley Additive exPlanations (SHAP) were used to investigate the behavior of the developed prediction models.

Three explanation analyses were conducted.

### 8.1 XGBoost Explainability

TreeSHAP was used to examine original-input feature contributions.

The analysis included:

- Global SHAP feature importance.
- SHAP beeswarm plots.
- Feature-dependence plots.
- Observation-level waterfall explanations.

Prominent features included triglycerides, ALT, and other clinical and biochemical measurements.

### 8.2 Stacking Ensemble Explainability

SHAP was applied to the Logistic Regression meta-learner to investigate the contributions of the three base-classifier probability inputs.

These explanations describe the relative influence of the constituent models rather than the direct contributions of original clinical variables.

### 8.3 Adaptive Ensemble Explainability

Model-agnostic permutation SHAP was used to explain the locked adaptive ensemble.

| Setting | Value |
|---|---|
| Explainer | Permutation SHAP |
| Training-Derived Background Sample | 25 |
| Test Explanation Sample | 200 |
| Class-0 Test Observations | 57 |
| Class-1 Test Observations | 143 |
| Input Features | 97 |
| Permutation Passes | 3 |
| Explanation Scale | Positive-Class Probability |

The most influential features in the clinical-feature-only ranking included:

| Rank | Feature | Mean Absolute SHAP |
|---|---|---:|
| 1 | LDL/HDL | 0.1585 |
| 2 | Fibroscan F | 0.1151 |
| 3 | Fibroscan S | 0.0950 |
| 4 | CAP Score | 0.0897 |
| 5 | E Score | 0.0781 |

The original fitted model included the non-clinical `index` predictor. The clinical-feature-only ranking excludes that identifier for presentation, but the underlying model and SHAP calculations remain unchanged.

SHAP values describe model predictions and should not be interpreted as causal clinical effects.

---

## 9. Repository Structure

```text
Explainable-NAFLD-Prediction/
|
|-- README.md
|-- .gitignore
|
|-- notebooks/
|   |-- 01_data_preparation/
|   |-- 02_base_models/
|   |-- 03_stacking/
|   |-- 04_weighted_ensemble/
|   |-- 05_explainability/
|   |-- 06_published_benchmarks/
|
|-- results/
|   |-- Capstone_redo/
|   |-- Paper 4/
|   |-- Paper 8/
|   |-- Paper 14/
|   |-- Paper 23/
|
|-- docs/
|   |-- DATA_ACCESS.md
|   |-- REPRODUCIBILITY.md
|   |-- INCLUDED_FILES.txt
|   |-- LICENSE_GUIDANCE.md
```

The `notebooks` directory contains the implementation notebooks for dataset preparation, base-model training, stacking, weighted ensemble analysis, SHAP explainability, and the adapted published benchmark methods.

The `results` directory contains selected evaluation tables, plots, and exported aggregate results.

---

## 10. Software and Environment

The experiments were developed in Python using Google Colab.

Principal libraries included:

```text
numpy
pandas
scikit-learn
imbalanced-learn
xgboost
fancyimpute
shap
matplotlib
openpyxl
joblib
```

The original notebooks may depend on historical Google Colab package versions.

---

## 11. Quick Start

The notebooks can be studied individually or executed in the following sequence when the required datasets and saved artifacts are available.

```text
1. Dataset preparation and feature alignment
2. Training-derived SoftImpute and data preprocessing
3. Logistic Regression, Random Forest and XGBoost training
4. Stacking ensemble development
5. Weighted ensemble evaluation
6. SHAP explainability analysis
7. Published benchmark comparisons
```

### Google Colab

1. Open the required notebook in Google Colab.
2. Mount Google Drive if required.
3. Obtain the necessary public datasets and approved clinical data.
4. Update the dataset and output paths.
5. Install the required Python libraries.
6. Run the notebook cells sequentially.

Some notebooks require trained models, saved preprocessing objects, or derived datasets that are not publicly included in this repository. Therefore, they are provided as research implementations rather than a fully self-contained executable pipeline.

---

## 12. Reproducibility

The experiments used:

| Setting | Value |
|---|---|
| Random Seed | 42 |
| Training Proportion | 70% |
| Validation Proportion | 15% |
| Test Proportion | 15% |
| Primary Adaptive Classification Metric | MCC |
| Model Selection | Validation-Based |
| Final Evaluation | Held-Out Test Set |

Saved experiment outputs document the selected configurations and evaluation results.

Raw hospital data and restricted patient-level artifacts are excluded from the repository.

---

## 13. Scope and Limitations

The experimental methodology has several limitations:

- The combined dataset contains substantial structured missingness.
- The class distribution is severely imbalanced.
- The fused models have not undergone independent external validation.
- The stacking meta-learner was trained through validation-based holdout blending.
- Some models include a row-order identifier among their predictors.
- The models depend on the original data sources and preprocessing strategy.
- The custom clinical dataset cannot be assumed to represent broader clinical populations.

The results should therefore be interpreted as experimental machine learning findings rather than validated clinical diagnostic performance.

---

## 14. Why This Study?

The purpose of this work is to investigate whether heterogeneous clinical data integration and different ensemble-learning strategies can support NAFLD prediction while providing interpretable model behavior.

The study compares:

```text
Heterogeneous Clinical Data
          |
          v
Data Fusion and Preprocessing
          |
          v
LR / RF / XGBoost
          |
          v
Stacking and Weighted Ensembles
          |
          v
Classification and Probability Evaluation
          |
          v
SHAP Explainability
```

The findings demonstrate that no single modelling configuration consistently dominates across classification, discrimination, and probability-quality metrics.

---

## Citation

If you use the research implementation, experimental methodology, or archived results, please cite the associated thesis or journal paper when its final bibliographic information becomes available.

Author information, publication details, and DOI can be added following the formal publication of the research.

---

## Acknowledgements

This research uses publicly available liver-disease datasets and hospital-derived clinical information collected in Bangladesh with physician assistance.

Acknowledgements of collaborating hospitals, academic supervisors, institutions, and data providers should follow their respective approval and attribution requirements.

---

### Explainable NAFLD Prediction

**Clinical Data Fusion · Comparative Ensemble Learning · Explainability · Transparent Evaluation**
