# Reproducibility and experiment notes

1. The ten notebooks originate from a Google Colab workflow. Their outputs have been stripped, but code cells were not refactored or certified to run outside the author's Drive paths.
2. Experiment order: `01_data_preparation` → `02_base_models` → (`03_stacking` and `04_weighted_ensemble`) → `05_explainability` → `06_published_benchmarks`.
3. The source ZIP includes many model checkpoints and training-derived feature matrices. These are omitted for data protection and to keep the repository small; running downstream notebooks may require rebuilding them.
4. Stacking uses validation-based holdout blending, not OOF stacking. Model selection reused validation data in the earlier base-model tuning stage.
5. In some historical output tables, Brier and balanced Brier are easy to confuse. Do not mix them; refer to locked evaluation protocol.
6. Model development included an original row-index variable as a predictor. Do not describe all 97 recorded columns as clinically meaningful features or the system as clinically validated.
7. Exact package versions can differ across the notebooks; pin the environment when rerunning an experiment. Python 3.13 was used for a later SHAP notebook, but some dependencies require version-specific compatibility.
