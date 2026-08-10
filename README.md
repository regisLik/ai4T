# Auditing Calibration in a 5G QoE Forecasting Twin

Mini-project for the **AI for IoT (AI4T)** course, aivancity PGE5 2025–26, supervised by Pr. Abdelhamid Mellouk — **Project 1: AI Calibrated 5G QoE Forecasting Twin for Objects**.

**Team:** Regis Likassi, Gil-Allen Michey Mounzeo, Divine Johyce Bagnenda Moukagny, Ibrahima Thioye, Samir Adam Mahamat Saleh, Nathan Makila.

A chronological replay twin built on the public [5G-QoERA](https://github.com/telematics-lab/5G-QoERA) dataset forecasts whether the MOS of a 1080p video session will fall below 3, and the study audits the **calibration** of its probabilities: recalibration (Platt / isotonic), lead time, conformalised prediction intervals, geographic and temporal distribution shift, and a grounded LLM explanation layer evaluated on twenty manually judged cases.

**📄 Paper (deliverable): [main.pdf](main.pdf)**

## Repository layout

| Path | Content |
|---|---|
| `main.tex` / [`main.pdf`](main.pdf) | IEEE conference paper (the deliverable, 10 pages) |
| `figures/` | Vector figures used by `main.tex` |
| `ai4-iot-exp.ipynb` | **Consolidated pipeline** — clean, sectioned notebook that reproduces the full study (Tables I, III–VI and all figures) |
| `ai4-iot-1 (1).ipynb` | **Exploratory campaign** — full outputs saved; produced Table II, significance tests, stratified/selective results, temporal shift and the LLM evaluation |
| `results_ai4_iot_exp/` | Artifacts of the consolidated run: `results_architectures.csv`, `results_sweep.csv`, `results_loco.csv`, figures, model weights |
| `results_ai4_iot_1/` | Artifacts of the exploratory run: LLM evaluation CSVs (`llm_evaluation_*.csv`, 20 stratified cases with evidence, explanation and human judgment), diagnostic plots, model weights |
| `consigne_FinalProject_*.pdf` | Assignment statement |

## Reproducing

1. **Dataset** (not committed, ~1.1 GB): `git clone https://github.com/telematics-lab/5G-QoERA.git`
   The notebooks expect it under `/kaggle/working/5G-QoERA` (they were run on Kaggle with a GPU; adjust `DATA_DIR` to run elsewhere).
2. **Notebooks**: run `ai4-iot-exp.ipynb` top to bottom for the consolidated study. Python deps: `torch`, `scikit-learn`, `lightgbm`, `pandas`, `matplotlib` (+ `transformers`, `accelerate`, `bitsandbytes` for the LLM section).
3. **Paper**: `pdflatex main.tex` (twice, for cross-references). Figures are read from `figures/`.

## Key result

A model with good classification performance is **not** automatically well calibrated: raw calibration error falls by an order of magnitude from a network-only logistic regression to a GRU at W=20, calibration degrades roughly ten times faster than accuracy under geographic shift, and isotonic recalibration removes the reliability error without touching resolution — at the cost, at a fixed threshold, of halving anticipation.

## Maquette interactive

![Maquette : carte urbaine avec taxis et antennes 5G, panneau de telemetrie temps reel (prediction GRU calibree)](maquette.png)

`maquette/index.html` — bac a sable jouable (ville, taxis deplacables, antennes et PRB ajustables) dont la chaine de prediction est le vrai modele de l etude : scaler -> GRU W=20 -> sigmoide -> isotonic, portes en JavaScript et verifies au chargement contre des sorties PyTorch de reference (ecart max ~1e-5). La physique radio est une simulation simplifiee calibree sur les relations empiriques du dataset. Deux modes de lancement : `python maquette/serveur.py` fait tourner les predictions sur le vrai modele PyTorch (badge « PyTorch local »), ou ouvrir `maquette/index.html` directement dans un navigateur (portage JS autonome, aucune dependance). Le taxi selectionne se pilote aux fleches / ZQSD.
