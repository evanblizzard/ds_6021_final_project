# Predicting Congressional Bill Outcomes

**Live app: [billpredict.streamlit.app](https://billpredict.streamlit.app)**

DS 6021 (Introduction to Predictive Modeling) final project, UVA School of Data Science

Team: Beverley Appiatse, Evan Blizzard, Sally Linkenauger, Stephanie Tiede


## The question


On the day a bill is introduced, can we predict whether it will **die**, **pass one chamber**, or **become law**?

Most bills die: in our data 91.8% died, 5.1% passed one chamber, and only 3.0% became law. A model that always predicts "died" is right about 92% of the time and finds zero laws, so we judge models on macro-F1 (which weights the three outcomes equally) and on how well they rank the bills that actually became law.


## Data

118,179 bills from the 109th–118th Congresses (2005–2024), one row per bill, built from three sources:

- **govinfo.gov BILLSTATUS XML**: bill details, cosponsors, and the action history used to label each outcome
- **Voteview**: sponsor ideology (DW-NOMINATE scores)
- **Center for Effective Lawmaking**: sponsor seniority, committee roles, and legislative effectiveness scores

Every feature is something known on the day the bill is introduced: the sponsor (party, majority status, ideology, seniority, past effectiveness), support (original and bipartisan cosponsors), the bill itself (title, policy area, type, chamber), and timing (days left in the Congress).


## Approach

- **Train:** 109th–117th Congresses. **Test:** the 118th Congress, held out until the very end and scored once.
- **Cross-validation:** 5-fold `StratifiedGroupKFold` grouped by sponsor, so a sponsor's bills never appear in both the training and validation folds.
- **Models compared:** an always-"died" baseline, multinomial logistic regression, a decision tree, a random forest, and histogram gradient boosting. Each model's class weights were tuned on its cross-validated predictions (`tune_weights()` in `model_setup.py`) so the macro-F1 comparison is fair.
- **Final model: random forest.** It and gradient boosting finished within cross-validation noise of each other; the random forest needed no extra class reweighting because its balanced class weights already handled the imbalance.
- **Unsupervised analysis:** Our model included 12 numeric predictors.  We used both K-means and PCA to assess whether those predictors could be grouped together (by feature similarity or direction of variance) and reduced in number. 

## Results

**Cross-validation (109th–117th Congress)**

| Model | Macro-F1 | Macro-F1 (tuned class weights) | AP (became law) |
|---|---|---|---|
| Logistic regression | 0.414 | 0.470 | 0.257 |
| Random forest | 0.513 | 0.513 | 0.317 |
| Gradient boosting | 0.449 | 0.521 | 0.326 |

**Held-out test (118th Congress)**

| | Macro-F1 | Balanced accuracy | Accuracy | AP (became law) |
|---|---|---|---|---|
| Random forest | 0.494 | 0.489 | 0.926 | 0.304 |
| Always predict "died" | 0.323 | 0.333 | 0.942 | 0.016 |

- **It generalized.** Test macro-F1 was 0.494 vs. 0.513 in cross-validation, on a Congress the model never saw.
- **It's a strong ranker of laws.** Only 1.6% of 118th-Congress bills became law (about half the usual rate). Of the 100 bills the model ranked most likely to become law, 61 did, 37× the base rate. The top 1,000 bills (6% of all bills) contained 55% of the laws.
- **What predicts passage:** the bill's content (naming and commemorative bills, title length) and bipartisan support at introduction matter most. Sponsor ideology, seniority, and majority status added little once those are known.
- **Main weakness:** "passed one chamber" is rarely identified (14% recall), and when the model misses a law it usually predicts the bill will die. Much of a bill's fate is decided after introduction (committee action, floor scheduling, negotiations) in stages our introduction-day features can't see.
- **Unsupervised:** 

## The app

[billpredict.streamlit.app](https://billpredict.streamlit.app/) (Streamlit, deployed on Streamlit Community Cloud from this repo)

- **Overview:** what the model can and can't see, and the model's biggest surprises in the 118th Congress
- **Predict a Party:** predict a bill sponsor's party from the bill's title
- **Explore the Data:** filterable charts of law rates by Congress, party, chamber, policy area, and sponsor characteristics
- **Clustering:** k-means and PCA results, and whether they improved the model
- **Model Performance:** model comparison, test results, an interactive precision-at-k view, the confusion matrix, and feature importance

The app only reads saved files in `results/`, `figures/`, and `data/processed/`; it never retrains a model.

### Run it locally

```bash
conda create -n billapp python=3.12 -y
conda activate billapp
pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Run from the repo root so Streamlit picks up the theme in `.streamlit/config.toml`. Using `python -m streamlit` makes sure the active environment's Python is used.

## Repo map

```
app/
  app.py                    Streamlit app
  clustering.py             Clustering tab
  requirements.txt          app dependencies (scikit-learn version must match the saved model)
data/processed/
  model_ready_billz.csv     modeling table, one row per bill (committed, so you don't need to rebuild it)
src/data/                   scripts that build the modeling table (run order in src/data/README.MD)
src/models/model_setup.py   shared features, train/test split, CV folds, evaluate(), tune_weights()
Notebooks/
  Exploratory_Data_Analysis.ipynb    EDA; figures saved to figures/
  04_baseline_models.ipynb           always-"died" baseline and logistic regression
  04b_random_forest.ipynb            decision tree and random forest tuning
  04c_gradient_boost.ipynb           gradient boosting tuning
  PCAandKmean.ipynb                  PCA and k-means on the numeric predictors
  text_analysis_unsupervised.ipynb   k-means and topic modeling on bill titles
  textAnalysis_initialModels.ipynb   sponsor party from bill title (Predict a Party tab)
  06_final_model_eval.ipynb          one-time evaluation of the random forest on the 118th Congress
results/                    grid search results, tuned parameters, class weights, model comparison,
                            test predictions and metrics, clustering outputs, final_model.joblib
figures/                    EDA and final-evaluation figures
Miscellaneous/              data dictionary, notes on how the datasets join,
AI_README.md                how each team member used AI tools
```

### Working in the notebooks

Every modeling notebook starts with:

```python
import sys; sys.path.append("../src/models")
from model_setup import *
```

That one import loads the data and provides the feature lists, the train/test split, the CV folds, and the helper functions, so every notebook uses the same setup. Ground rules we followed:

1. Don't redefine features or splits in a notebook; change them in `model_setup.py`.
2. The 118th Congress is touched only in `06_final_model_eval.ipynb`, once.
3. Save outputs to `results/` or `figures/` so other notebooks and the app can load them.

### Rebuilding the data

Only needed if you want to regenerate `model_ready_billz.csv` from scratch. See `src/data/README.MD` for the full run order. The raw govinfo XML and Center for Effective Lawmaking downloads are gitignored, so you'll need those locally first.

## AI use

See `AI_README.md` for how each team member used AI tools and how outputs were checked. AI-assisted code is flagged with a comment in the relevant cell or script. 


