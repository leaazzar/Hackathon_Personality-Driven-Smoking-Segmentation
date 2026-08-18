# SmokePersona — Personality-Driven Smoking Segmentation

**Team:** Lea Azar, Pia Maria Chedid
**Hackathon**

## Overview

We analyze survey responses from self-reported smokers, looking at how
personality traits, lifestyle, and socioeconomic factors relate to
smoking dependency. The project has three parallel threads: (1)
classifying nicotine-dependence level, (2) unsupervised behavioral
segmentation via clustering, and (3) a simple recommendation engine
built on top of the clusters.

## Data

212 self-reported smokers, surveyed on:

- **Personality:** the Ten-Item Personality Inventory (TIPI) — 10 short
  items ("I see myself as someone who is extraverted, enthusiastic," etc.),
  covering all five Big Five traits (two items each).
- **Smoking behavior:** items modeled on the **Fagerström Test for
  Nicotine Dependence (FTND)** — cigarettes/day, time to first cigarette
  after waking, smoking when ill, difficulty refraining where forbidden,
  age of first cigarette, preferred brand, etc.
- **Lifestyle:** exercise frequency, stress frequency, social media hours,
  number of smoking friends among your five closest.
- **Socioeconomic/demographic:** age, gender, governorate, education,
  employment, marital status, household size, income source/sufficiency,
  and self-reported financial impact of Lebanon's post-2019 economic
  crisis (several smoking-brand-affordability questions are tied to this).
- **Known gap:** the survey only includes smokers — there's no non-smoker
  comparison group, so nothing here can speak to what distinguishes
  smokers from non-smokers, only to differences *among* smokers.

## What we did with it

### 1. Nicotine-dependence classification (`Correlation/`)

- `Labeling.py` derives a 3-level `dependency_label` (0=low, 1=medium,
  2=high) from cigarettes/day and time-to-first-cigarette, thresholded
  in the spirit of the FTND scoring logic, and drops free-text/comment
  and brand-preference columns.
- `RandomForest.py` one-hot/label-encodes the remaining survey columns
  and trains a `RandomForestClassifier` (70/30 train/test split) to
  predict `dependency_label`, saving per-feature importances.
- `Correlation.py` takes the features above an importance threshold and
  plots their pairwise correlation heatmap.
- **Result:** 96.9% test accuracy (212 rows -> 64 test rows), with `How
  many cigarettes do you smoke each day?` and `How soon after you wake up
  do you smoke your first cigarette?` as by far the top two important
  features (21.3% and 15.3%).
  **Caveat worth knowing:** those two features are the *same* two
  variables `Labeling.py` thresholded to build `dependency_label` in the
  first place — the classifier is largely re-deriving the labeling rule
  rather than discovering an independent predictive relationship. The
  headline accuracy number should be read as "the label is
  self-consistent," not as evidence that personality/lifestyle/demographic
  factors predict dependency with 97% accuracy. The more interesting
  results are further down the importance list (education level, the
  "critical/quarrelsome" personality item, age, friend-group smoking
  prevalence).

### 2. Behavioral segmentation via K-means (`Kmeans/`, `healthy_habits/`)

Two clustering passes, both using label-encoding + standardization first:

- `smoking.py`: 5 smoking-specific features only, k chosen via the elbow
  method (k=4).
- `k_means2.py`: 13 features (5 TIPI items + exercise + stress + 6
  smoking/FTND items), k=3, PCA(2D) for visualization. Resulting clusters
  were hand-labeled: "Light Smokers with Balanced Lifestyles" (n=43),
  "Heavy and Stress-Driven Smokers" (n=110), "Habitual Smokers with Strong
  Smoking Patterns" (n=59). A `RandomForestClassifier` was then trained to
  predict cluster membership from the same 13 features and saved
  (`random_forest_classifier_model.pkl`) for reuse in the recommender.
  **Caveat:** silhouette scores on this feature set are weak across every
  k we checked (k=2: 0.146, k=3: 0.121, k=4: 0.120, k=5: 0.106) — the data
  doesn't separate into tight natural clusters, so the three "personas"
  are a soft, exploratory segmentation rather than well-isolated groups.
- `healthy_habits/`: a lighter parallel version using only personality +
  exercise + stress (no smoking questions), also k=3, mapped to generic
  wellness suggestions (stress management, staying active, etc.) rather
  than smoking-specific ones. Scripts are included; outputs weren't
  committed to the repo.

### 3. Recommendation engine (`recommendation/`)

`recommendation.py` loads the saved cluster classifier and, given a new
person's 13 survey answers, predicts which of the 3 clusters they'd
belong to and returns a matching canned recommendation (e.g. smoking
cessation resources, stress-relief techniques, NRT/behavioral therapy
pointers), differentiated by cluster.

## Repository structure

