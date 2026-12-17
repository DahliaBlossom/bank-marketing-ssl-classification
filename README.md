# Bank Marketing Semi-Supervised Classification

This project studies a semi-supervised binary classification problem on the UCI Bank Marketing dataset.  
The goal is to predict whether a client will subscribe to a term deposit based on customer information, marketing contact records, previous campaign information, and macroeconomic variables.

The project compares several supervised base classifiers under different semi-supervised learning settings, with a focus on imbalanced binary classification.

## Project Overview

In this project, the target variable is `y`:

- `yes` is encoded as `1`
- `no` is encoded as `0`

Since the positive class represents clients who subscribe to a term deposit, the project focuses not only on overall accuracy, but also on metrics that better reflect positive-class recognition, such as F1 score, Balanced Accuracy, and ROC-AUC.

## Dataset

This project uses the Bank Marketing dataset.

The expected dataset file is:

```text
data/bank-additional-full.csv
```

The raw CSV file is not included in this repository.  
Please download it manually and place it under the `data/` directory.

For more details, see:

```text
data/README.md
```

## Data Preprocessing

The feature `duration` is removed from the input features.

This is because `duration` represents the length of the marketing phone call, which is only known after the call ends. If it were used as a pre-call prediction feature, it would introduce post-event information leakage and make the prediction setting unrealistic.

The preprocessing pipeline includes:

- removing the target variable `y` from the feature matrix;
- removing the `duration` feature;
- applying one-hot encoding to categorical variables;
- applying standard scaling to numerical variables;
- fitting the preprocessor only on the training set to avoid test-set leakage.

## Experimental Design

The full dataset is split into:

- 80% training data
- 20% independent test data

The split is stratified to preserve the class distribution.

Inside the training set, three semi-supervised settings are constructed:

- 10% labeled training data
- 30% labeled training data
- 50% labeled training data

The remaining training samples are treated as unlabeled data. Their true labels are hidden and are only used for constructing the experimental setting, not for direct supervised training.

## Models

This project compares three base classifiers:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

To reduce the influence of class imbalance:

- Logistic Regression uses `class_weight="balanced"`;
- Random Forest uses `class_weight="balanced_subsample"`.

## Semi-Supervised Learning Strategies

Two semi-supervised strategies are implemented.

### 1. One-Shot Pseudo-Labeling

A base classifier is first trained on the labeled subset.  
Then it predicts class probabilities for the unlabeled samples.

Only samples with maximum predicted probability greater than or equal to `0.90` are selected.  
Their predicted labels are used as pseudo-labels and added to the training set.  
The classifier is then retrained on the augmented dataset.

### 2. Iterative Self-Training

A base classifier is first trained on the labeled subset.  
Then high-confidence unlabeled samples are repeatedly selected and added to the labeled training pool.

In this project:

- confidence threshold: `0.90`
- maximum number of self-training iterations: `3`

Compared with one-shot pseudo-labeling, self-training can use more unlabeled samples, but it may also amplify early pseudo-labeling errors if the initial model is unreliable.

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC

Because the dataset is imbalanced, F1 score, Balanced Accuracy, and ROC-AUC are especially important.

## Baseline

A full-label Random Forest model is used as the supervised baseline.

This baseline uses all labels in the 80% training set and is evaluated on the independent 20% test set.

Each semi-supervised setting is compared with this full-label Random Forest baseline.

## Repeated Experiments and Statistical Tests

To reduce the randomness of a single train-test split, the experiment is repeated 10 times using different stratified random splits.

For each semi-supervised setting, paired t-tests are conducted against the full-label Random Forest baseline using the same random split.

The main comparison focuses on F1 score.

## Key Findings

The main findings are:

1. Random Forest is the most stable base classifier in this experiment.
2. Random Forest combined with pseudo-labeling or self-training achieves strong F1 and Balanced Accuracy scores.
3. Some Random Forest semi-supervised settings with 30% or 50% labeled data achieve F1 scores close to or slightly higher than the full-label Random Forest baseline.
4. Gradient Boosting achieves relatively high accuracy but low F1 score, suggesting weaker recognition of the minority positive class.
5. Self-training is not always better than one-shot pseudo-labeling, because iterative pseudo-labeling may accumulate early errors.
6. For imbalanced marketing data, accuracy alone can be misleading.

## How to Run

From the repository root, install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

Extract `bank-additional-full.csv` from `bank-additional.zip` in the [UCI Bank Marketing download](https://archive.ics.uci.edu/dataset/222/bank+marketing) and place it at:

```text
data/bank-additional-full.csv
```

Run the experiment:

```bash
python src/main.py
```

The script will generate result files and figures under directories such as:

```text
outputs/
figures/
tables/
```

## Project Structure

```text
bank-marketing-ssl-classification/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── data/
│   └── README.md
│
├── src/
│   └── main.py
│
├── outputs/
│   └── result CSV files
│
├── tables/
│   └── LaTeX table files
│
├── figures/
│   └── generated figures
│
└── reports/
    └── project report
```

## Requirements

The main dependencies are:

```text
numpy
pandas
matplotlib
scipy
scikit-learn
jinja2
```

## Notes

This project was completed as a machine learning course project.  
The code is intended for educational and experimental purposes.