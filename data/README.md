# Data

This folder is used to store the dataset required by the project.

## Dataset

This project uses the Bank Marketing dataset.

The expected data file is:

```text
bank-additional-full.csv
```

Please place it under this folder so that the final path becomes:

```text
data/bank-additional-full.csv
```

## Why the CSV File Is Not Included

The raw dataset file is not included in this repository.

This keeps the repository lightweight and avoids uploading raw data files directly to GitHub.  
Please download the dataset manually before running the experiment.

## Expected File Structure

After downloading the dataset, the folder should look like this:

```text
data/
├── README.md
└── bank-additional-full.csv
```

## Notes on Preprocessing

The script removes the `duration` feature before model training.

The reason is that `duration` represents the call duration and is only known after the marketing call ends. Using it as a prediction feature would introduce post-call information leakage and make the task less realistic.

The target variable is:

```text
y
```

It is encoded as:

```text
yes -> 1
no  -> 0
```

Categorical variables are processed with one-hot encoding, while numerical variables are standardized.