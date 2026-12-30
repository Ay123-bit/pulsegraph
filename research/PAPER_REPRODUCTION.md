# Paper reproduction: delayed feedback and drift

## Selected paper

Dal Pozzolo et al., “Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy,” IEEE TNNLS (2018), [paper PDF](https://dalpozz.github.io/static/pdf/TNNLS_2017.pdf). The paper emphasizes class imbalance, concept drift, verification latency, and investigator selection bias. Its principal experiments use a 75-million-transaction industrial stream that is not publicly released.

## Reproduction scope and limits

PulseGraph reproduces the *evaluation protocol idea* that training must precede evaluation in time and that a threshold must be chosen without looking at future test labels. The optional [real-data benchmark](real_data_benchmark.py) uses the public ULB/Worldline benchmark in source order, makes a 60/20/20 train/validation/test split, selects thresholds on validation only, and reports logistic-regression versus PyTorch MLP results. This is a partial methodological reproduction, not a reproduction of the paper's proprietary data, delayed-label simulator, or reported numerical results. We do not claim those results are replicated.

## Reproducibility record

- Dataset and split are fixed in the script; seed is 7 for both models.
- Preprocessing is fit on the training window only.
- The test window is used once for reported metrics; no tuning occurs there.
- Report PR-AUC, ROC-AUC, precision, recall, F1, confusion matrix, training time, and mean inference time.
- Record Python/package versions and machine/device alongside any run you publish.
- The dataset contains only two days and anonymized PCA components; it cannot establish long-term drift behavior.

Run: `python research/real_data_benchmark.py --csv data/creditcard.csv`.
