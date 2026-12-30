# Walk-forward benchmark results

Run with:

```powershell
python app.py walk-forward
```

The benchmark used five expanding-window folds over the deterministic synthetic transaction set. Each fold's threshold was selected using earlier transactions only. Across the folds, the combined evidence score outperformed the temporal-only, graph-only, and amount-only comparisons on mean F1 and rank AUC.

| Method | Mean F1 | Mean recall | Mean false-positive rate | Mean rank AUC |
| --- | ---: | ---: | ---: | ---: |
| Combined evidence | 0.934 | 0.879 | 0.000 | 0.939 |
| Temporal-only ablation | 0.849 | 0.742 | 0.000 | 0.871 |
| Graph-only ablation | 0.904 | 0.829 | 0.000 | 0.915 |
| Amount-only baseline | 0.640 | 1.000 | 1.000 | 0.467 |

Combined-evidence fold results:

| Fold | Holdout positive cases | F1 | Recall | Rank AUC |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15 | 0.929 | 0.867 | 0.933 |
| 2 | 6 | 1.000 | 1.000 | 1.000 |
| 3 | 11 | 0.900 | 0.818 | 0.909 |
| 4 | 11 | 0.952 | 0.909 | 0.955 |
| 5 | 5 | 0.889 | 0.800 | 0.900 |

The combined score had precision 1.000 and false-positive rate 0.000 in each reported fold. These measurements describe only this generated scenario mix. All folds reuse the same deterministic generator, and expanding-window folds overlap in their training data, so the results are not independent estimates and do not establish real-world fraud performance.
