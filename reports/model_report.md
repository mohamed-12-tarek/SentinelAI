# SentinelAI · Model report

Generated: 2026-12-06T10:10:20+00:00

## Data
- Train: 1,278,495 rows
- Validation: 273,963 rows
- Test: 273,964 rows
- Features: 34

## Stage 1 · binary gate
Threshold tuned on validation: **0.390**

| Split | Accuracy | Precision | Recall | F1 | PR-AUC | FPR |
|---|---|---|---|---|---|---|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| validation | 0.9999 | 0.9998 | 0.9999 | 0.9999 | 1.0000 | 0.0000 |
| test | 0.9999 | 0.9998 | 0.9999 | 0.9999 | 1.0000 | 0.0001 |

Train − validation F1 gap: **+0.000115**
- 3-fold CV F1: **0.99944 ± 0.00024** (3 folds, 150,000 rows)

Confusion matrix (test, rows = truth):
```
            pred benign   pred attack
benign          213,711            11
attack                7        60,235
```

## Stage 2 · attack typing (attack rows only)

| Split | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| train | 0.99996 | 0.9982 | 0.99996 |
| validation | 0.99995 | 0.9994 | 0.99995 |
| test | 0.99992 | 0.9891 | 0.99992 |

Train − validation macro F1 gap: **-0.001207**

### Per-class (test)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Botnet | 1.000 | 1.000 | 1.000 | 110 |
| DDoS | 1.000 | 1.000 | 1.000 | 14,272 |
| DoS GoldenEye | 0.999 | 1.000 | 1.000 | 1,135 |
| DoS Hulk | 1.000 | 1.000 | 1.000 | 23,770 |
| DoS Slowhttptest | 0.985 | 1.000 | 0.992 | 260 |
| DoS Slowloris | 1.000 | 1.000 | 1.000 | 518 |
| FTP-Patator | 1.000 | 1.000 | 1.000 | 596 |
| Infiltration / Heartbleed | 1.000 | 0.857 | 0.923 | 7 |
| PortScan | 1.000 | 1.000 | 1.000 | 19,115 |
| SSH-Patator | 1.000 | 1.000 | 1.000 | 444 |
| Web Attack | 1.000 | 0.933 | 0.966 | 15 |

## Notes
CICIDS-2017 contains many near-duplicate flows. The random split is
deduplicated on exact feature values before splitting, but near-duplicates can
still inflate scores. Treat the numbers above as an upper bound and pair them
with analyst review in production.
