# Screening Bulge-Bracket Banks for Financial Distress with the Altman Z-Score

An implementation of Altman's (1968) bankruptcy prediction model applied to a peer group of six major US investment banks, extended with the emerging-markets/non-manufacturing variant of the model and a modern machine learning classifier trained on a real bankruptcy dataset.

## Motivation

Before a strategy team screens an acquisition target or benchmarks a competitor's balance sheet health, they need a fast, standardized way to flag financial distress risk. The Altman Z-Score is the classic tool for this. This project implements it from real financial statement data, then stress-tests the model itself, since applying the wrong version of the formula to the wrong type of company produces results that look precise but are actually meaningless.

## Methodology

**Paper:** Altman, E.I. (1968). "Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy." *The Journal of Finance*, 23(4), 589 to 609.

**Original (manufacturing) formula:**

Z = 1.2·X1 + 1.4·X2 + 3.3·X3 + 0.6·X4 + 1.0·X5, where X1 through X5 are working capital, retained earnings, EBIT, market equity, and sales, each scaled by total assets or total liabilities. Zones: Z > 2.99 is Safe, 1.81 to 2.99 is Grey, Z < 1.81 is Distress.

**Non-manufacturing / emerging markets formula (Altman, Hartzell and Peck, 1995), used later in this project:**

Z" = 3.25 + 6.56·X1 + 3.26·X2 + 6.72·X3 + 1.05·X4 (drops the sales-turnover ratio X5 entirely). Zones: Z" > 2.6 is Safe, 1.1 to 2.6 is Grey, Z" < 1.1 is Distress.

**Extension:** a Random Forest classifier trained on the Taiwanese Economic Journal bankruptcy dataset (1999 to 2009, 6,819 firm-years, ~3.2% bankrupt), benchmarked against a logistic regression using only the five classic Altman ratios.

## Data

- **Peer group:** JPM, BAC, C, WFC, GS, MS, pulled via `yfinance` (`altman_zscore.py`).
- **ML training data:** Taiwan Economic Journal bankruptcy dataset, 95 financial ratios per firm-year, downloaded separately (not redistributed in this repo due to size and licensing).

## Results

### The original formula misclassifies every bank as distressed

Running the textbook Altman formula on six of the largest, best-capitalized banks in the world produced this:

| Ticker | Z-score | Zone |
|---|---|---|
| MS | 0.54 | Distress |
| JPM | 0.53 | Distress |
| C | 0.52 | Distress |
| WFC | 0.50 | Distress |
| GS | 0.44 | Distress |
| BAC | 0.44 | Distress |

Every single bank landed deep in the "Distress" zone, well below the 1.81 threshold, and the trend chart below shows the same flat, sub-threshold pattern holding across six quarters, meaning this isn't a temporary dip, it's a structural feature of applying this formula to banks at all.

![Z-Score trend over time](./project2_assets/z_score_trend.png)

This is not a real distress signal. It's the exact failure mode flagged in the original project plan: the formula's X1 (working capital / total assets) and X5 (sales / total assets) ratios assume a classified balance sheet and a manufacturing-style revenue concept, neither of which a bank reports in a comparable way. Banks don't have "current assets" in the textbook sense, and "sales" for a bank (largely interest and fee income) is tiny relative to a balance sheet that includes trillions in loans and securities. The formula mechanically drags every bank's score down regardless of actual solvency.

### Correcting it: the non-manufacturing (Z") formula tells a completely different story

Recomputing the same six banks with the Z" formula, which drops the sales-turnover ratio and reweights the remaining four, flips the verdict entirely:

![Original vs EM-adjusted Z-score](./project2_assets/z_original_vs_em.png)

| Ticker | Z (original) | Z" (non-manufacturing) | Zone (Z") |
|---|---|---|---|
| C | 0.52 | 5.28 | Safe |
| WFC | 0.50 | 4.89 | Safe |
| MS | 0.54 | 4.86 | Safe |
| JPM | 0.53 | 4.81 | Safe |
| BAC | 0.44 | 4.69 | Safe |
| GS | 0.44 | 4.55 | Safe |

Same underlying financial data, same six banks, and the verdict moves from "every bank is in distress" to "every bank is comfortably safe" purely by using the version of the formula built for financial-services firms. **The headline finding of this half of the project is the correction itself:** a Z-score is only as meaningful as the formula variant it was built for, and reporting the original manufacturing-based number for a bank without flagging that mismatch would have been actively misleading in a real screening memo.

### The ML classifier: high AUC hides a real recall problem

The Random Forest model, trained on the full 95-ratio Taiwanese dataset, posted a strong 0.956 AUC, clearly ahead of the 5-ratio logistic regression baseline at 0.912. But AUC alone overstates how useful this model would be in practice:

![RF classification report](./project2_assets/rf_classification_report.png)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Non-bankrupt | 0.98 | 1.00 | 0.99 |
| Bankrupt | 0.79 | 0.25 | 0.38 |

Even with `class_weight='balanced'` applied to counteract the roughly 3.2% bankruptcy rate, the model only catches **25% of actual bankrupt firms** in the test set. In a real credit-screening context, that means three out of four genuinely distressed companies would pass through this filter undetected. Overall accuracy (97%) and AUC both look excellent here largely because the dataset is dominated by the easy majority class, which is a standard trap in imbalanced classification and worth stating plainly rather than leading with the flattering headline number.

## Limitations

- **Peer group is small (n=6)** and limited to US bulge-bracket banks. The Z" correction shown here is illustrative, not a claim that all six banks are equally healthy; a real screening exercise would need sector-specific peer benchmarks, not just a distress/safe binary.
- **The `is_proxy` flag in `altman_zscore.py` is `True` for all six banks**, meaning every input used a bank-appropriate substitute label (e.g. cash and cash equivalents standing in for current assets) rather than the textbook line item. That substitution is itself a modeling choice, and a stricter version of this project would test sensitivity to that choice.
- **The ML classifier is trained on Taiwanese manufacturing and general-industry firms**, not on banks, so it should not be read as a bankruptcy model for the peer group above. It's included here specifically as a comparison of "classic 5-ratio model vs. modern ML on the same type of underlying problem," not as an alternative bank-distress model.
- **Class imbalance (3.2% bankrupt) makes AUC an optimistic single-number summary.** Precision-recall tradeoffs, and the specific cost of a false negative in a credit-screening context, matter more than AUC alone.

## Repository structure

```
├── README.md                    # this file
├── altman_zscore.py             # core pipeline: peer screening, Z-EM formula, quarterly trend, ML classifier
├── z_score_screen.xlsx          # peer group screening output
├── z_em_comparison.csv          # original vs Z-EM comparison table
└── project2_assets/
    ├── z_score_trend.png
    ├── z_original_vs_em.png
    └── rf_classification_report.png
```

## References

Altman, E.I. (1968). "Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy." *The Journal of Finance*, 23(4), 589 to 609.

Altman, E.I., Hartzell, J. and Peck, M. (1995). "Emerging Markets Corporate Bonds: A Scoring System." Salomon Brothers.
