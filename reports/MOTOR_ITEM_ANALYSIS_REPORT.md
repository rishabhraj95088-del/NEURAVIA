# NEURAVIA: MDS-UPDRS Part III Motor Item Analysis

## 1. Research overview

This exploratory analysis investigates paired changes in individual MDS-UPDRS Part III motor examination items between baseline and approximately 12-month follow-up in a selected PPMI participant cohort.

The analysis includes 154 participants with explicit OFF-medication baseline and follow-up assessments. Follow-up assessments were selected within 10–14 calendar months of baseline, choosing the visit closest to month 12. Assessment dates have month-level precision.

The analysis evaluates 33 motor items and applies multiple-testing correction to the paired statistical tests.

## 2. Cohort and methodology

- Source: Parkinson's Progression Markers Initiative (PPMI).
- Baseline: explicit OFF-state MDS-UPDRS Part III assessment.
- Follow-up: explicit OFF-state assessment 10–14 months after baseline.
- Selected paired participants: 154.
- Motor items analysed: 33.
- Change definition: follow-up item score minus baseline item score.
- Positive change: higher follow-up score.
- Negative change: lower follow-up score.
- Statistical test: two-sided Wilcoxon signed-rank test.
- Multiple testing: Benjamini–Hochberg false discovery rate correction.
- Confidence intervals: participant-level bootstrap, 5,000 repetitions, percentile 95% intervals.
- Standardized paired effect size: Cohen's dz.
- Non-parametric effect size: Wilcoxon signed-rank rank-biserial correlation.

The cohort was selected from 387 participants with eligible baseline OFF-state records. The 154-person paired cohort is therefore a selected subset, not a random sample of all PPMI participants.

## 3. Main findings

**3 of 33 items passed the Benjamini–Hochberg correction at adjusted p < 0.05.**

| Item | PPMI description | Mean change | 95% CI | Cohen's dz | Rank-biserial | Adjusted p |
|---|---|---:|---:|---:|---:|---:|
| NP3SPCH | Speech | 0.175 | 0.058 to 0.299 | 0.233 | 0.436 | 0.0400 |
| NP3RIGN | Rigidity - Neck | 0.208 | 0.071 to 0.344 | 0.244 | 0.356 | 0.0400 |
| NP3GAIT | Gait | 0.188 | 0.078 to 0.299 | 0.268 | 0.411 | 0.0400 |

### Participant-level change counts

| Item | Increased | Decreased | Unchanged |
|---|---:|---:|---:|
| NP3SPCH (Speech) | 36 | 16 | 102 |
| NP3RIGN (Rigidity - Neck) | 49 | 26 | 79 |
| NP3GAIT (Gait) | 45 | 21 | 88 |

All three significant items had a median paired change of zero. Their positive mean changes were small, and their standardized paired effect sizes were also small.

## 4. Results across all 33 items

| Item | Mean change | Median change | Cohen's dz | Adjusted p | FDR significant |
|---|---:|---:|---:|---:|---|
| NP3SPCH | 0.175 | 0.0 | 0.233 | 0.0400 | Yes |
| NP3RIGN | 0.208 | 0.0 | 0.244 | 0.0400 | Yes |
| NP3GAIT | 0.188 | 0.0 | 0.268 | 0.0400 | Yes |
| NP3PSTBL | 0.182 | 0.0 | 0.222 | 0.0552 | No |
| NP3FACXP | 0.169 | 0.0 | 0.207 | 0.0659 | No |
| NP3RIGRL | 0.182 | 0.0 | 0.205 | 0.0659 | No |
| NP3RISNG | 0.130 | 0.0 | 0.193 | 0.0901 | No |
| NP3POSTR | 0.123 | 0.0 | 0.174 | 0.1430 | No |
| NP3RIGLL | 0.156 | 0.0 | 0.164 | 0.1617 | No |
| NP3PTRMR | -0.084 | 0.0 | -0.140 | 0.2821 | No |
| NP3RTALJ | -0.026 | 0.0 | -0.132 | 0.3074 | No |
| NP3RIGRU | 0.104 | 0.0 | 0.125 | 0.3525 | No |
| NP3FTAPR | 0.097 | 0.0 | 0.104 | 0.3779 | No |
| NP3BRADY | 0.097 | 0.0 | 0.112 | 0.3779 | No |
| NP3TTAPL | 0.097 | 0.0 | 0.108 | 0.3779 | No |
| NP3RIGLU | 0.097 | 0.0 | 0.107 | 0.4428 | No |
| NP3RTALL | -0.058 | 0.0 | -0.095 | 0.4920 | No |
| NP3RTARL | -0.058 | 0.0 | -0.090 | 0.4920 | No |
| NP3FRZGT | 0.052 | 0.0 | 0.089 | 0.4920 | No |
| NP3FTAPL | 0.065 | 0.0 | 0.078 | 0.5450 | No |
| NP3PRSPL | 0.065 | 0.0 | 0.078 | 0.5450 | No |
| NP3LGAGR | -0.058 | 0.0 | -0.069 | 0.6621 | No |
| NP3RTCON | -0.058 | 0.0 | -0.055 | 0.6728 | No |
| NP3KTRML | 0.019 | 0.0 | 0.029 | 0.8966 | No |
| NP3PTRML | -0.026 | 0.0 | -0.038 | 0.8966 | No |
| NP3RTALU | -0.006 | 0.0 | -0.009 | 0.9823 | No |
| NP3HMOVL | -0.013 | 0.0 | -0.015 | 0.9823 | No |
| NP3TTAPR | 0.006 | 0.0 | 0.007 | 0.9823 | No |
| NP3KTRMR | -0.013 | 0.0 | -0.019 | 0.9823 | No |
| NP3HMOVR | -0.006 | 0.0 | -0.007 | 0.9823 | No |
| NP3LGAGL | -0.006 | 0.0 | -0.007 | 1.0000 | No |
| NP3PRSPR | 0.006 | 0.0 | 0.007 | 1.0000 | No |
| NP3RTARU | 0.000 | 0.0 | 0.000 | 1.0000 | No |

## 5. Research figures

### Figure 1 — Mean paired changes

![Motor item mean change forest plot](figures/motor_item_mean_change_forest.png)

This figure displays mean paired score changes and item-wise 95% bootstrap confidence intervals. FDR-significant items are highlighted.

### Figure 2 — Distribution of participant changes

![Motor item change distribution](figures/motor_item_change_distribution.png)

This figure shows the percentage of participants whose item scores increased, decreased, or remained unchanged.

## 6. Interpretation

The analysis identified three items with statistically significant paired changes after correction for 33 comparisons:

1. Speech (NP3SPCH).
2. Neck rigidity (NP3RIGN).
3. Gait (NP3GAIT).

The mean changes were positive, indicating higher average item scores at follow-up. For MDS-UPDRS, higher item scores generally indicate greater impairment.

However, all three median changes were zero, and the standardized effect sizes were small. Statistical significance should not be interpreted as evidence of clinically meaningful deterioration.

## 7. Limitations

- The analysis contains only 154 selected participants.
- The selected paired cohort may not represent the wider Parkinson's disease population or all PPMI participants.
- Follow-up timing ranges from 10 to 14 months.
- Assessment dates have month-level precision, not exact-day precision.
- Item scores are ordinal; mean changes and standardized effect sizes are descriptive summaries and require cautious interpretation.
- Wilcoxon tests and bootstrap intervals do not eliminate measurement variability or assessment-condition differences.
- OFF-state labels were taken from explicit PPMI state information; missing medication-state labels were not inferred.
- Observed score changes cannot independently establish disease progression, causation, or treatment effects.
- Independent cohort validation is required.

## 8. Conclusion

In this selected cohort of 154 participants, three of 33 MDS-UPDRS Part III motor items showed statistically significant paired changes after Benjamini–Hochberg correction. These were speech, neck rigidity, and gait.

The findings are exploratory and hypothesis-generating. They may inform future NEURAVIA research, but they do not establish a validated clinical progression marker or a reliable individual prediction.

## 9. Reproducibility and output files

- `evaluation/all_motor_item_analysis.csv`
- `evaluation/all_motor_item_summary.csv`
- `evaluation/motor_item_significance.csv`
- `evaluation/motor_item_effect_sizes.csv`
- `evaluation/figures/motor_item_mean_change_forest.png`
- `evaluation/figures/motor_item_change_distribution.png`

Official variable descriptions were checked against the PPMI annotated data dictionary. The three significant variables are listed as `3.1 SPEECH`, `3.3a RIGIDITY - Neck`, and `3.10 GAIT`.

---

**NEURAVIA Research Project — Exploratory analysis, not a clinically validated diagnostic or prognostic tool.**