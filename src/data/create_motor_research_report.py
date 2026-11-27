import pandas as pd
from pathlib import Path

effect_file = Path("evaluation/motor_item_effect_sizes.csv")
summary_file = Path("evaluation/all_motor_item_summary.csv")
output_file = Path("reports/MOTOR_ITEM_ANALYSIS_REPORT.md")

effects = pd.read_csv(effect_file)
summary = pd.read_csv(summary_file)

descriptions = {
    "NP3SPCH": "Speech",
    "NP3RIGN": "Rigidity - Neck",
    "NP3GAIT": "Gait",
}

output_file.parent.mkdir(parents=True, exist_ok=True)

significant = effects[
    effects["SIGNIFICANT_AFTER_CORRECTION"]
].copy()

lines = []

lines.extend([
    "# NEURAVIA: MDS-UPDRS Part III Motor Item Analysis",
    "",
    "## 1. Research overview",
    "",
    "This exploratory analysis investigates paired changes in individual "
    "MDS-UPDRS Part III motor examination items between baseline and "
    "approximately 12-month follow-up in a selected PPMI participant cohort.",
    "",
    "The analysis includes 154 participants with explicit OFF-medication "
    "baseline and follow-up assessments. Follow-up assessments were selected "
    "within 10–14 calendar months of baseline, choosing the visit closest "
    "to month 12. Assessment dates have month-level precision.",
    "",
    "The analysis evaluates 33 motor items and applies multiple-testing "
    "correction to the paired statistical tests.",
    "",
    "## 2. Cohort and methodology",
    "",
    "- Source: Parkinson's Progression Markers Initiative (PPMI).",
    "- Baseline: explicit OFF-state MDS-UPDRS Part III assessment.",
    "- Follow-up: explicit OFF-state assessment 10–14 months after baseline.",
    "- Selected paired participants: 154.",
    "- Motor items analysed: 33.",
    "- Change definition: follow-up item score minus baseline item score.",
    "- Positive change: higher follow-up score.",
    "- Negative change: lower follow-up score.",
    "- Statistical test: two-sided Wilcoxon signed-rank test.",
    "- Multiple testing: Benjamini–Hochberg false discovery rate correction.",
    "- Confidence intervals: participant-level bootstrap, 5,000 repetitions, "
    "percentile 95% intervals.",
    "- Standardized paired effect size: Cohen's dz.",
    "- Non-parametric effect size: Wilcoxon signed-rank rank-biserial correlation.",
    "",
    "The cohort was selected from 387 participants with eligible baseline "
    "OFF-state records. The 154-person paired cohort is therefore a selected "
    "subset, not a random sample of all PPMI participants.",
    "",
    "## 3. Main findings",
    "",
    f"**{len(significant)} of 33 items passed the Benjamini–Hochberg "
    "correction at adjusted p < 0.05.**",
    "",
    "| Item | PPMI description | Mean change | 95% CI | Cohen's dz | Rank-biserial | Adjusted p |",
    "|---|---|---:|---:|---:|---:|---:|",
])

for _, row in significant.iterrows():
    item = row["ITEM"]
    description = descriptions.get(item, item)
    lines.append(
        f"| {item} | {description} | "
        f"{row['MEAN_CHANGE']:.3f} | "
        f"{row['MEAN_CHANGE_CI_LOW']:.3f} to "
        f"{row['MEAN_CHANGE_CI_HIGH']:.3f} | "
        f"{row['COHENS_DZ']:.3f} | "
        f"{row['WILCOXON_RANK_BISERIAL']:.3f} | "
        f"{row['ADJUSTED_P_VALUE']:.4f} |"
    )

lines.extend([
    "",
    "### Participant-level change counts",
    "",
    "| Item | Increased | Decreased | Unchanged |",
    "|---|---:|---:|---:|",
])

for item in ["NP3SPCH", "NP3RIGN", "NP3GAIT"]:
    row = summary.loc[summary["ITEM"] == item].iloc[0]
    lines.append(
        f"| {item} ({descriptions[item]}) | "
        f"{int(row['INCREASED'])} | "
        f"{int(row['DECREASED'])} | "
        f"{int(row['UNCHANGED'])} |"
    )

lines.extend([
    "",
    "All three significant items had a median paired change of zero. "
    "Their positive mean changes were small, and their standardized paired "
    "effect sizes were also small.",
    "",
    "## 4. Results across all 33 items",
    "",
    "| Item | Mean change | Median change | Cohen's dz | Adjusted p | FDR significant |",
    "|---|---:|---:|---:|---:|---|",
])

for _, row in effects.sort_values("ADJUSTED_P_VALUE").iterrows():
    lines.append(
        f"| {row['ITEM']} | "
        f"{row['MEAN_CHANGE']:.3f} | "
        f"{row['MEDIAN_CHANGE']:.1f} | "
        f"{row['COHENS_DZ']:.3f} | "
        f"{row['ADJUSTED_P_VALUE']:.4f} | "
        f"{'Yes' if row['SIGNIFICANT_AFTER_CORRECTION'] else 'No'} |"
    )

lines.extend([
    "",
    "## 5. Research figures",
    "",
    "### Figure 1 — Mean paired changes",
    "",
    "![Motor item mean change forest plot]"
    "(figures/motor_item_mean_change_forest.png)",
    "",
    "This figure displays mean paired score changes and item-wise 95% "
    "bootstrap confidence intervals. FDR-significant items are highlighted.",
    "",
    "### Figure 2 — Distribution of participant changes",
    "",
    "![Motor item change distribution]"
    "(figures/motor_item_change_distribution.png)",
    "",
    "This figure shows the percentage of participants whose item scores "
    "increased, decreased, or remained unchanged.",
    "",
    "## 6. Interpretation",
    "",
    "The analysis identified three items with statistically significant "
    "paired changes after correction for 33 comparisons:",
    "",
    "1. Speech (NP3SPCH).",
    "2. Neck rigidity (NP3RIGN).",
    "3. Gait (NP3GAIT).",
    "",
    "The mean changes were positive, indicating higher average item scores "
    "at follow-up. For MDS-UPDRS, higher item scores generally indicate "
    "greater impairment.",
    "",
    "However, all three median changes were zero, and the standardized "
    "effect sizes were small. Statistical significance should not be "
    "interpreted as evidence of clinically meaningful deterioration.",
    "",
    "## 7. Limitations",
    "",
    "- The analysis contains only 154 selected participants.",
    "- The selected paired cohort may not represent the wider Parkinson's "
    "disease population or all PPMI participants.",
    "- Follow-up timing ranges from 10 to 14 months.",
    "- Assessment dates have month-level precision, not exact-day precision.",
    "- Item scores are ordinal; mean changes and standardized effect sizes "
    "are descriptive summaries and require cautious interpretation.",
    "- Wilcoxon tests and bootstrap intervals do not eliminate measurement "
    "variability or assessment-condition differences.",
    "- OFF-state labels were taken from explicit PPMI state information; "
    "missing medication-state labels were not inferred.",
    "- Observed score changes cannot independently establish disease "
    "progression, causation, or treatment effects.",
    "- Independent cohort validation is required.",
    "",
    "## 8. Conclusion",
    "",
    "In this selected cohort of 154 participants, three of 33 MDS-UPDRS "
    "Part III motor items showed statistically significant paired changes "
    "after Benjamini–Hochberg correction. These were speech, neck rigidity, "
    "and gait.",
    "",
    "The findings are exploratory and hypothesis-generating. They may "
    "inform future NEURAVIA research, but they do not establish a validated "
    "clinical progression marker or a reliable individual prediction.",
    "",
    "## 9. Reproducibility and output files",
    "",
    "- `evaluation/all_motor_item_analysis.csv`",
    "- `evaluation/all_motor_item_summary.csv`",
    "- `evaluation/motor_item_significance.csv`",
    "- `evaluation/motor_item_effect_sizes.csv`",
    "- `evaluation/figures/motor_item_mean_change_forest.png`",
    "- `evaluation/figures/motor_item_change_distribution.png`",
    "",
    "Official variable descriptions were checked against the PPMI annotated "
    "data dictionary. The three significant variables are listed as "
    "`3.1 SPEECH`, `3.3a RIGIDITY - Neck`, and `3.10 GAIT`.",
    "",
    "---",
    "",
    "**NEURAVIA Research Project — Exploratory analysis, not a clinically "
    "validated diagnostic or prognostic tool.**",
])

output_file.write_text("\n".join(lines), encoding="utf-8")

print("Research report generated successfully.")
print("Output:", output_file)
print("Significant items:", len(significant))
print("Total items:", len(effects))
print("Report size:", output_file.stat().st_size, "bytes")
