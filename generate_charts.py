import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

INPUT_PATH = Path("data/analysis_results.json")
OUT_DIR = Path("charts")
OUT_DIR.mkdir(exist_ok=True)

TOPIC_DIMS = {
    "emissions_transparency": "Scope 1/2/3\nEmissions\n(Max)",
    "ai_energy_pue": "AI & Data Center\nEnergy / PUE\n(Max)",
    "water_disclosure": "Water & Stress\nDisclosure\n(Max)",
    "circularity_waste": "Hardware\nCircularity\n(Max)",
}

CROSS_DIMS = {
    "commitment_measurability": "Commitment\nMeasurability\n(Mean)",
    "evidence_and_candor": "Progress Evidence\n& Candor\n(Mean)",
}

ALL_DIMS = {**TOPIC_DIMS, **CROSS_DIMS}

sns.set_theme(style="whitegrid", font_scale=1.05)

with INPUT_PATH.open("r", encoding="utf-8") as f:
    records = json.load(f)

rows = []
for r in records:
    sc = r["bedrock"].get("scores", {})
    row = {
        "Provider": r["provider"],
        "Section": r["section"],
        "Pages": r.get("pages", ""),
        "Positive (%)": r["comprehend"]["sentiment_scores"]["Positive"] * 100,
        "Neutral (%)": r["comprehend"]["sentiment_scores"]["Neutral"] * 100,
        "Quant Density": r["comprehend"]["quant_density_per_1k_words"],
    }
    for k, label in ALL_DIMS.items():
        row[label] = sc.get(k, np.nan)
    rows.append(row)

df = pd.DataFrame(rows)

# Aggregate honestly: MAX for topic-specific dimensions, MEAN for cross-cutting dimensions
topic_cols = list(TOPIC_DIMS.values())
cross_cols = list(CROSS_DIMS.values())
heat_df = pd.concat(
    [df.groupby("Provider")[topic_cols].max(), df.groupby("Provider")[cross_cols].mean()],
    axis=1,
)

# --- CHART 1: Disclosure Completeness Heatmap ---
plt.figure(figsize=(11.5, 4.6))
sns.heatmap(
    heat_df,
    annot=True,
    fmt=".2f",
    cmap="YlGn",
    vmin=0,
    vmax=3,
    linewidths=0.6,
    cbar_kws={"label": "Rubric Score (0 = Absent, 3 = Comprehensive)"},
)
plt.yticks(rotation=0)
plt.title("Chart 1: Infrastructure Disclosure Completeness (Max by Topic, Mean Cross-Cutting)")
plt.tight_layout()
plt.savefig(OUT_DIR / "chart1_disclosure_heatmap.png", dpi=200, bbox_inches="tight")
plt.close()

# --- CHART 2: Communication Tone vs. Quantitative Measurability ---
tone_df = df.groupby("Provider")[["Positive (%)", "Quant Density"]].mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

sns.barplot(data=tone_df, x="Provider", y="Positive (%)", ax=axes[0], hue="Provider", palette="Blues_d", legend=False)
axes[0].set_title("Promotional / Positive Framing (Comprehend)")
axes[0].set_ylim(0, max(35, tone_df["Positive (%)"].max() * 1.25))
axes[0].set_ylabel("Mean Positive Sentiment (%)")

sns.barplot(data=tone_df, x="Provider", y="Quant Density", ax=axes[1], hue="Provider", palette="Greens_d", legend=False)
axes[1].set_title("Quantitative Specificity (QUANTITY + DATE Entities)")
axes[1].set_ylabel("Entities per 1,000 Words")

fig.suptitle("Chart 2: Communication Tone vs. Quantitative Measurability", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR / "chart2_tone_vs_measurability.png", dpi=200, bbox_inches="tight")
plt.close()

# --- CHART 3: Commitment Measurability vs. Progress Evidence ---
gap_df = (
    df.groupby("Provider")[cross_cols]
    .mean()
    .reset_index()
    .melt(id_vars="Provider", var_name="Metric", value_name="Score (0-3)")
)
gap_df["Metric"] = gap_df["Metric"].str.replace("\n", " ")

plt.figure(figsize=(8.5, 4.8))
sns.barplot(data=gap_df, x="Provider", y="Score (0-3)", hue="Metric", palette="Set2")
plt.ylim(0, 3.05)
plt.title("Chart 3: Commitment Measurability vs. Verified Progress Evidence", pad=38)
plt.legend(
    title="",
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
)
plt.tight_layout()
plt.savefig(OUT_DIR / "chart3_commitment_vs_evidence.png", dpi=200, bbox_inches="tight")
plt.close()

# --- TABLE: Markdown Summary Table ---
summary = df.groupby("Provider").agg(
    Sections=("Section", "count"),
    Avg_Positive_Pct=("Positive (%)", "mean"),
    Quant_Entities_per_1k=("Quant Density", "mean"),
)
summary["Topic_Disclosure_Avg (/3)"] = heat_df[topic_cols].mean(axis=1)
summary["Accountability_Avg (/3)"] = heat_df[cross_cols].mean(axis=1)
summary["Composite_Score (/3)"] = heat_df.mean(axis=1)
summary = summary.round(2).reset_index()

print("\n=== COPY THIS MARKDOWN TABLE INTO README.md ===\n")
print(summary.to_markdown(index=False))