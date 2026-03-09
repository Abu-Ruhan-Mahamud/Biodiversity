"""
Biodiversity Data — Exploratory Data Analysis & Deep Dive
=========================================================
Analyzes species_info.csv and observations.csv from the National Parks
Biodiversity dataset to uncover patterns in species distribution,
conservation status, and observation frequency across parks.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120

# ── 1. Load & inspect ───────────────────────────────────────────────────────
species = pd.read_csv("species_info.csv")
observations = pd.read_csv("observations.csv")

print("=" * 60)
print("SPECIES INFO")
print("=" * 60)
print(species.info())
print("\nFirst rows:\n", species.head())
print("\nMissing values:\n", species.isnull().sum())
print("\nUnique values per column:")
for col in species.columns:
    print(f"  {col}: {species[col].nunique()}")

print("\n" + "=" * 60)
print("OBSERVATIONS")
print("=" * 60)
print(observations.info())
print("\nFirst rows:\n", observations.head())
print("\nMissing values:\n", observations.isnull().sum())
print(f"\nParks: {observations['park_name'].unique()}")
print(f"Observation range: {observations['observations'].min()} – {observations['observations'].max()}")

# ── 2. Data cleaning ────────────────────────────────────────────────────────
species["conservation_status"] = species["conservation_status"].fillna("No Concern")

# Merge datasets
merged = pd.merge(observations, species, on="scientific_name", how="inner")
print(f"\nMerged shape: {merged.shape}")
print(f"Unmatched species in observations: "
      f"{observations['scientific_name'].nunique() - merged['scientific_name'].nunique()}")

# ── 3. Category & Conservation overview ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 3a – Species count by category
cat_counts = species["category"].value_counts()
colors_cat = sns.color_palette("viridis", len(cat_counts))
cat_counts.plot.barh(ax=axes[0], color=colors_cat)
axes[0].set_title("Number of Species by Category")
axes[0].set_xlabel("Count")
for i, v in enumerate(cat_counts):
    axes[0].text(v + 20, i, str(v), va="center", fontweight="bold")

# 3b – Conservation status distribution
status_counts = species["conservation_status"].value_counts()
status_counts.plot.bar(ax=axes[1], color=sns.color_palette("rocket", len(status_counts)))
axes[1].set_title("Species by Conservation Status")
axes[1].set_ylabel("Count")
axes[1].tick_params(axis="x", rotation=30)
for i, v in enumerate(status_counts):
    axes[1].text(i, v + 30, str(v), ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("01_category_conservation_overview.png", bbox_inches="tight")
plt.show()

# ── 4. Conservation status breakdown by category (stacked %) ────────────────
ct = pd.crosstab(species["category"], species["conservation_status"])
ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(14, 6))
ct_pct.plot.bar(stacked=True, ax=ax, colormap="Set2", edgecolor="white")
ax.set_title("Conservation Status Composition by Category (%)")
ax.set_ylabel("Percentage")
ax.set_xlabel("")
ax.legend(title="Status", bbox_to_anchor=(1.02, 1), loc="upper left")
ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("02_conservation_by_category_pct.png", bbox_inches="tight")
plt.show()

# ── 5. Which categories are most at-risk? ──────────────────────────────────
at_risk = species[species["conservation_status"] != "No Concern"]
risk_cat = at_risk.groupby("category")["conservation_status"].value_counts().unstack(fill_value=0)
risk_cat["total_at_risk"] = risk_cat.sum(axis=1)
risk_cat = risk_cat.sort_values("total_at_risk", ascending=False)

print("\n── At-risk species count by category ──")
print(risk_cat)

fig, ax = plt.subplots(figsize=(10, 5))
risk_cols = [c for c in risk_cat.columns if c != "total_at_risk"]
risk_cat[risk_cols].plot.bar(stacked=True, ax=ax, colormap="OrRd", edgecolor="white")
ax.set_title("At-Risk Species Count by Category")
ax.set_ylabel("Count")
ax.legend(title="Status", bbox_to_anchor=(1.02, 1), loc="upper left")
ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("03_at_risk_by_category.png", bbox_inches="tight")
plt.show()

# ── 6. Observation distribution by park ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Box plot
sns.boxplot(data=merged, x="park_name", y="observations", ax=axes[0],
            palette="coolwarm", hue="park_name", legend=False)
axes[0].set_title("Observation Distribution by Park")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=15)

# Violin plot
sns.violinplot(data=merged, x="park_name", y="observations", ax=axes[1],
               palette="coolwarm", hue="park_name", legend=False, inner="quartile")
axes[1].set_title("Observation Density by Park")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("04_observations_by_park.png", bbox_inches="tight")
plt.show()

# ── 7. Total & mean observations per park per category ──────────────────────
park_cat = merged.groupby(["park_name", "category"])["observations"].agg(["sum", "mean", "count"])
park_cat = park_cat.reset_index()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

pivot_sum = park_cat.pivot(index="category", columns="park_name", values="sum")
pivot_sum.plot.bar(ax=axes[0], colormap="tab10", edgecolor="white")
axes[0].set_title("Total Observations by Category & Park")
axes[0].set_ylabel("Total Observations")
axes[0].tick_params(axis="x", rotation=30)
axes[0].legend(title="Park", fontsize=8)

pivot_mean = park_cat.pivot(index="category", columns="park_name", values="mean")
pivot_mean.plot.bar(ax=axes[1], colormap="tab10", edgecolor="white")
axes[1].set_title("Mean Observations per Species by Category & Park")
axes[1].set_ylabel("Mean Observations")
axes[1].tick_params(axis="x", rotation=30)
axes[1].legend(title="Park", fontsize=8)

plt.tight_layout()
plt.savefig("05_observations_by_category_park.png", bbox_inches="tight")
plt.show()

# ── 8. Heatmap: mean observations (park × category) ────────────────────────
heatmap_data = merged.groupby(["park_name", "category"])["observations"].mean().unstack()

fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="YlOrRd",
            linewidths=0.5, ax=ax)
ax.set_title("Mean Observations Heatmap (Park × Category)")
ax.set_ylabel("")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig("06_heatmap_park_category.png", bbox_inches="tight")
plt.show()

# ── 9. Conservation status vs observation count ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

status_order = ["No Concern", "Species of Concern", "Threatened", "Endangered", "In Recovery"]
merged["conservation_status"] = pd.Categorical(
    merged["conservation_status"], categories=status_order, ordered=True
)

sns.boxplot(data=merged, x="conservation_status", y="observations",
            ax=axes[0], palette="RdYlGn_r", order=status_order,
            hue="conservation_status", legend=False)
axes[0].set_title("Observations by Conservation Status")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=20)

status_mean = merged.groupby("conservation_status")["observations"].mean().reindex(status_order)
status_mean.plot.bar(ax=axes[1], color=sns.color_palette("RdYlGn_r", len(status_order)),
                     edgecolor="black")
axes[1].set_title("Mean Observations by Conservation Status")
axes[1].set_ylabel("Mean Observations")
axes[1].tick_params(axis="x", rotation=20)
for i, v in enumerate(status_mean):
    axes[1].text(i, v + 1, f"{v:.1f}", ha="center", fontweight="bold", fontsize=9)

plt.tight_layout()
plt.savefig("07_conservation_vs_observations.png", bbox_inches="tight")
plt.show()

# ── 10. Top 20 most-observed species ────────────────────────────────────────
top20 = (merged.groupby(["scientific_name", "category", "conservation_status"])["observations"]
         .sum()
         .reset_index()
         .nlargest(20, "observations"))

fig, ax = plt.subplots(figsize=(12, 8))
palette = {"No Concern": "#2ecc71", "Species of Concern": "#f39c12",
           "Threatened": "#e74c3c", "Endangered": "#8e44ad", "In Recovery": "#3498db"}
bars = ax.barh(top20["scientific_name"], top20["observations"],
               color=[palette.get(s, "#95a5a6") for s in top20["conservation_status"]],
               edgecolor="white")
ax.set_title("Top 20 Most-Observed Species (Total Across All Parks)")
ax.set_xlabel("Total Observations")
ax.invert_yaxis()

# Legend
from matplotlib.patches import Patch
handles = [Patch(facecolor=c, label=l) for l, c in palette.items()
           if l in top20["conservation_status"].values]
ax.legend(handles=handles, title="Status", loc="lower right")

plt.tight_layout()
plt.savefig("08_top20_species.png", bbox_inches="tight")
plt.show()

# ── 11. Endangered & Threatened species deep-dive ──────────────────────────
endangered = merged[merged["conservation_status"].isin(["Endangered", "Threatened"])]
print("\n── Endangered & Threatened species ──")
summary_en = (endangered.groupby(["scientific_name", "category", "conservation_status"])
              .agg(total_obs=("observations", "sum"),
                   parks_seen=("park_name", "nunique"))
              .reset_index()
              .sort_values("total_obs", ascending=False))
print(summary_en.to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 7))
colors_en = {"Endangered": "#e74c3c", "Threatened": "#f39c12"}
ax.barh(summary_en["scientific_name"],
        summary_en["total_obs"],
        color=[colors_en[s] for s in summary_en["conservation_status"]],
        edgecolor="white")
ax.set_title("Total Observations — Endangered & Threatened Species")
ax.set_xlabel("Total Observations")
ax.invert_yaxis()
handles = [Patch(facecolor=c, label=l) for l, c in colors_en.items()]
ax.legend(handles=handles, title="Status")
plt.tight_layout()
plt.savefig("09_endangered_threatened.png", bbox_inches="tight")
plt.show()

# ── 12. Observation distribution histograms per category ────────────────────
categories = merged["category"].unique()
n = len(categories)
cols = 3
rows = int(np.ceil(n / cols))

fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
axes = axes.flatten()
for i, cat in enumerate(sorted(categories)):
    subset = merged[merged["category"] == cat]["observations"]
    axes[i].hist(subset, bins=30, color=sns.color_palette("husl", n)[i],
                 edgecolor="white", alpha=0.85)
    axes[i].set_title(f"{cat} (n={len(subset)})")
    axes[i].set_xlabel("Observations")
    axes[i].set_ylabel("Frequency")
    axes[i].axvline(subset.mean(), color="red", linestyle="--", label=f"Mean={subset.mean():.0f}")
    axes[i].legend(fontsize=8)
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle("Observation Frequency Distributions by Category", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("10_observation_histograms.png", bbox_inches="tight")
plt.show()

# ── 13. Correlation: species count vs total observations per park ───────────
park_stats = merged.groupby("park_name").agg(
    species_count=("scientific_name", "nunique"),
    total_obs=("observations", "sum"),
    mean_obs=("observations", "mean")
).reset_index()

print("\n── Park-level summary ──")
print(park_stats.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=park_stats, x="species_count", y="total_obs",
                size="mean_obs", sizes=(100, 600), hue="park_name",
                ax=ax, legend="brief")
for _, row in park_stats.iterrows():
    ax.annotate(row["park_name"].replace(" National Park", ""),
                (row["species_count"], row["total_obs"]),
                textcoords="offset points", xytext=(8, 8), fontsize=9)
ax.set_title("Species Richness vs Total Observations by Park")
ax.set_xlabel("Unique Species Count")
ax.set_ylabel("Total Observations")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig("11_species_vs_observations_park.png", bbox_inches="tight")
plt.show()

# ── 14. Chi-squared test: is conservation status independent of category? ──
ct_chi = pd.crosstab(species["category"],
                      species["conservation_status"].apply(
                          lambda x: "At Risk" if x != "No Concern" else "No Concern"))
chi2, p, dof, expected = stats.chi2_contingency(ct_chi)
print("\n── Chi-Squared Test: Conservation Status × Category ──")
print(f"  χ² = {chi2:.2f},  p-value = {p:.4e},  dof = {dof}")
print("  → Statistically significant" if p < 0.05 else "  → Not significant")

# ── 15. Kruskal-Wallis: do observation counts differ by conservation status?
groups = [g["observations"].values for _, g in merged.groupby("conservation_status")]
kw_stat, kw_p = stats.kruskal(*groups)
print("\n── Kruskal-Wallis Test: Observations across Conservation Statuses ──")
print(f"  H = {kw_stat:.2f},  p-value = {kw_p:.4e}")
print("  → Statistically significant" if kw_p < 0.05 else "  → Not significant")

# ── 16. ANOVA: do observation counts differ by park? ────────────────────────
park_groups = [g["observations"].values for _, g in merged.groupby("park_name")]
f_stat, f_p = stats.f_oneway(*park_groups)
print("\n── One-Way ANOVA: Observations across Parks ──")
print(f"  F = {f_stat:.2f},  p-value = {f_p:.4e}")
print("  → Statistically significant" if f_p < 0.05 else "  → Not significant")

# ── 17. Pairwise park comparison (Mann-Whitney U) ──────────────────────────
parks = merged["park_name"].unique()
print("\n── Pairwise Mann-Whitney U Tests (Park Observations) ──")
for i in range(len(parks)):
    for j in range(i + 1, len(parks)):
        g1 = merged[merged["park_name"] == parks[i]]["observations"]
        g2 = merged[merged["park_name"] == parks[j]]["observations"]
        u_stat, u_p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        sig = "***" if u_p < 0.001 else ("**" if u_p < 0.01 else ("*" if u_p < 0.05 else "ns"))
        name1 = parks[i].replace(" National Park", "")
        name2 = parks[j].replace(" National Park", "")
        print(f"  {name1} vs {name2}: U={u_stat:.0f}, p={u_p:.4e} {sig}")

# ── 18. At-risk proportion by park ─────────────────────────────────────────
risk_park = (merged.groupby("park_name")
             .apply(lambda df: (df["conservation_status"] != "No Concern").mean() * 100,
                    include_groups=False)
             .reset_index(name="at_risk_pct"))

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(risk_park["park_name"], risk_park["at_risk_pct"],
              color=sns.color_palette("flare", len(risk_park)), edgecolor="black")
ax.set_title("Percentage of At-Risk Species Observations by Park")
ax.set_ylabel("At-Risk %")
ax.tick_params(axis="x", rotation=15)
for bar, v in zip(bars, risk_park["at_risk_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{v:.1f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("12_at_risk_pct_by_park.png", bbox_inches="tight")
plt.show()

# ── 19. Pair-plot of observation stats by category ──────────────────────────
cat_park_stats = (merged.groupby(["category", "park_name"])
                  .agg(total=("observations", "sum"),
                       mean=("observations", "mean"),
                       std=("observations", "std"),
                       count=("scientific_name", "nunique"))
                  .reset_index())

g = sns.pairplot(cat_park_stats, hue="category", vars=["total", "mean", "std", "count"],
                 palette="husl", diag_kind="kde", plot_kws={"alpha": 0.7})
g.figure.suptitle("Pair-Plot: Observation Statistics by Category", y=1.02)
g.savefig("13_pairplot_category_stats.png", bbox_inches="tight")
plt.show()

# ── 20. Summary dashboard ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 20a – Pie: species by category
species["category"].value_counts().plot.pie(
    ax=axes[0, 0], autopct="%1.1f%%", colors=sns.color_palette("pastel"),
    startangle=140, pctdistance=0.82)
axes[0, 0].set_title("Species by Category")
axes[0, 0].set_ylabel("")

# 20b – At-risk pie
risk_labels = species["conservation_status"].value_counts()
risk_labels.plot.pie(ax=axes[0, 1], autopct="%1.1f%%",
                     colors=sns.color_palette("Set2"), startangle=140,
                     pctdistance=0.82)
axes[0, 1].set_title("Conservation Status Distribution")
axes[0, 1].set_ylabel("")

# 20c – Total observations per park
park_totals = merged.groupby("park_name")["observations"].sum().sort_values()
park_totals.plot.barh(ax=axes[1, 0], color=sns.color_palette("mako", len(park_totals)),
                      edgecolor="white")
axes[1, 0].set_title("Total Observations by Park")
axes[1, 0].set_xlabel("Observations")
for i, v in enumerate(park_totals):
    axes[1, 0].text(v + 500, i, f"{v:,}", va="center", fontsize=9)

# 20d – Mean observation by category
cat_mean = merged.groupby("category")["observations"].mean().sort_values()
cat_mean.plot.barh(ax=axes[1, 1], color=sns.color_palette("flare", len(cat_mean)),
                   edgecolor="white")
axes[1, 1].set_title("Mean Observations per Species by Category")
axes[1, 1].set_xlabel("Mean Observations")
for i, v in enumerate(cat_mean):
    axes[1, 1].text(v + 1, i, f"{v:.1f}", va="center", fontsize=9)

plt.suptitle("Biodiversity Dashboard", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("14_summary_dashboard.png", bbox_inches="tight")
plt.show()

print("\n" + "=" * 60)
print("EDA COMPLETE — 14 figures saved to disk.")
print("=" * 60)
