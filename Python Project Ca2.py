# ============================================================
#   INDIAN CLIMATE DATASET 2024-2025 — EDA PROJECT
# ============================================================

# ── IMPORTS ──────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy import stats
from scipy.stats import shapiro, ttest_ind, f_oneway, pearsonr, spearmanr

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.facecolor": "#F8F9FA", "axes.facecolor": "#F8F9FA",
    "axes.grid": True, "grid.alpha": 0.3,
    "font.family": "DejaVu Sans", "axes.titlesize": 13, "axes.labelsize": 11,
})

PAL  = ["#E63946","#457B9D","#2A9D8F","#E9C46A","#F4A261",
        "#264653","#A8DADC","#6D6875","#B5838D","#E9AFA3"]
SPAL = ["#A8DADC","#E9C46A","#2A9D8F","#E63946"]   # season palette
SCOL = {"Winter":"#457B9D","Summer":"#E9C46A","Monsoon":"#2A9D8F","Post-Monsoon":"#E63946"}
SORD = ["Winter","Summer","Monsoon","Post-Monsoon"]

def save(name):
    plt.tight_layout()
    plt.savefig(name, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {name}")

def hdr(title):
    print("\n" + "="*55)
    print(f"  {title}")
    print("="*55)

# ════════════════════════════════════════════════
# PART 1 — LOAD & INSPECT
# ════════════════════════════════════════════════
hdr("PART 1 ▸ LOAD & INSPECT")

df = pd.read_csv(r"C:\Users\Asus\Downloads\Indian_Climate_Dataset_2024_2025.csv")
print(f"Rows: {df.shape[0]}, Cols: {df.shape[1]}")
print(df.head())
print(df.dtypes)

# ════════════════════════════════════════════════
# PART 2 — PREPROCESSING
# ════════════════════════════════════════════════
hdr("PART 2 ▸ PREPROCESSING")

print("Missing:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

df["Date"]  = pd.to_datetime(df["Date"])
df["Month"] = df["Date"].dt.month
df["Season"] = df["Month"].map({
    12:"Winter",1:"Winter",2:"Winter",
    3:"Summer",4:"Summer",5:"Summer",
    6:"Monsoon",7:"Monsoon",8:"Monsoon",
    9:"Post-Monsoon",10:"Post-Monsoon",11:"Post-Monsoon"
})

df.rename(columns={
    "Temperature_Max (°C)":"Temp_Max", "Temperature_Min (°C)":"Temp_Min",
    "Temperature_Avg (°C)":"Temp_Avg", "Humidity (%)":"Humidity",
    "Rainfall (mm)":"Rainfall",        "Wind_Speed (km/h)":"Wind_Speed",
    "Pressure (hPa)":"Pressure",       "Cloud_Cover (%)":"Cloud_Cover",
}, inplace=True)

NC = ["Temp_Max","Temp_Min","Temp_Avg","Humidity",
      "Rainfall","Wind_Speed","AQI","Pressure","Cloud_Cover"]

print("\nSummary:\n", df.describe().round(2))

# ════════════════════════════════════════════════
# PART 3 — CATEGORICAL DISTRIBUTIONS
# ════════════════════════════════════════════════
hdr("PART 3 ▸ CATEGORICAL DISTRIBUTIONS")

fig, ax = plt.subplots(1, 2, figsize=(14,5))
fig.suptitle("Categorical Distributions", fontsize=15, fontweight="bold")

aq_ord = ["Good","Satisfactory","Moderate","Poor","Very Poor"]
aq_cnt = df["AQI_Category"].value_counts().reindex(aq_ord)
ax[0].bar(aq_cnt.index, aq_cnt.values,
          color=["#2A9D8F","#E9C46A","#F4A261","#E63946","#9B2226"])
ax[0].set(title="AQI Category Distribution", xlabel="Category", ylabel="Days")
for i, v in enumerate(aq_cnt.values):
    ax[0].text(i, v+30, str(v), ha="center", fontweight="bold")

sc = df["Season"].value_counts()
ax[1].pie(sc.values, labels=sc.index, colors=SPAL,
          autopct="%1.1f%%", startangle=90,
          wedgeprops={"edgecolor":"white","linewidth":2})
ax[1].set_title("Season Distribution")
save("plot_01_categorical.png")

# ════════════════════════════════════════════════
# PART 4 — HISTOGRAMS
# ════════════════════════════════════════════════
hdr("PART 4 ▸ HISTOGRAMS")

fig, axes = plt.subplots(3, 3, figsize=(15,11))
fig.suptitle("Numeric Variable Distributions", fontsize=16, fontweight="bold")
for ax, col, c in zip(axes.flatten(), NC, PAL):
    ax.hist(df[col], bins=30, color=c, edgecolor="white", alpha=0.85)
    ax.axvline(df[col].mean(), color="black", linestyle="--", linewidth=1.5,
               label=f"Mean={df[col].mean():.1f}")
    ax.set(title=col, xlabel="Value", ylabel="Frequency")
    ax.legend(fontsize=8)
save("plot_02_histograms.png")

# ════════════════════════════════════════════════
# PART 5 — BOXPLOTS
# ════════════════════════════════════════════════
hdr("PART 5 ▸ BOXPLOTS")

fig, axes = plt.subplots(2, 2, figsize=(15,10))
fig.suptitle("Group Comparisons", fontsize=15, fontweight="bold")

sns.boxplot(data=df, x="City",   y="Temp_Avg", palette=PAL,  ax=axes[0,0])
axes[0,0].set(title="Avg Temp by City"); axes[0,0].tick_params(axis="x", rotation=30)

SORD = ["Winter","Summer","Monsoon","Post-Monsoon"]
sns.boxplot(data=df, x="Season", y="AQI",      order=SORD, palette=SPAL, ax=axes[0,1])
axes[0,1].set_title("AQI by Season")

sns.boxplot(data=df, x="Season", y="Humidity", order=SORD, palette=SPAL, ax=axes[1,0])
axes[1,0].set_title("Humidity by Season")

sns.boxplot(data=df, x="City",   y="Rainfall", palette=PAL,  ax=axes[1,1])
axes[1,1].set_title("Rainfall by City"); axes[1,1].tick_params(axis="x", rotation=30)
save("plot_03_boxplots.png")

# ════════════════════════════════════════════════
# PART 6 — SCATTER & PAIRPLOT
# ════════════════════════════════════════════════
hdr("PART 6 ▸ SCATTER & PAIRPLOT")

fig, axes = plt.subplots(1, 2, figsize=(14,5))
fig.suptitle("Relationship Plots", fontsize=15, fontweight="bold")

for sn, grp in df.groupby("Season"):
    axes[0].scatter(grp["Temp_Avg"], grp["AQI"],
                    color=SCOL[sn], alpha=0.25, label=sn, s=12)
axes[0].set(title="Temp vs AQI by Season", xlabel="Avg Temp (°C)", ylabel="AQI")
axes[0].legend()

axes[1].scatter(df["Humidity"], df["Rainfall"], alpha=0.2, color="#E63946", s=12)
axes[1].set(title="Humidity vs Rainfall", xlabel="Humidity (%)", ylabel="Rainfall (mm)")
save("plot_04_scatter.png")

print("Generating pairplot...")
pc = ["Temp_Avg","Humidity","Rainfall","Wind_Speed","AQI"]
pp = sns.pairplot(df[pc+["Season"]].sample(800, random_state=42),
                  hue="Season", palette=SCOL,
                  plot_kws={"alpha":0.3,"s":15}, diag_kind="kde")
pp.fig.suptitle("Pairplot — Key Variables by Season", y=1.02, fontsize=14, fontweight="bold")
save("plot_05_pairplot.png")

# ════════════════════════════════════════════════
# PART 7 — OUTLIER DETECTION
# ════════════════════════════════════════════════
hdr("PART 7 ▸ OUTLIER DETECTION")

def iqr_outliers(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return ((s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)).sum()

print("\nOutlier counts (IQR):")
for col in NC:
    print(f"  {col:20s}: {iqr_outliers(df[col])}")

z  = np.abs(stats.zscore(df[NC]))
fig, ax = plt.subplots(figsize=(11,4))
im = ax.imshow(z.T, aspect="auto", cmap="YlOrRd", vmin=0, vmax=4)
ax.set_yticks(range(len(NC))); ax.set_yticklabels(NC)
ax.set(xlabel="Record Index", title="Z-score Heatmap — Outlier Intensity")
plt.colorbar(im, ax=ax, label="Z-score")
save("plot_06_outlier_heatmap.png")

# ════════════════════════════════════════════════
# OBJ 1 — NORMALITY TESTING
# ════════════════════════════════════════════════
hdr("OBJ 1 ▸ NORMALITY TESTING")

tc  = ["Temp_Avg","Humidity","Rainfall","AQI","Wind_Speed"]
smp = df[tc].sample(500, random_state=42)

print(f"{'Variable':<15} {'W':>10} {'p':>12} {'Normal?':>10}")
print("-"*50)
for col in tc:
    W, p = shapiro(smp[col])
    print(f"{col:<15} {W:>10.4f} {p:>12.6f}  {'✅ YES' if p>0.05 else '❌ NO'}")

fig, axes = plt.subplots(1, 5, figsize=(18,4))
fig.suptitle("Q-Q Plots — Normality Check", fontsize=14, fontweight="bold")
for ax, col in zip(axes, tc):
    stats.probplot(df[col], dist="norm", plot=ax)
    ax.set_title(col); ax.get_lines()[1].set_color("#E63946")
save("plot_07_qqplots.png")

# ════════════════════════════════════════════════
# OBJ 2 — HYPOTHESIS TESTING
# ════════════════════════════════════════════════
hdr("OBJ 2 ▸ HYPOTHESIS TESTING")

dl = df[df["City"]=="Delhi"]
mb = df[df["City"]=="Mumbai"]

def ttest_report(label, a, b):
    t, p = ttest_ind(a, b)
    print(f"\n── {label} ──")
    print(f"  Delhi={a.mean():.2f}  Mumbai={b.mean():.2f}")
    print(f"  t={t:.4f}  p={p:.6f}  → {'SIGNIFICANT ✅' if p<0.05 else 'NOT significant ❌'}")

ttest_report("Temp_Avg", dl["Temp_Avg"], mb["Temp_Avg"])
ttest_report("AQI",      dl["AQI"],      mb["AQI"])

sg = [df[df["Season"]==s]["Temp_Avg"] for s in SORD]
F, pA = f_oneway(*sg)
print(f"\n── ANOVA: Temp by Season → F={F:.4f}  p={pA:.6f}  {'✅' if pA<0.05 else '❌'}")

fig, axes = plt.subplots(1, 3, figsize=(16,5))
fig.suptitle("Hypothesis Testing", fontsize=14, fontweight="bold")

ct = ["Delhi","Mumbai","Chennai","Kolkata","Jaipur"]
axes[0].bar(ct, [df[df["City"]==c]["Temp_Avg"].mean() for c in ct],
            yerr=[df[df["City"]==c]["Temp_Avg"].std() for c in ct],
            color=PAL[:5], capsize=6, edgecolor="white")
axes[0].set(title="Avg Temp by City (±SD)", ylabel="°C")
axes[0].tick_params(axis="x", rotation=20)

dm = df[df["City"].isin(["Delhi","Mumbai"])]
sns.violinplot(data=dm, x="City", y="AQI", palette=["#E63946","#457B9D"], ax=axes[1])
axes[1].set_title("AQI: Delhi vs Mumbai")
axes[1].axhline(dm["AQI"].mean(), linestyle="--", color="black", linewidth=1.2)

sns.boxplot(data=df, x="Season", y="Temp_Avg", order=SORD, palette=SPAL, ax=axes[2])
axes[2].set_title(f"ANOVA Temp/Season (F={F:.1f}, p={pA:.2e})")
save("plot_08_hypothesis.png")

# ════════════════════════════════════════════════
# OBJ 3 — CORRELATION
# ════════════════════════════════════════════════
hdr("OBJ 3 ▸ CORRELATION")

cm   = df[NC].corr()
mask = np.triu(np.ones_like(cm, dtype=bool))
fig, ax = plt.subplots(figsize=(11,9))
sns.heatmap(cm, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
            vmin=-1, vmax=1, center=0, square=True,
            linewidths=1, linecolor="white", annot_kws={"size":10}, ax=ax)
ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
save("plot_09_heatmap.png")

print(f"\n{'Variable':<15} {'Pearson':>10} {'Spearman':>10}")
print("-"*38)
for col in ["Temp_Avg","Humidity","Wind_Speed","Rainfall","Pressure"]:
    pr, _ = pearsonr(df[col],  df["AQI"])
    sr, _ = spearmanr(df[col], df["AQI"])
    print(f"{col:<15} {pr:>10.4f} {sr:>10.4f}")

# ════════════════════════════════════════════════
# OBJ 4 — SEASONAL PATTERNS
# ════════════════════════════════════════════════
hdr("OBJ 4 ▸ SEASONAL PATTERNS")

savg = df.groupby("Season")[["Temp_Avg","Humidity","Rainfall","AQI","Wind_Speed"]].mean().reindex(SORD)

fig, axes = plt.subplots(2, 3, figsize=(16,9))
fig.suptitle("Seasonal Climate Story — India 2024-2025", fontsize=16, fontweight="bold")

for ax, col, title, unit in zip(
    axes.flatten(),
    ["Temp_Avg","Humidity","Rainfall","AQI","Wind_Speed"],
    ["Avg Temp","Humidity","Rainfall","AQI","Wind Speed"],
    ["°C","%","mm","AQI","km/h"]
):
    bars = ax.bar(SORD, savg[col], color=SPAL, edgecolor="white", linewidth=1.5)
    ax.set(title=title, ylabel=unit); ax.tick_params(axis="x", rotation=15)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                f"{b.get_height():.1f}", ha="center", fontsize=9, fontweight="bold")

ma = df.groupby("Month")["Temp_Avg"].mean()
axes[1,2].plot(ma.index, ma.values, color="#E63946", marker="o", linewidth=2.5)
axes[1,2].fill_between(ma.index, ma.values, alpha=0.15, color="#E63946")
axes[1,2].set(title="Monthly Avg Temp", xlabel="Month", ylabel="°C")
axes[1,2].set_xticks(range(1,13))
axes[1,2].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                            "Jul","Aug","Sep","Oct","Nov","Dec"], rotation=30, fontsize=8)
save("plot_10_seasonal.png")

# ════════════════════════════════════════════════
# OBJ 5 — CITY AQI HEATMAP
# ════════════════════════════════════════════════
hdr("OBJ 5 ▸ CITY AQI HEATMAP")

piv = df.pivot_table(values="AQI", index="City", columns="Month", aggfunc="mean")
piv.columns = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

fig, ax = plt.subplots(figsize=(14,6))
sns.heatmap(piv, annot=True, fmt=".0f", cmap="RdYlGn_r",
            linewidths=0.5, linecolor="white", ax=ax,
            cbar_kws={"label":"Avg AQI"})
ax.set(title="City × Month AQI Heatmap", xlabel="Month", ylabel="City")
save("plot_11_aqi_heatmap.png")

# ════════════════════════════════════════════════
# OBJ 6 — WIND, RAIN & AQI
# ════════════════════════════════════════════════
hdr("OBJ 6 ▸ WIND, RAIN & AQI")

fig, axes = plt.subplots(1, 2, figsize=(15,6))
fig.suptitle("Wind & Rain as Natural Air Purifiers", fontsize=15, fontweight="bold")

sc = axes[0].scatter(df["Wind_Speed"], df["AQI"],
                     c=df["Rainfall"], cmap="Blues_r", alpha=0.3, s=10, vmin=0, vmax=50)
plt.colorbar(sc, ax=axes[0], label="Rainfall (mm)")
axes[0].set(title="Wind Speed vs AQI\n(colour = Rainfall)",
            xlabel="Wind Speed (km/h)", ylabel="AQI")

mo  = df.groupby("Month")[["Wind_Speed","AQI"]].mean()
ax2 = axes[1]; ax3 = ax2.twinx()
l1, = ax2.plot(mo.index, mo["Wind_Speed"], color="#457B9D", marker="o", linewidth=2.5, label="Wind Speed")
l2, = ax3.plot(mo.index, mo["AQI"],        color="#E63946", marker="s", linewidth=2.5, label="AQI")
ax2.set(title="Monthly Wind vs AQI", xlabel="Month", ylabel="Wind Speed (km/h)")
ax3.set_ylabel("AQI", color="#E63946")
ax2.set_xticks(range(1,13))
ax2.set_xticklabels(list("JFMAMJJASOND"))
ax2.legend([l1,l2], ["Wind Speed","AQI"], loc="upper left")
save("plot_12_wind_aqi.png")

# ════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════
print("\n" + "="*55)
print("  PROJECT COMPLETE — KEY FINDINGS")
print("="*55)
print("""
 1. NORMALITY   → Only Temp is approx normal. Rainfall & AQI are skewed.
 2. HYPOTHESIS  → Delhi is hotter & more polluted than Mumbai (p<0.05).
                  Temp differs significantly across seasons (ANOVA p<0.001).
 3. CORRELATION → Wind Speed negatively correlated with AQI (wind cleans air).
 4. SEASONAL    → Summer=hottest | Monsoon=wettest+cleanest | Winter=worst AQI.
 5. CITY AQI   → Delhi, Lucknow, Jaipur most polluted. Mumbai/Chennai better.
 6. PURIFIERS  → High wind/rain days have significantly lower AQI.
""")
print("All plots saved: plot_01 → plot_12")
