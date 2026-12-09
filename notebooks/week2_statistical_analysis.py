# %% [markdown]
# # Week 2: HR Statistical Analysis & Trend Identification
# **Dataset:** HR Employee Attrition & Performance Dataset (1,470 records × 35 attributes)
# **Objective:** Execute comprehensive descriptive statistics, normality diagnostics,
# multi-dimensional visualizations, correlation analysis, and formal parametric &
# non-parametric hypothesis testing with effect sizes to generate actionable HR insights.

# %%
import os
import sys
import warnings
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib

# Prevent blocking popup windows when running as a .py script
IN_JUPYTER = "ipykernel" in sys.modules
if not IN_JUPYTER:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Automatic path resolution (works from Week2/ or Week2/notebooks/)
if "__file__" in globals():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "notebooks" else SCRIPT_DIR
else:
    CWD = os.getcwd()
    BASE_DIR = os.path.dirname(CWD) if os.path.basename(CWD) == "notebooks" else CWD

DATA_PATH = os.path.join(BASE_DIR, "data", "HR_Employee_Dataset.csv")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Global styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.edgecolor": "#CBD5E0",
    "axes.linewidth": 0.8,
    "font.size": 10
})

def save_and_finish(fig, filename):
    """Save chart at 300 DPI and display inline in Jupyter, or close cleanly in .py."""
    out_path = os.path.join(CHARTS_DIR, filename)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if IN_JUPYTER:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved chart: {out_path}")

# %% [markdown]
# ## Step 1: Data Loading, Quality Audit & Feature Engineering
# Audit dimensions, missing values, duplicates, and drop zero-variance constant features
# (`EmployeeCount`, `Over18`, `StandardHours`) that carry no analytical information.

# %%
df = pd.read_csv(DATA_PATH)
print(f"Raw Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Missing Values: {df.isnull().sum().sum()} | Exact Duplicates: {df.duplicated().sum()}")

# Identify and drop zero-variance columns
zero_var_cols = [c for c in df.columns if df[c].nunique() <= 1]
print(f"Zero-Variance Columns Dropped: {zero_var_cols}")
df_clean = df.drop(columns=zero_var_cols).copy()

# Analytical feature engineering
df_clean["Attrition_Flag"] = (df_clean["Attrition"] == "Yes").astype(int)
df_clean["Age_Group"] = pd.cut(
    df_clean["Age"], bins=[17, 25, 35, 45, 65],
    labels=["18–25", "26–35", "36–45", "46–60"]
)
df_clean["Tenure_Bracket"] = pd.cut(
    df_clean["YearsAtCompany"], bins=[-1, 1, 4, 9, 45],
    labels=["0–1 yr", "2–4 yrs", "5–9 yrs", "10+ yrs"]
)
df_clean["Income_Band"] = pd.cut(
    df_clean["MonthlyIncome"], bins=[0, 3000, 6000, 10000, 25000],
    labels=["<$3K", "$3K–$6K", "$6K–$10K", ">$10K"]
)

print(f"Analytical Shape: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns")
print(f"Overall Attrition Rate: {df_clean['Attrition_Flag'].mean() * 100:.2f}% "
      f"({df_clean['Attrition_Flag'].sum()} Yes / {(df_clean['Attrition_Flag'] == 0).sum()} No)\n")

# %% [markdown]
# ## Step 2: Comprehensive Descriptive Statistics & Normality Diagnostics
# Calculate Mean, Median, Mode, Std Dev, Variance, IQR, Coefficient of Variation (CV%),
# Skewness, Kurtosis, and Shapiro-Wilk Normality Tests across 15 key numerical attributes.

# %%
key_num_cols = [
    "Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    "DistanceFromHome", "PercentSalaryHike", "PerformanceRating",
    "JobLevel", "JobSatisfaction", "EnvironmentSatisfaction",
    "WorkLifeBalance", "StockOptionLevel"
]

desc_rows = []
for col in key_num_cols:
    s = df_clean[col]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    sw_w, sw_p = stats.shapiro(s)
    desc_rows.append({
        "Variable": col,
        "Count": int(s.count()),
        "Mean": round(s.mean(), 2),
        "Median": round(s.median(), 2),
        "Mode": round(s.mode().iloc[0], 2),
        "Std_Dev": round(s.std(), 2),
        "Variance": round(s.var(), 2),
        "Min": round(s.min(), 2),
        "Q1_25%": round(q1, 2),
        "Q3_75%": round(q3, 2),
        "IQR": round(q3 - q1, 2),
        "Max": round(s.max(), 2),
        "CV_%": round((s.std() / s.mean()) * 100, 2),
        "Skewness": round(s.skew(), 4),
        "Kurtosis": round(s.kurt(), 4),
        "Shapiro_W": round(sw_w, 4),
        "Shapiro_p": round(sw_p, 6),
        "Normal_at_0.05": "Yes" if sw_p >= 0.05 else "No"
    })

desc_df = pd.DataFrame(desc_rows)
print("=== DESCRIPTIVE STATISTICS & NORMALITY CHECK ===")
print(desc_df[["Variable", "Mean", "Median", "Std_Dev", "IQR", "CV_%", "Skewness", "Shapiro_p"]].to_string(index=False))

# %%
# Segmented Summaries: Department, JobRole, and Attrition Status
dept_summary = df_clean.groupby("Department").agg(
    Headcount=("EmployeeNumber", "count"),
    Avg_Age=("Age", "mean"),
    Mean_Income=("MonthlyIncome", "mean"),
    Median_Income=("MonthlyIncome", "median"),
    Avg_Tenure=("YearsAtCompany", "mean"),
    Avg_Perf=("PerformanceRating", "mean"),
    OverTime_Pct=("OverTime", lambda x: (x == "Yes").mean() * 100),
    Attrition_Count=("Attrition_Flag", "sum"),
    Attrition_Rate_Pct=("Attrition_Flag", lambda x: x.mean() * 100)
).round(2).reset_index().sort_values("Attrition_Rate_Pct", ascending=False)

role_summary = df_clean.groupby("JobRole").agg(
    Headcount=("EmployeeNumber", "count"),
    Mean_Income=("MonthlyIncome", "mean"),
    Median_Income=("MonthlyIncome", "median"),
    Avg_Tenure=("YearsAtCompany", "mean"),
    Avg_JobLevel=("JobLevel", "mean"),
    OverTime_Pct=("OverTime", lambda x: (x == "Yes").mean() * 100),
    Attrition_Count=("Attrition_Flag", "sum"),
    Attrition_Rate_Pct=("Attrition_Flag", lambda x: x.mean() * 100)
).round(2).reset_index().sort_values("Attrition_Rate_Pct", ascending=False)

attr_summary = df_clean.groupby("Attrition").agg(
    Headcount=("EmployeeNumber", "count"),
    Mean_Age=("Age", "mean"),
    Mean_Income=("MonthlyIncome", "mean"),
    Median_Income=("MonthlyIncome", "median"),
    Mean_TotalExp=("TotalWorkingYears", "mean"),
    Mean_Tenure=("YearsAtCompany", "mean"),
    Mean_Distance=("DistanceFromHome", "mean"),
    Mean_JobSat=("JobSatisfaction", "mean"),
    Mean_EnvSat=("EnvironmentSatisfaction", "mean"),
    Mean_Perf=("PerformanceRating", "mean")
).round(2).reset_index()

print("\n=== DEPARTMENT SUMMARY ===")
print(dept_summary.to_string(index=False))
print("\n=== JOB ROLE SUMMARY (SORTED BY ATTRITION RISK) ===")
print(role_summary.to_string(index=False))

# %% [markdown]
# ## Step 3: Correlation Analysis (Pearson r & Spearman rho with Exact p-values)

# %%
corr_cols = [
    "Age", "MonthlyIncome", "JobLevel", "TotalWorkingYears", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    "PercentSalaryHike", "PerformanceRating", "DistanceFromHome",
    "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
    "StockOptionLevel", "Attrition_Flag"
]

pearson_corr = df_clean[corr_cols].corr(method="pearson").round(4)
spearman_corr = df_clean[corr_cols].corr(method="spearman").round(4)

corr_pairs = []
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        c1, c2 = corr_cols[i], corr_cols[j]
        r_val, r_p = stats.pearsonr(df_clean[c1], df_clean[c2])
        rho_val, rho_p = stats.spearmanr(df_clean[c1], df_clean[c2])
        corr_pairs.append({
            "Variable_1": c1,
            "Variable_2": c2,
            "Pearson_r": round(r_val, 4),
            "Pearson_p": round(r_p, 6),
            "Spearman_rho": round(rho_val, 4),
            "Spearman_p": round(rho_p, 6),
            "Significant_0.05": "Yes" if (r_p < 0.05 or rho_p < 0.05) else "No"
        })

corr_pairs_df = pd.DataFrame(corr_pairs).sort_values(
    by="Pearson_r", key=lambda s: s.abs(), ascending=False
).reset_index(drop=True)

print("\n=== TOP 12 STRONGEST CORRELATIONS ===")
print(corr_pairs_df.head(12).to_string(index=False))

# %% [markdown]
# ## Step 4: Inferential Statistics & Formal Hypothesis Testing (alpha = 0.05)
# Because Shapiro-Wilk rejects normality across numerical features (p < 0.05),
# we pair every parametric test with its non-parametric counterpart and report effect sizes.

# %%
test_results = []

# 4.1 Two-Group Tests: Attrition (Yes vs No)
t_test_cols = [
    "MonthlyIncome", "Age", "TotalWorkingYears", "YearsAtCompany",
    "YearsInCurrentRole", "YearsWithCurrManager", "DistanceFromHome",
    "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
    "StockOptionLevel", "PercentSalaryHike", "PerformanceRating"
]

for col in t_test_cols:
    g_yes = df_clean[df_clean["Attrition"] == "Yes"][col]
    g_no = df_clean[df_clean["Attrition"] == "No"][col]
    t_stat, t_p = stats.ttest_ind(g_yes, g_no, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(g_yes, g_no, alternative="two-sided")
    pooled_sd = np.sqrt(
        ((len(g_yes) - 1) * g_yes.var() + (len(g_no) - 1) * g_no.var())
        / (len(g_yes) + len(g_no) - 2)
    )
    cohens_d = (g_yes.mean() - g_no.mean()) / pooled_sd
    test_results.append({
        "Test_Category": "Two-Group: Attrition (Yes vs No)",
        "Variables": col,
        "Group1_Yes_Mean": round(g_yes.mean(), 2),
        "Group0_No_Mean": round(g_no.mean(), 2),
        "Parametric_Test": "Welch's t-test",
        "Parametric_Stat": round(t_stat, 4),
        "Parametric_p": round(t_p, 6),
        "NonParametric_Test": "Mann-Whitney U",
        "NonParametric_Stat": round(u_stat, 2),
        "NonParametric_p": round(u_p, 6),
        "Effect_Size": f"Cohen's d = {cohens_d:.4f}",
        "Decision_alpha_0.05": "Reject H0 (Significant)" if (t_p < 0.05 and u_p < 0.05) else "Fail to Reject H0"
    })

# 4.2 Multi-Group Tests: One-Way ANOVA & Kruskal-Wallis H
anova_specs = [
    ("Department", "MonthlyIncome"),
    ("JobRole", "MonthlyIncome"),
    ("Education", "MonthlyIncome"),
    ("Department", "JobSatisfaction"),
    ("JobRole", "YearsAtCompany")
]

for group_col, target_col in anova_specs:
    groups = [grp[target_col].values for _, grp in df_clean.groupby(group_col, observed=False)]
    f_stat, f_p = stats.f_oneway(*groups)
    h_stat, h_p = stats.kruskal(*groups)
    grand_mean = df_clean[target_col].mean()
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_total = sum((df_clean[target_col] - grand_mean) ** 2)
    eta_sq = ss_between / ss_total
    test_results.append({
        "Test_Category": f"Multi-Group: By {group_col}",
        "Variables": f"{target_col} ~ {group_col}",
        "Group1_Yes_Mean": np.nan,
        "Group0_No_Mean": np.nan,
        "Parametric_Test": "One-Way ANOVA",
        "Parametric_Stat": round(f_stat, 4),
        "Parametric_p": round(f_p, 6),
        "NonParametric_Test": "Kruskal-Wallis H",
        "NonParametric_Stat": round(h_stat, 4),
        "NonParametric_p": round(h_p, 6),
        "Effect_Size": f"Eta^2 = {eta_sq:.4f}",
        "Decision_alpha_0.05": "Reject H0 (Significant)" if (f_p < 0.05 or h_p < 0.05) else "Fail to Reject H0"
    })

# 4.3 Chi-Square Tests of Independence (Categorical Drivers vs Attrition)
chi_cols = [
    "OverTime", "JobRole", "MaritalStatus", "BusinessTravel",
    "Department", "EducationField", "Gender", "Age_Group",
    "Tenure_Bracket", "Income_Band"
]

for cat_col in chi_cols:
    ct = pd.crosstab(df_clean[cat_col], df_clean["Attrition"])
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n = ct.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    test_results.append({
        "Test_Category": "Categorical Independence",
        "Variables": f"{cat_col} x Attrition",
        "Group1_Yes_Mean": np.nan,
        "Group0_No_Mean": np.nan,
        "Parametric_Test": f"Chi-Square (df={dof})",
        "Parametric_Stat": round(chi2, 4),
        "Parametric_p": round(p_val, 6),
        "NonParametric_Test": "N/A",
        "NonParametric_Stat": np.nan,
        "NonParametric_p": np.nan,
        "Effect_Size": f"Cramer's V = {cramers_v:.4f}",
        "Decision_alpha_0.05": "Reject H0 (Significant)" if p_val < 0.05 else "Fail to Reject H0"
    })

tests_df = pd.DataFrame(test_results)
print("\n=== HYPOTHESIS TESTING SUMMARY (ALPHA = 0.05) ===")
print(tests_df[["Variables", "Parametric_Test", "Parametric_p", "Effect_Size", "Decision_alpha_0.05"]].to_string(index=False))

# %% [markdown]
# ## Step 5: Generate 7 Publication-Quality Visualizations (300 DPI)

# %%
# CHART 1: 2x2 Key Workforce Distributions (Histograms + KDE + Mean/Median)
fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
dist_specs = [
    ("Age", "Employee Age Distribution", "Age (Years)", "#2B6CB0", 20),
    ("MonthlyIncome", "Monthly Income Distribution (Right-Skewed)", "Monthly Income ($)", "#2F855A", 22),
    ("TotalWorkingYears", "Total Career Experience Distribution", "Total Working Years", "#3182CE", 20),
    ("YearsAtCompany", "Company Tenure Distribution", "Years at Company", "#805AD5", 20)
]

for ax, (col, title, xlabel, color, bins) in zip(axes.flat, dist_specs):
    sns.histplot(df_clean[col], bins=bins, kde=True, color=color, edgecolor="white", alpha=0.80, ax=ax)
    mean_v, med_v = df_clean[col].mean(), df_clean[col].median()
    skew_v = df_clean[col].skew()
    ax.axvline(mean_v, color="#E53E3E", linestyle="--", linewidth=1.8, label=f"Mean: {mean_v:,.1f}")
    ax.axvline(med_v, color="#1A202C", linestyle=":", linewidth=2.0, label=f"Median: {med_v:,.1f}")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.set_title(f"{title} (Skew = {skew_v:.2f})", fontsize=11, fontweight="bold", color="#1B365D", pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel("Employee Count", fontsize=9.5)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True, facecolor="white")
    sns.despine(ax=ax)

fig.suptitle("Core Workforce Numerical Distributions & Skewness Diagnostics (N = 1,470)", fontsize=13.5, fontweight="bold", color="#1B365D", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_and_finish(fig, "01_core_distributions.png")

# %%
# CHART 2: Monthly Income Distribution by Job Role & Attrition (Boxplots)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.6, 1]})

role_order = df_clean.groupby("JobRole")["MonthlyIncome"].median().sort_values(ascending=True).index
sns.boxplot(
    data=df_clean, y="JobRole", x="MonthlyIncome", order=role_order,
    hue="JobRole", palette="Blues", legend=False, width=0.6,
    showmeans=True, meanprops={"marker": "D", "markerfacecolor": "#E53E3E", "markeredgecolor": "white", "markersize": 5},
    ax=axes[0]
)
axes[0].set_title("Monthly Income Spread by Job Role (ANOVA F = 810.2, p < 0.0001)", fontsize=11, fontweight="bold", color="#1B365D", pad=8)
axes[0].set_xlabel("Monthly Income ($)", fontsize=9.5)
axes[0].set_ylabel("")
sns.despine(ax=axes[0])

sns.boxplot(
    data=df_clean, x="Attrition", y="MonthlyIncome", order=["No", "Yes"],
    hue="Attrition", palette={"No": "#2B6CB0", "Yes": "#E53E3E"}, legend=False, width=0.45,
    showmeans=True, meanprops={"marker": "D", "markerfacecolor": "#F6E05E", "markeredgecolor": "#1A202C", "markersize": 6},
    ax=axes[1]
)
axes[1].set_title("Monthly Income: Retained vs. Departed\n(Welch t = -7.48, p < 0.0001)", fontsize=11, fontweight="bold", color="#1B365D", pad=8)
axes[1].set_xlabel("Attrition Status", fontsize=9.5)
axes[1].set_ylabel("Monthly Income ($)", fontsize=9.5)
sns.despine(ax=axes[1])

fig.suptitle("Compensation Hierarchy Across Job Roles & Attrition Cohorts", fontsize=13.5, fontweight="bold", color="#1B365D", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.93])
save_and_finish(fig, "02_income_boxplots.png")

# %%
# CHART 3: Annotated Correlation Heatmap (12 Core HR Metrics)
heat_cols = [
    "Age", "MonthlyIncome", "JobLevel", "TotalWorkingYears", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    "PercentSalaryHike", "PerformanceRating", "StockOptionLevel", "Attrition_Flag"
]
nice_names = [
    "Age", "Monthly Income", "Job Level", "Total Exp.", "Years @ Co.",
    "Yrs in Role", "Yrs Since Promo", "Yrs w/ Mgr",
    "% Salary Hike", "Perf. Rating", "Stock Opt.", "Attrition"
]
corr_mat = df_clean[heat_cols].corr(method="pearson")
mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(11.5, 9.2))
sns.heatmap(
    corr_mat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
    vmin=-0.3, vmax=1.0, linewidths=0.6, square=True,
    xticklabels=nice_names, yticklabels=nice_names,
    cbar_kws={"shrink": 0.78, "label": "Pearson Correlation (r)"}, ax=ax
)
ax.set_title("Pearson Correlation Matrix of Key HR Metrics (Lower Triangle)", fontsize=13, fontweight="bold", color="#1B365D", pad=14)
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
fig.tight_layout()
save_and_finish(fig, "03_correlation_heatmap.png")

# %%
# CHART 4: High-Impact Bivariate Relationships (Regression & Performance Analysis)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

# Panel A: TotalWorkingYears vs MonthlyIncome
r1, p1 = stats.pearsonr(df_clean["TotalWorkingYears"], df_clean["MonthlyIncome"])
sns.regplot(
    data=df_clean, x="TotalWorkingYears", y="MonthlyIncome",
    scatter_kws={"alpha": 0.35, "s": 20, "color": "#2B6CB0"},
    line_kws={"color": "#E53E3E", "linewidth": 2.2}, ax=axes[0]
)
axes[0].set_title("Total Experience vs. Monthly Income", fontsize=11, fontweight="bold", color="#1B365D", pad=8)
axes[0].set_xlabel("Total Working Years", fontsize=9.5)
axes[0].set_ylabel("Monthly Income ($)", fontsize=9.5)
axes[0].text(0.04, 0.90, f"r = {r1:.3f} | p < 0.0001", transform=axes[0].transAxes, fontsize=9, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EDF2F7", edgecolor="#CBD5E0"))
sns.despine(ax=axes[0])

# Panel B: PerformanceRating vs PercentSalaryHike (Boxplot + Strip)
r2, p2 = stats.pearsonr(df_clean["PerformanceRating"], df_clean["PercentSalaryHike"])
sns.boxplot(
    data=df_clean, x="PerformanceRating", y="PercentSalaryHike",
    hue="PerformanceRating", palette={3: "#3182CE", 4: "#2F855A"}, legend=False, width=0.45, ax=axes[1]
)
axes[1].set_title("Performance Rating vs. % Salary Hike", fontsize=11, fontweight="bold", color="#1B365D", pad=8)
axes[1].set_xlabel("Performance Rating (3 = Excellent, 4 = Outstanding)", fontsize=9)
axes[1].set_ylabel("Percent Salary Hike (%)", fontsize=9.5)
axes[1].text(0.04, 0.90, f"r = {r2:.3f} | p < 0.0001", transform=axes[1].transAxes, fontsize=9, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EDF2F7", edgecolor="#CBD5E0"))
sns.despine(ax=axes[1])

# Panel C: YearsAtCompany vs MonthlyIncome colored by Attrition
r3, p3 = stats.pearsonr(df_clean["YearsAtCompany"], df_clean["MonthlyIncome"])
sns.scatterplot(
    data=df_clean, x="YearsAtCompany", y="MonthlyIncome", hue="Attrition",
    palette={"No": "#2B6CB0", "Yes": "#E53E3E"}, alpha=0.55, s=26, ax=axes[2]
)
axes[2].set_title("Company Tenure vs. Income by Attrition", fontsize=11, fontweight="bold", color="#1B365D", pad=8)
axes[2].set_xlabel("Years at Company", fontsize=9.5)
axes[2].set_ylabel("Monthly Income ($)", fontsize=9.5)
axes[2].text(0.04, 0.90, f"r = {r3:.3f} | p < 0.0001", transform=axes[2].transAxes, fontsize=9, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EDF2F7", edgecolor="#CBD5E0"))
axes[2].legend(title="Attrition", loc="lower right", fontsize=8.5)
sns.despine(ax=axes[2])

fig.suptitle("Key Bivariate Compensation & Performance Drivers", fontsize=13.5, fontweight="bold", color="#1B365D", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.92])
save_and_finish(fig, "04_bivariate_relationships.png")

# %%
# CHART 5: Primary Categorical Attrition Drivers (OverTime, BusinessTravel, MaritalStatus, Department)
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
org_attr = df_clean["Attrition_Flag"].mean() * 100

cat_panels = [
    ("OverTime", "Attrition Rate by Overtime Status (p < 0.0001)", ["#2B6CB0", "#E53E3E"]),
    ("BusinessTravel", "Attrition Rate by Business Travel (p < 0.0001)", ["#38A169", "#3182CE", "#DD6B20"]),
    ("MaritalStatus", "Attrition Rate by Marital Status (p < 0.0001)", ["#38A169", "#3182CE", "#E53E3E"]),
    ("Department", "Attrition Rate by Department (p = 0.0045)", ["#2B6CB0", "#805AD5", "#DD6B20"])
]

for ax, (col, title, palette) in zip(axes.flat, cat_panels):
    rates = df_clean.groupby(col, observed=False)["Attrition_Flag"].mean().mul(100).sort_values(ascending=True)
    bars = ax.bar(rates.index.astype(str), rates.values, color=palette[:len(rates)], width=0.52, edgecolor="white")
    ax.axhline(org_attr, color="#1A202C", linestyle="--", linewidth=1.5, label=f"Org Avg: {org_attr:.1f}%")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1B365D", pad=8)
    ax.set_ylabel("Attrition Rate (%)", fontsize=9.5)
    ax.set_ylim(0, max(rates.max() + 7, 36))
    ax.legend(fontsize=8.5, loc="upper left")
    sns.despine(ax=ax)

fig.suptitle("Statistically Significant Categorical Attrition Drivers (Chi-Square Validated)", fontsize=13.5, fontweight="bold", color="#1B365D", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_and_finish(fig, "05_categorical_attrition_drivers.png")

# %%
# CHART 6: Attrition Risk Ranking by Job Role (Horizontal Bar + Headcount Labels)
fig, ax = plt.subplots(figsize=(11.5, 6.0))
role_plot = role_summary.sort_values("Attrition_Rate_Pct", ascending=True)
colors = ["#E53E3E" if r >= 22 else ("#DD6B20" if r >= org_attr else "#2B6CB0") for r in role_plot["Attrition_Rate_Pct"]]

bars = ax.barh(role_plot["JobRole"], role_plot["Attrition_Rate_Pct"], color=colors, height=0.62, edgecolor="white")
ax.axvline(org_attr, color="#1A202C", linestyle="--", linewidth=1.6, label=f"Org Average: {org_attr:.1f}%")

for bar, (_, row) in zip(bars, role_plot.iterrows()):
    w = bar.get_width()
    ax.text(w + 0.6, bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%  (n={int(row['Attrition_Count'])}/{int(row['Headcount'])})",
            va="center", fontsize=9, fontweight="bold", color="#1A202C")

ax.set_title("Attrition Rate Across All 9 Job Roles (Chi-Square = 86.19, p < 0.0001)", fontsize=12.5, fontweight="bold", color="#1B365D", pad=10)
ax.set_xlabel("Attrition Rate (%)", fontsize=10)
ax.set_ylabel("")
ax.set_xlim(0, 50)
ax.legend(loc="lower right", fontsize=9.5)
sns.despine(ax=ax)
fig.tight_layout()
save_and_finish(fig, "06_attrition_by_jobrole.png")

# %%
# CHART 7: Demographic & Retention Lifecycle Curves (Age Group, Tenure Bracket, Income Band)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
cohort_panels = [
    ("Age_Group", "Attrition by Age Cohort", "#2B6CB0"),
    ("Tenure_Bracket", "Attrition by Company Tenure", "#805AD5"),
    ("Income_Band", "Attrition by Monthly Income Band", "#2F855A")
]

for ax, (col, title, color) in zip(axes, cohort_panels):
    grp = df_clean.groupby(col, observed=False)["Attrition_Flag"].mean().mul(100)
    ax.plot(grp.index.astype(str), grp.values, marker="o", linewidth=2.4, markersize=8, color=color)
    ax.fill_between(range(len(grp)), grp.values, color=color, alpha=0.14)
    ax.axhline(org_attr, color="#E53E3E", linestyle="--", linewidth=1.4, label=f"Org Avg: {org_attr:.1f}%")
    for idx, val in enumerate(grp.values):
        ax.text(idx, val + 1.3, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#1A202C")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1B365D", pad=8)
    ax.set_ylabel("Attrition Rate (%)", fontsize=9.5)
    ax.set_ylim(0, max(grp.max() + 8, 42))
    ax.legend(fontsize=8.5, loc="upper right")
    sns.despine(ax=ax)

fig.suptitle("Employee Lifecycle Risk Curves: Early-Career, Short-Tenure & Entry-Pay Vulnerability", fontsize=13.5, fontweight="bold", color="#1B365D", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.92])
save_and_finish(fig, "07_lifecycle_attrition_trends.png")

# %% [markdown]
# ## Step 6: Export Multi-Sheet Excel Analysis Workbook (9 Sheets)

# %%
# Cohort breakdown table for Excel
cohort_rows = []
for col in ["OverTime", "MaritalStatus", "BusinessTravel", "Age_Group", "Tenure_Bracket", "Income_Band", "Gender"]:
    tmp = df_clean.groupby(col, observed=False).agg(
        Headcount=("EmployeeNumber", "count"),
        Attrition_Count=("Attrition_Flag", "sum"),
        Attrition_Rate_Pct=("Attrition_Flag", lambda x: round(x.mean() * 100, 2)),
        Mean_Income=("MonthlyIncome", lambda x: round(x.mean(), 2))
    ).reset_index()
    tmp.insert(0, "Dimension", col)
    tmp.rename(columns={col: "Category"}, inplace=True)
    cohort_rows.append(tmp)
cohort_summary = pd.concat(cohort_rows, ignore_index=True)

EXCEL_PATH = os.path.join(OUTPUTS_DIR, "week2_statistical_summary.xlsx")
with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
    desc_df.to_excel(writer, sheet_name="Descriptive_Stats", index=False)
    dept_summary.to_excel(writer, sheet_name="Department_Summary", index=False)
    role_summary.to_excel(writer, sheet_name="JobRole_Summary", index=False)
    attr_summary.to_excel(writer, sheet_name="Attrition_Summary", index=False)
    cohort_summary.to_excel(writer, sheet_name="Cohort_Attrition_Rates", index=False)
    pearson_corr.to_excel(writer, sheet_name="Pearson_Correlation")
    spearman_corr.to_excel(writer, sheet_name="Spearman_Correlation")
    corr_pairs_df.to_excel(writer, sheet_name="Correlation_PValues", index=False)
    tests_df.to_excel(writer, sheet_name="Hypothesis_Tests", index=False)

print(f"\nDONE! All 7 charts saved to {CHARTS_DIR} and 9-sheet Excel workbook saved to {EXCEL_PATH}")