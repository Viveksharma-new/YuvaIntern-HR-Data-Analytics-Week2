# HR Statistical Analysis & Trend Identification — Week 2

**Internship:** HR Data Analyst Internship at YuvaIntern  
**Author:** Vivek Kumar  
**Tech Stack:** Python 3, Pandas, NumPy, SciPy, Matplotlib, Seaborn, OpenPyXL, Jupyter Notebook  

---

## Project Overview
This repository contains the Week 2 deliverable for the **HR Data Analyst Internship at YuvaIntern**. Building upon the data preparation foundations of Week 1, this project applies rigorous **descriptive and inferential statistical techniques** to uncover workforce distribution patterns, compensation hierarchies, engagement correlations, and statistically validated predictors of employee attrition.

Using the industry-standard **IBM HR Analytics Employee Attrition & Performance** dataset (`N = 1,470` records × `35` attributes), the analysis pairs parametric statistical methods with non-parametric counterparts and standardized effect sizes to generate actionable, data-backed recommendations for HR leadership.

---

## Dataset Source & Provenance
* **Dataset Name:** IBM HR Analytics Employee Attrition & Performance (`HR_Employee_Dataset.csv` / `WA_Fn-UseC_-HR-Employee-Attrition.csv`)
* **Origin:** Originally developed by IBM Watson Analytics data scientists and publicly available on [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
* **Dimensions:** `1,470` employee records across `35` variables spanning demographics, organizational hierarchy, compensation, career velocity, workload, and satisfaction ratings.
* **Pre-Analysis Audit:** Verified `0` missing values and `0` duplicate rows; removed `3` zero-variance constant features (`EmployeeCount`, `Over18`, `StandardHours`) prior to statistical modeling.

---

## Repository Structure
```text
YuvaIntern-HR-Data-Analytics-Week2/
├── data/
│   └── HR_Employee_Dataset.csv               # Source IBM HR Analytics dataset (1,470 rows × 35 cols)
├── notebooks/
│   └── week2_statistical_analysis.ipynb      # Documented & executed Python statistical pipeline
├── charts/
│   ├── 01_core_distributions.png             # Histograms, KDE curves, Skewness & Mean/Median markers
│   ├── 02_income_boxplots.png                # Monthly Income spread across 9 Job Roles & Attrition cohorts
│   ├── 03_correlation_heatmap.png            # Annotated lower-triangle Pearson correlation matrix
│   ├── 04_bivariate_relationships.png        # Regression & boxplot diagnostics (Experience, Hike, Tenure)
│   ├── 05_categorical_attrition_drivers.png  # Chi-Square validated attrition drivers (OverTime, Travel, etc.)
│   ├── 06_attrition_by_jobrole.png           # Attrition risk ranking across all 9 Job Roles
│   └── 07_lifecycle_attrition_trends.png     # Early-career, short-tenure & entry-pay risk curves
├── outputs/
│   └── week2_statistical_summary.xlsx        # 9-sheet Excel workbook with raw statistical outputs
└── README.md
```

---

## Key Statistical Findings ($\alpha = 0.05$)

### 1. Workforce Baseline & Distribution Diagnostics
* **Overall Attrition Rate:** **16.12%** (`237` departed vs. `1,233` retained employees).
* **Right-Skewed Compensation:** `MonthlyIncome` exhibits a mean of **$6,502.93** vs. a median of **$4,919.00** (`Skewness = 1.37`, `CV = 72.4%`). Shapiro-Wilk tests reject exact normality (`p < 0.0001`) across all continuous HR metrics, validating the dual use of parametric and non-parametric tests.

### 2. Primary Drivers of Employee Attrition
| Driver / Segment | Statistical Test & Statistic | $p$-value | Effect Size | Key Workforce Insight |
| :--- | :--- | :--- | :--- | :--- |
| **Overtime Workload** | Chi-Square ($\chi^2 = 87.56$) | `< 0.0001` | Cramér's $V = 0.244$ | Overtime workers leave at **30.53%** vs. **10.44%** for non-OT staff ($2.92\times$ risk). |
| **Job Role Disparity** | Chi-Square ($\chi^2 = 86.19$) | `< 0.0001` | Cramér's $V = 0.242$ | **Sales Representatives** suffer **39.76%** turnover vs. **2.50%** for Research Directors. |
| **Monthly Compensation** | Welch's $t = -7.48$ / Mann-Whitney $U$ | `< 0.0001` | Cohen's $d = -0.442$ | Departed staff earn **$4,787/mo** on average vs. **$6,833/mo** for retained peers. |
| **Career & Co. Tenure** | Welch's $t = -7.02$ / $-5.28$ | `< 0.0001` | Cohen's $d = -0.474$ | First-year hires (`0–1 yr`) experience **34.87%** turnover, stabilizing to **11.1%** after 5+ years. |
| **Marital Status** | Chi-Square ($\chi^2 = 46.16$) | `< 0.0001` | Cramér's $V = 0.177$ | Single employees leave at **25.53%** vs. Married (**12.48%**) and Divorced (**10.09%**). |
| **Business Travel** | Chi-Square ($\chi^2 = 24.18$) | `< 0.0001` | Cramér's $V = 0.128$ | Frequent travelers leave at **24.91%** vs. **8.00%** for non-travelers ($3.1\times$ risk). |
| **Performance Rating** | Welch's $t = +0.11$ | `0.9125` | Cohen's $d = +0.008$ | **Retention Blind Spot:** Top performers (`Rating = 4`) exit at the exact same rate as average staff. |

### 3. Compensation & Merit Structure
* **Pay-Grade Hierarchy:** `JobLevel` correlates strongly with `MonthlyIncome` ($r = 0.9503, p < 0.0001$), while One-Way ANOVA confirms `JobRole` explains **81.6%** of total salary variance ($F = 810.21, \eta^2 = 0.816, p < 0.0001$).
* **Strict Merit Raise Formula:** `PerformanceRating` correlates strongly with `PercentSalaryHike` ($r = 0.7735, p < 0.0001$), where Rating 4 employees receive a median **22%** hike compared to **14%** for Rating 3 employees.

---

## Multi-Sheet Excel Deliverable (`outputs/week2_statistical_summary.xlsx`)
The exported Excel analysis workbook organizes all statistical tables across **9 structured worksheets**:
1. `Descriptive_Stats` — Central tendency, dispersion, IQR, CV%, skewness, kurtosis, and Shapiro-Wilk normality diagnostics.
2. `Department_Summary` — Headcount, compensation, overtime share, and attrition breakdown by department.
3. `JobRole_Summary` — Granular compensation and turnover risk ranking across all 9 job roles.
4. `Attrition_Summary` — Comparative profile of retained vs. departed employee cohorts.
5. `Cohort_Attrition_Rates` — Attrition rates across age groups, tenure brackets, income bands, and travel tiers.
6. `Pearson_Correlation` — Full parametric linear correlation matrix.
7. `Spearman_Correlation` — Full non-parametric rank correlation matrix.
8. `Correlation_PValues` — Ranked pairwise correlation table with exact $p$-values.
9. `Hypothesis_Tests` — Complete summary of Welch's $t$-tests, Mann-Whitney $U$, ANOVA, Kruskal-Wallis, Chi-Square, and effect sizes.

---

## How to Reproduce
1. Clone this repository and navigate to the project directory:
   ```bash
   git clone https://github.com/Viveksharma-new/YuvaIntern-HR-Data-Analytics-Week2.git
   cd YuvaIntern-HR-Data-Analytics-Week2
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy scipy matplotlib seaborn openpyxl jupyter
   ```
3. Run the Jupyter Notebook or Python script to regenerate all charts and the Excel summary:
   ```bash
   jupyter notebook notebooks/week2_statistical_analysis.ipynb
   ```
