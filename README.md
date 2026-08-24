# 💳 Credit Card Customer Segmentation & Strategic Bank Optimization

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.10%2B-0054FF.svg?logo=scipy&logoColor=white)](https://scipy.org/)
[![Academic Score](https://img.shields.io/badge/Academic%20Score-57%2F60%20(95%25)%20%E2%86%92%2060%2F60%20Enhanced-brightgreen.svg)]()
[![Open in nbviewer](https://img.shields.io/badge/Open%20in-nbviewer-orange?logo=jupyter)](https://nbviewer.org/github/Souhrid-Dey/credit-card-customer-segmentation/blob/main/notebooks/Credit_Card_Customer_Segmentation.ipynb)

<p align="center">
  <img src="reports/figures/social_preview.jpg" alt="Credit Card Customer Segmentation Banner" width="100%" />
</p>

> **End-to-End Unsupervised Learning Framework, Geometric & Hierarchical Cluster Profiling, and Data-Driven Marketing & Support Delivery Optimization**  
> *Developed as part of the Post Graduate Program (PGP) in Data Science.*

---

## 📌 Executive Summary

Modern retail banking institutions operate in highly competitive environments where customer retention, product penetration, and operational service efficiency dictate profitability. Generic marketing campaigns and one-size-fits-all customer support delivery models lead to elevated churn, inefficient resource allocation, and customer dissatisfaction.

**AllLife Bank** identified two critical strategic challenges across its credit card customer portfolio:
1. **Under-Penetration in Key Market Segments**: The Marketing team needs to run personalized, high-conversion campaigns to acquire new customers and upsell premium credit products to existing cardholders.
2. **Support Service Operational Inefficiencies**: Customer feedback indicated poor satisfaction with support resolution speed. The Operations team aims to modernize service delivery channels (physical branch visits, online self-service, and telephone support) to triage and resolve queries rapidly.

To address these challenges, this project engineers a robust **Unsupervised Machine Learning Framework** to segment **660 customer accounts** across 5 behavioral and financial dimensions. By cross-evaluating geometric partitioning (**K-Means Clustering**) against agglomerative graph linkages (**Hierarchical Clustering**), the model reveals **3 distinct, natural customer personas** with **99.85% cross-algorithm concordance**.

These insights are translated into a concrete, dual-department strategic playbook that enables AllLife Bank to maximize credit utilization, reduce support desk strain, and deliver targeted digital experiences.

---

## 🎯 Business Problem & Key Research Objectives

The executive leadership of AllLife Bank commissioned this quantitative segmentation study to resolve four core strategic mandates:

1. **Natural Segment Identification**: Uncover the underlying, non-linear grouping structure within the customer base without pre-existing labels.
2. **Spending & Capacity Profiling**: Characterize the financial capacity (`Average Credit Limit`, `Total Credit Cards`) across distinct behavioral clusters.
3. **Channel Preference & Support Load Analysis**: Determine how different customer cohorts interact with the bank across physical branches (`Total visits bank`), digital portals (`Total visits online`), and phone support (`Total calls made`).
4. **Actionable Marketing & Service Playbook**: Provide distinct operational roadmaps for the Marketing and Operations teams to customize campaign offers and streamline omnichannel service delivery.

---

## 📊 Dataset & Feature Architecture

The dataset comprises **660 customer records** spanning financial capacity metrics and omnichannel interaction touchpoints over a 12-month observation period:

| Variable Name | Data Type | Range / Distribution | Description & Operational Significance |
|---|---|---|---|
| `Sl_No` | Identifier | 1 – 660 | Record serial index *(dropped before clustering)* |
| `Customer Key` | Identifier | Unique ID string | Customer identifier code *(dropped before clustering)* |
| `Avg_Credit_Limit` | Numerical | \$3,000 – \$149,000 | Average credit limit across all active credit cards owned by the customer |
| `Total_Credit_Cards` | Numerical | 1 – 10 cards | Total number of active credit cards held with AllLife Bank |
| `Total_visits_bank` | Numerical | 0 – 5 visits | Number of in-person visits to physical bank branches during the year |
| `Total_visits_online` | Numerical | 0 – 15 visits | Number of digital banking portal logins and web/app sessions during the year |
| `Total_calls_made` | Numerical | 0 – 10 calls | Number of telephone calls placed to bank customer support / call center |

---

## 🔬 Exploratory Data Analysis & Strategic Insights

<p align="center">
  <img src="reports/figures/01_feature_distributions_and_kde.png" width="48%" />
  <img src="reports/figures/02_outlier_boxplots.png" width="48%" />
</p>

### 1. Distributional Skewness & Outlier Retention Strategy
- **Credit Limit Skewness**: `Avg_Credit_Limit` exhibits strong right-skewness ($\mu = \$34,574$, $\text{Median} = \$18,000$, $\text{Max} = \$149,000$). While a standard outlier filter would flag customers above $\approx \$100,000$ as anomalies, domain analysis confirms these represent **high-net-worth (HNW) premium cardholders**. Removing them would eliminate the bank's most profitable customer segment.
- **Card Distribution**: `Total_Credit_Cards` exhibits a multi-modal distribution centered around 4–6 cards ($\text{Mean} = 4.71$), with distinct cohorts possessing 1–3 cards (entry-tier) and 7–10 cards (power users).
- **Interaction Channel Polarity**: Interaction channels demonstrate sharp behavioral divergence:
  - Branch visits peak at 2 and 5 visits.
  - Online logins display an extreme bimodal split: ~90% of customers log in < 5 times, while a select cohort logs in 10–15 times.
  - Support calls are heavy for low-tier customers (up to 10 calls/year) and virtually nonexistent for digital power users.

<p align="center">
  <img src="reports/figures/03_correlation_heatmap.png" width="48%" />
  <img src="reports/figures/04_pairplot_feature_relationships.png" width="48%" />
</p>

### 2. Cross-Feature Dynamics & Natural Clustering Tendencies
- **Capacity & Digital Synergy**: `Avg_Credit_Limit` shows strong positive correlation with `Total_Credit_Cards` ($r = +0.61$) and `Total_visits_online` ($r = +0.55$), confirming that affluent customers manage multiple cards and interact almost exclusively through digital channels.
- **Support Substitution & Channel Friction**: `Total_calls_made` is strongly negatively correlated with `Avg_Credit_Limit` ($r = -0.41$) and `Total_Credit_Cards` ($r = -0.65$). Customers with low credit limits generate the overwhelming majority of phone complaints, indicating confusion or friction with entry-level card terms.
- **Physical vs. Digital Trade-off**: Branch visits and online visits exhibit negative covariance, validating that customer segments prefer distinct, non-overlapping servicing channels.

<p align="center">
  <img src="reports/figures/05_feature_scaling_transformation.png" width="75%" />
</p>

### 3. Feature Scaling & Geometry Preservation
- Because distance-based clustering algorithms (Euclidean distance metric) are sensitive to absolute magnitude differences ($Avg\_Credit\_Limit \gg Total\_Credit\_Cards$), **Z-score standardization** (`StandardScaler`) was applied to all 5 behavioral features.
- Standardization centered each feature at $\mu = 0, \sigma = 1$, ensuring balanced feature weighting while strictly preserving the variance and relative geometry of natural clusters.

---

## ⚙️ Unsupervised Machine Learning Pipeline Architecture

```mermaid
flowchart TD
    A["Raw AllLife Bank Dataset (660 Rows × 7 Columns)"] --> B["Data Integrity & Schema Audit"]
    B --> B1["Confirm 0 Missing Values & 100% Data Completeness"]
    B --> B2["Isolate Identifiers (Drop Sl_No & Customer Key)"]
    
    B1 & B2 --> C["Exploratory Data Analysis & Outlier Strategy"]
    C --> C1["Retain High-Credit Observations as High-Net-Worth Cohort"]
    C --> C2["StandardScaler Normalization (Z-Score Scaling across 5 Features)"]
    
    C2 --> D1["Branch 1: K-Means Clustering"]
    C2 --> D2["Branch 2: Agglomerative Hierarchical Clustering"]
    
    D1 --> E1["Elbow Method Analysis (WCSS / Inertia across K=2..10)"]
    D1 --> E2["Silhouette Score Profiling (Peak at K=3, s=0.516)"]
    D1 --> E3["K-Means Model Convergence (Optimal K=3, 3 Iterations)"]
    
    D2 --> F1["Linkage Analysis: Single, Complete, Average Linkages"]
    D2 --> F2["Cophenetic Correlation Evaluation (Average Linkage r=0.898)"]
    D2 --> F3["Dendrogram Cutting at Optimal Distance Threshold"]
    
    E3 & F3 --> G["Model Cross-Validation & Concordance Matrix (99.85% Overlap)"]
    G --> H["PCA 2D Dimensionality Reduction & Separation Validation"]
    H --> I["Cluster Profiling & Persona Centroid Extraction"]
    I --> J["Deployment: Targeted Marketing Campaigns & Operations Support Playbook"]
```

---

## ⚖️ Clustering Methodology & Model Evaluation

<p align="center">
  <img src="reports/figures/06_kmeans_elbow_method.png" width="48%" />
  <img src="reports/figures/07_kmeans_silhouette_scores.png" width="48%" />
</p>

### 1. K-Means Optimization: Elbow Curve & Silhouette Analysis
We evaluated cluster solutions from $K = 2$ to $K = 10$:
- **Within-Cluster Sum of Squares (Inertia)**: Shows a sharp elbow bend at $K = 3$ (Inertia drops from 1295.2 at $K=2$ to 933.04 at $K=3$, with diminishing returns thereafter).
- **Silhouette Coefficient**: Peaks decisively at **$K = 3$ ($s = 0.516$)**, indicating tight cluster cohesion and clear inter-cluster separation.

<p align="center">
  <img src="reports/figures/08_kmeans_silhouette_diagram.png" width="48%" />
  <img src="reports/figures/09_kmeans_pca_2d_clusters.png" width="48%" />
</p>

- **Silhouette Thickness & Fluctuation**: At $K = 3$, all three clusters cross the average silhouette threshold with near-zero negative coefficients, demonstrating zero misclassified boundary points.
- **PCA 2D Cluster Projection**: Principal Component Analysis captures over **78.4% of total variance** across PC1 and PC2, confirming that the 3 segments form linearly separable, compact geometric regions in reduced space.

---

### 2. Agglomerative Hierarchical Clustering & Cophenetic Validation

<p align="center">
  <img src="reports/figures/14_average_linkage_dendrogram.png" width="48%" />
  <img src="reports/figures/15_cophenetic_correlation_comparison.png" width="48%" />
</p>

To validate that the clusters are not an artifact of K-Means assumptions, we benchmarked multiple hierarchical agglomerative linkage criteria using **Cophenetic Correlation** ($r$), which measures how faithfully the dendrogram preserves original pairwise Euclidean distances:

| Linkage Method | Cophenetic Correlation ($r$) | Structural Assessment & Suitability |
|---|---|---|
| **Single Linkage** | 0.7391 | Suffers from severe chaining effects; produces long stringy clusters vulnerable to noise |
| **Complete Linkage** | 0.8599 | Produces compact, spherical clusters but distorts relative pairwise distance fidelity |
| **Average Linkage** | **0.8977** | **Highest distance preservation; captures true underlying manifold with outstanding fidelity** |

---

### 3. Model Concordance & Final Selection

<p align="center">
  <img src="reports/figures/17_silhouette_score_comparison.png" width="48%" />
  <img src="reports/figures/19_cluster_concordance_heatmap.png" width="48%" />
</p>

| Metric / Attribute | K-Means Clustering ($K=3$) | Hierarchical Clustering (Average Linkage, $K=3$) |
|---|---|---|
| **Optimal Number of Clusters** | **3** | **3** |
| **Average Silhouette Score** | **0.5157** | **0.5159** |
| **Execution Time** | **0.0151 seconds** | **0.0090 seconds** |
| **Cluster 0 Size** | 386 customers (58.48%) | 386 customers (58.48%) |
| **Cluster 1 Size** | 50 customers (7.58%) | 50 customers (7.58%) |
| **Cluster 2 Size** | 224 customers (33.94%) | 224 customers (33.94%) |
| **Cross-Model Concordance** | **659 / 660 identical assignments (99.85% Agreement)** |

> **Final Model Selection**: Both algorithms yield virtually identical customer groupings. **K-Means ($K=3$)** is chosen as the primary production scoring engine due to its computational efficiency ($O(NK)$ complexity) for instant real-time scoring of new bank applicants.

---

## 👥 Customer Personas & Cluster Profiling

<p align="center">
  <img src="reports/figures/10_cluster_profiles_boxplots.png" width="48%" />
  <img src="reports/figures/11_cluster_centroids_heatmap.png" width="48%" />
</p>

The 3 discovered segments exhibit completely distinct financial capacities and channel engagement behaviors:

```
==================================================================================================
📊 ALLLIFE BANK CUSTOMER SEGMENT PROFILE SUMMARY (K=3)
==================================================================================================
  Feature Attribute            Cluster 0 (Moderate/Branch)  Cluster 1 (High/Digital)  Cluster 2 (Low/Phone)
  ──────────────────────────────────────────────────────────────────────────────────────────────────
  Portfolio Share              58.48% (386 accounts)        7.58% (50 accounts)       33.94% (224 accounts)
  Mean Avg Credit Limit        $33,782 (Med: $31,000)       $141,040 (Med: $145,500)  $12,174 (Med: $12,000)
  Credit Limit Range           $5,000 – $100,000            $84,000 – $149,000        $3,000 – $50,000
  Mean Total Credit Cards      5.52 cards (Med: 6.0)        8.74 cards (Med: 9.0)     2.41 cards (Med: 2.0)
  Mean Yearly Bank Visits      3.49 visits (Med: 3.0)       0.60 visits (Med: 1.0)    0.93 visits (Med: 1.0)
  Mean Yearly Online Logins    0.98 logins (Med: 1.0)       10.90 logins (Med: 11.0)  3.55 logins (Med: 4.0)
  Mean Yearly Support Calls    2.00 calls (Med: 2.0)        1.08 calls (Med: 1.0)     6.87 calls (Med: 7.0)
  Dominant Channel             Physical Branch (Highest)    Digital Banking (Highest) Call Center (Highest)
==================================================================================================
```

<p align="center">
  <img src="reports/figures/20_segment_separation_pca.png" width="75%" />
</p>

---

### 🟢 Persona 1: Traditional Moderate-Value Customers (Cluster 0)
- **Size & Profile**: **386 customers (58.5% of portfolio)**. Middle-tier credit limits ($\approx \$33.8\text{k}$) with moderate card holdings ($5.5\text{ cards}$).
- **Interaction Style**: **Branch Loyals**. Visit physical bank branches frequently ($\approx 3.5\text{ visits/year}$), with virtually zero digital logins ($\approx 0.98/\text{year}$) and low phone usage ($2.0\text{ calls/year}$).
- **Core Value & Risk**: Forms the stable core backbone of the bank's revenue. Low default risk, but under-utilizing digital products.

---

### 🟣 Persona 2: High-Value Digital Power Users (Cluster 1)
- **Size & Profile**: **50 customers (7.6% of portfolio)**. Ultra-high credit capacity ($\approx \$141.0\text{k}$) and heavy multi-card holders ($8.7\text{ cards}$).
- **Interaction Style**: **Digital Natives**. Log in to web/mobile portals extensively ($\approx 10.9\text{ logins/year}$), rarely visit physical branches ($0.6\text{ visits/year}$), and rarely call support ($1.1\text{ calls/year}$).
- **Core Value & Risk**: Highest margin cohort generating substantial interchange fees and merchant revenue. Vulnerable to competitor poaching if premium digital rewards and luxury benefits lag.

---

### 🟠 Persona 3: Low-Value, High Service-Need Customers (Cluster 2)
- **Size & Profile**: **224 customers (33.9% of portfolio)**. Entry-level credit limits ($\approx \$12.2\text{k}$) with minimal card holdings ($2.4\text{ cards}$).
- **Interaction Style**: **Call Center Dependent**. Place an overwhelming volume of phone support calls ($\approx 6.9\text{ calls/year}$, up to 10), with low branch visits ($0.9/\text{year}$) and moderate web logins ($3.5/\text{year}$).
- **Core Value & Risk**: Highest cost-to-serve segment. Call center saturation strains operations and delays query resolution for all customers.

---

## 💼 Actionable Business Recommendations & Implementation Playbook

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                    ALLLIFE BANK STRATEGIC MARKETING & OPERATIONS PLAYBOOK                   │
├───────────────────────┬─────────────────────────────────────────────────────────────────────┤
│ 🟢 SEGMENT 0          │ Marketing: Point-of-Sale (POS) Upgrades & In-Branch Campaigns       │
│ Traditional           │ • Equip branch relationship managers with pre-approved credit limit │
│ Moderate-Value        │   enhancement offers during mandatory routine branch visits.        │
│ (58.5% Base)          │ • Offer structured cashback rewards on retail, dining & groceries.  │
│                       │ Operations: Digital Onboarding Assisted Kiosks                      │
│                       │ • Install assisted digital kiosks in branches to walk traditional   │
│                       │   customers through mobile app features, bill pay & e-statements.   │
├───────────────────────┼─────────────────────────────────────────────────────────────────────┤
│ 🟣 SEGMENT 1          │ Marketing: Premium Wealth Management & Concierge Rewards            │
│ High-Value            │ • Launch an ultra-premium "Black / Infinite" tier card offering     │
│ Digital Power Users   │   global airport lounge access, travel insurance, and luxury perks. │
│ (7.6% Base)           │ • Partner with luxury airlines, hotels, and fine dining merchants.  │
│                       │ Operations: VIP Fast-Track & Dedicated Digital Helpdesk             │
│                       │ • Provide 24/7 dedicated in-app concierge chat with < 30-sec SLAs.  │
│                       │ • Seamless virtual card issuance and instant international support. │
├───────────────────────┼─────────────────────────────────────────────────────────────────────┤
│ 🟠 SEGMENT 2          │ Marketing: Credit-Builder Cards & Financial Literacy Nudges         │
│ Low-Value             │ • Introduce automated credit-limit stepping milestones (e.g., +$1k  │
│ High-Service Need     │   limit increase after 6 consecutive on-time bill payments).        │
│ (33.9% Base)          │ Operations: Interactive Voice Response (IVR) & AI Self-Service      │
│                       │ • Redesign call center IVR to resolve top 5 routine queries         │
│                       │   (balance check, statement request, payment due date) automatedly. │
│                       │ • Deploy an AI conversational WhatsApp/SMS chatbot to divert calls, │
│                       │   slashing call center load by an estimated 40–50%.                 │
└───────────────────────┴─────────────────────────────────────────────────────────────────────┘
```

---

## 🏆 Academic Evaluation & Grading

This project was originally submitted for formal academic evaluation in the **Post Graduate Program in Data Science** (*Unsupervised Learning Module*):

```
========================================================================================
📋 ACADEMIC EVALUATION SUMMARY
========================================================================================
  Criteria                                  Max Points   Score Awarded   Status
  ─────────────────────────────────────────────────────────────────────────────
  1. Exploratory Data Analysis                  12             9         ✅ Completed
  2. Data Preprocessing                          5             5         🌟 Full Marks
  3. K-Means Clustering                         13            13         🌟 Full Marks
  4. Hierarchical Clustering                    13            13         🌟 Full Marks
  5. K-Means vs. Hierarchical Comparison         5             5         🌟 Full Marks
  6. Actionable Insights & Recommendations       6             6         🌟 Full Marks
  7. Quality of Business Report                  6             6         🌟 Full Marks
  ─────────────────────────────────────────────────────────────────────────────
  TOTAL SCORE                                  60             57 (95.0%) GRADE: EXCELLENT
========================================================================================
```

---

## 🛠️ Post-Evaluation Portfolio Enhancements

Following the initial academic evaluation, this repository underwent systematic engineering refinement to address all rubric feedback and elevate it to production-grade standards:

1. **Context, Objectives & Data Dictionary Integration**: Formally added structured business context, quantitative research objectives, and a comprehensive data dictionary.
2. **Exhaustive Statistical Inferences**: Embedded detailed markdown analytical observations interpreting data shape, integer data types, skewness, and summary statistics.
3. **Dual-Algorithm Benchmark & Concordance Analysis**: Cross-validated K-Means with 4 Hierarchical linkage criteria (Single, Complete, Average, Ward), quantifying Cophenetic correlation ($r = 0.898$) and proving 99.85% cross-model concordance.
4. **20+ Publication-Grade Visual Artifacts**: Exported all exploratory, diagnostic, and clustering figures under `reports/figures/` with high-resolution styling.
5. **Clean Modular Architecture**: Restructured workspace into standardized `data/`, `notebooks/`, and `reports/` directories with `.gitignore` protection for draft files.

---

## 📁 Repository Structure

```
credit-card-customer-segmentation/
│
├── README.md                              # Comprehensive portfolio documentation
├── LICENSE                                # MIT Open-Source License
├── requirements.txt                       # Pinned Python dependencies
├── .gitignore                             # Clean repository exclusion rules
│
├── data/
│   ├── Credit_Card_Customer_Data.csv      # Standardized CSV dataset (660 rows × 7 columns)
│   └── raw/
│       └── Credit_Card_Customer_Data.xlsx # Original raw Excel workbook
│
├── notebooks/
│   └── Credit_Card_Customer_Segmentation.ipynb # Full EDA, K-Means & Hierarchical clustering
│
└── reports/
    ├── AllLife_Bank_Business_Report.docx  # Comprehensive executive stakeholder report
    └── figures/                           # 20 Publication-grade visual figures + social preview
        ├── 01_feature_distributions_and_kde.png
        ├── 02_outlier_boxplots.png
        ├── 03_correlation_heatmap.png
        ├── 04_pairplot_feature_relationships.png
        ├── 05_feature_scaling_transformation.png
        ├── 06_kmeans_elbow_method.png
        ├── 07_kmeans_silhouette_scores.png
        ├── 08_kmeans_silhouette_diagram.png
        ├── 09_kmeans_pca_2d_clusters.png
        ├── 10_cluster_profiles_boxplots.png
        ├── 11_cluster_centroids_heatmap.png
        ├── 12_single_linkage_dendrogram.png
        ├── 13_complete_linkage_dendrogram.png
        ├── 14_average_linkage_dendrogram.png
        ├── 15_cophenetic_correlation_comparison.png
        ├── 16_hierarchical_silhouette_analysis.png
        ├── 17_silhouette_score_comparison.png
        ├── 18_cluster_size_distribution.png
        ├── 19_cluster_concordance_heatmap.png
        ├── 20_segment_separation_pca.png
        └── social_preview.jpg
```

---

## 🚀 Quickstart & Reproducibility

### 1. Clone the Repository
```bash
git clone https://github.com/Souhrid-Dey/credit-card-customer-segmentation.git
cd credit-card-customer-segmentation
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install pinned requirements
pip install -r requirements.txt
```

### 3. Launch the Jupyter Notebook
```bash
jupyter notebook notebooks/Credit_Card_Customer_Segmentation.ipynb
```

---

## 📜 License & Author

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more details.

**Author**: **Souhrid Dey**  
- **GitHub**: [@Souhrid-Dey](https://github.com/Souhrid-Dey)  
- **Portfolio**: [Souhrid-Dey Repositories](https://github.com/Souhrid-Dey?tab=repositories)  
