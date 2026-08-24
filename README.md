<div align="center">
  <img src="assets/social_preview.jpg" alt="Credit Card Customer Segmentation" width="100%">
  
  # Credit Card Customer Segmentation Analysis 💳
  
  **Data-Driven Strategies for Targeted Marketing and Service Optimization**
  
  [![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
  [![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
  [![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()
</div>

## 📌 Project Overview
**AllLife Bank** wants to increase their market penetration by running personalized campaigns to target new customers and upsell to existing ones. Furthermore, their Operations team aims to upgrade the service delivery model to resolve customer queries faster based on recent poor feedback. 

This project uses **Unsupervised Machine Learning (Clustering)** to identify distinct segments in the existing customer base using their spending patterns and past interactions.

> **Note:** This project was developed as part of a Post Graduate Program (PGP) in Data Science. Following the initial academic evaluation, this repository has been thoroughly restructured and enhanced to reflect professional standards.

## 🎯 Objectives
- **Data Exploration:** Conduct extensive EDA to understand customer demographics and interaction behaviours.
- **Customer Segmentation:** Apply clustering algorithms (K-Means and Hierarchical Clustering) to group customers.
- **Cluster Profiling:** Analyze the characteristics of each segment to understand their specific needs.
- **Strategic Recommendations:** Provide actionable business insights to both Marketing and Operations teams based on the derived segments.

## 📊 Dataset
The dataset contains records of **660 customers** with 7 attributes representing their financial capacity and banking interaction channels.

- `Average Credit Limit`: Customer's average credit limit across all cards.
- `Total credit cards`: Total number of credit cards possessed.
- `Total visits bank`: Yearly in-person bank visits.
- `Total visits online`: Yearly online logins.
- `Total calls made`: Yearly calls to customer service.

## 🛠️ Tech Stack & Methodologies
- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn, SciPy
- **Techniques Used:**
  - **Data Preprocessing:** Feature Scaling (Standardization).
  - **K-Means Clustering:** Optimal `K` determined via **Elbow Curve** and **Silhouette Scores**.
  - **Hierarchical Clustering:** Agglomerative clustering using **Ward's method**, evaluated using **Cophenetic Correlation** and **Dendrograms**.
  - **Cluster Profiling:** Bivariate analysis and statistical aggregation to define customer personas.

## 🔍 Key Findings & Customer Segments

The analysis identified **3 distinct customer segments**:

### 1. Traditional Moderate-Value Customers (Segment 0)
*~58% of the customer base*
- **Profile:** Low credit limit (~$12k), possess 2-4 cards, prefer interacting via **phone calls**.
- **Actionable Insight:** These are traditional banking customers who rely heavily on call centers. Optimize the IVR (Interactive Voice Response) system and train call center staff for cross-selling basic credit products.

### 2. Low-Value, High Service-Need Customers (Segment 1)
*~34% of the customer base*
- **Profile:** Moderate credit limit (~$33k), possess 4-7 cards, prefer **in-person bank visits**.
- **Actionable Insight:** These customers prefer physical branches. Deploy relationship managers at branches to handle their queries and upsell premium cards based on their steady moderate usage.

### 3. High-Value Digital Power Users (Segment 2)
*~8% of the customer base*
- **Profile:** Very high credit limit (~$140k), possess 7-10 cards, exclusively prefer **online banking**.
- **Actionable Insight:** The most lucrative segment. They rarely visit branches or call. Market premium rewards, travel benefits, and personalized digital banking features via email or in-app notifications.

## 📈 Visualizations
*(Below are some key visualizations generated during the analysis)*

<div align="center">
  <img src="assets/plot_7.png" alt="Elbow Curve" width="45%">
  <img src="assets/plot_14.png" alt="Dendrogram" width="45%">
</div>

## 🚀 How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/Souhrid-Dey/credit-card-customer-segmentation.git
   cd credit-card-customer-segmentation
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Jupyter Notebook:
   ```bash
   jupyter notebook customer_segmentation_analysis.ipynb
   ```

## 📝 Acknowledgements
- Original Problem Statement and dataset provided by the Data Science Institute.
- Evaluator feedback successfully addressed in this final version (added context, objectives, and statistical observations).

---
*Created by [Souhrid Dey](https://github.com/Souhrid-Dey)*
