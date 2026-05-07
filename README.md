# E-Commerce Customer Segmentation
### A Product Analytics Case Study

**Segment 4,338 customers from 540K+ transactions using RFM Analysis, K-Means, DBSCAN, Hierarchical Clustering, and Gaussian Mixture Models — then compare them all with statistical evidence to pick the best approach.**

<p align="center">
  <img src="images/rfm_segments_treemap.png" alt="Customer Segments Treemap" width="800">
</p>

---

## The Business Problem

An online retailer has thousands of customers but treats them all the same. Marketing budget is wasted on customers who've already churned, while top spenders get no special treatment. The business needs to **identify who their best, average, and lost customers are** to allocate resources intelligently.

## The Product Analytics Approach

This project goes beyond basic clustering. It follows a **product analytics workflow**:

1. **Clean & explore** the data (EDA, missing values, outliers)
2. **Compute RFM metrics** (Recency, Frequency, Monetary) per customer
3. **Segment with rules** (RFM scoring into 7 named segments)
4. **Test 4 ML algorithms** (K-Means, DBSCAN, Hierarchical, GMM) with statistical comparison
5. **Analyze retention** (cohort analysis, retention curves)
6. **Measure revenue concentration** (Lorenz curve, Pareto analysis)
7. **Recommend actions** per segment with business rationale

---

## Understanding RFM: Feature Engineering vs Segmentation

A critical distinction that most tutorials miss:

```
                    ┌─────────────────────────────────────┐
                    │   RFM FEATURE ENGINEERING            │
                    │   (transforms 541K invoice rows      │
Raw Transactions ──>│    into 3 numbers per customer:      │
  541K rows         │    Recency, Frequency, Monetary)     │
                    │                                      │
                    │   THIS IS THE PREREQUISITE FOR       │
                    │   ALL METHODS BELOW                  │
                    └───────────────┬──────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
             ┌──────▼──────┐               ┌───────▼───────┐
             │ RFM SCORING │               │ ML CLUSTERING │
             │ (rule-based)│               │ (data-driven) │
             │             │               │               │
             │ Quartiles   │               │ K-Means       │
             │ + thresholds│               │ DBSCAN        │
             │ = 7 segments│               │ Hierarchical  │
             └─────────────┘               │ GMM           │
                                           └───────────────┘
```

| Concept | What it is | Is it a clustering algorithm? |
|---------|-----------|-------------------------------|
| **RFM Features** (R, F, M) | Feature engineering that converts raw transactions into 3 metrics per customer | No — it's the **input** to clustering |
| **RFM Scoring** (1-4 quartiles) | Rule-based segmentation using human-defined thresholds | No — it's an **alternative** to clustering |
| **K-Means / DBSCAN / etc** | ML algorithms that find natural groupings in R, F, M space | Yes — these are the actual clustering algorithms |

**We use both RFM Scoring and K-Means** to get named segments validated by statistical clusters.

---

## We Tested 4 Algorithms. Here's What Won.

<p align="center">
  <img src="images/technique_comparison.png" alt="Technique Comparison" width="800">
</p>

| Technique | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Verdict |
|-----------|:--------:|:----------:|:--------------:|:-----------------:|---------|
| **K-Means** | 3 | 0.3619 | 1.0034 | **3,380** | **WINNER** - Best overall balance |
| DBSCAN | 2 | **0.3873** | **0.9113** | 3,291 | Best metrics but only 2 clusters + 1.6% noise |
| Hierarchical | 3 | 0.3139 | 1.1256 | 2,931 | Worst on all metrics |
| GMM | 3 | 0.3533 | 0.9365 | 2,412 | Competitive but adds complexity |

**Why K-Means wins:**
- DBSCAN scored higher on 2 of 3 metrics, but found only 2 clusters (too coarse for actionable segmentation) and lost 1.6% of data as noise
- K-Means found 3 meaningful clusters with the highest Calinski-Harabasz score (best-defined boundaries), no data loss, and is the most interpretable for business stakeholders
- Hierarchical and GMM offered no practical advantage over K-Means

---

## Key Results

### RFM Segments (7 groups)

<p align="center">
  <img src="images/rfm_segment_comparison.png" alt="Segment Comparison" width="800">
</p>

| Segment | Customers | Avg Recency | Avg Orders | Avg Spend | Revenue Share |
|---------|:-:|:-:|:-:|:-:|:-:|
| **Champions** | 1,679 (38.7%) | 26 days | 8 | £4,411 | **83.1%** |
| Loyal | 432 (10.0%) | 61 days | 3 | £1,136 | 5.5% |
| Potential Loyalists | 432 (10.0%) | 78 days | 2 | £738 | 3.6% |
| Promising | 504 (11.6%) | 95 days | 2 | £666 | 3.8% |
| Need Attention | 484 (11.2%) | 135 days | 1 | £372 | 2.0% |
| At Risk | 504 (11.6%) | 207 days | 1 | £258 | 1.5% |
| Lost | 303 (7.0%) | 268 days | 1 | £163 | 0.6% |

**Pareto Distribution:** 38.7% of customers (Champions) generate 83.1% of all revenue.

### K-Means Clusters (3 groups)

<p align="center">
  <img src="images/kmeans_snake_plot.png" alt="K-Means Snake Plot" width="700">
</p>

| Cluster | Customers | Avg Recency | Avg Orders | Avg Spend |
|---------|:-:|:-:|:-:|:-:|
| **Best Customers** | 682 (15.7%) | 16 days | 14 | £8,895 |
| Average Customers | 1,816 (41.9%) | 46 days | 4 | £1,162 |
| Churned / Lost | 1,840 (42.4%) | 167 days | 1 | £400 |

### Product Analytics

<p align="center">
  <img src="images/revenue_analytics.png" alt="Revenue Analytics" width="800">
</p>

| Metric | Value |
|--------|-------|
| Month-1 Retention | 20.6% |
| Revenue Concentration | Top ~20% generate ~80% |
| Avg Revenue per Customer | £2,054 |

<p align="center">
  <img src="images/cohort_retention.png" alt="Cohort Retention" width="800">
</p>

---

## Interactive Dashboard

Open **`dashboard.html`** in your browser for a full interactive experience:

- Light-themed, responsive design
- Animated KPI counters and scroll-triggered animations
- SVG pipeline flowchart
- Technique comparison with real metrics
- Segment cards with business recommendations

> Works completely offline — just open the HTML file.

---

## Project Structure

```
Customer-Segmentation/
├── notebooks/
│   └── customer_segmentation.ipynb   # Full analysis with interpretation
├── data/
│   ├── Online Retail.xlsx            # Raw dataset (download separately)
│   └── customer_segments.csv         # Output: segmented customers
├── images/                           # 13 generated visualizations
├── dashboard.html                    # Interactive HTML dashboard
├── run_analysis.py                   # Regenerate everything headlessly
├── results.json                      # Machine-readable results
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start

```bash
# Clone
git clone https://github.com/a92rehman/Customer-Segmentation.git
cd Customer-Segmentation

# Download dataset into data/ folder
# https://archive.ics.uci.edu/dataset/352/online+retail

# Install dependencies
pip install -r requirements.txt

# Run full analysis (generates all images + CSV + JSON)
python run_analysis.py

# Or explore interactively
jupyter notebook notebooks/customer_segmentation.ipynb

# View dashboard
# Just open dashboard.html in any browser
```

---

## Visualizations Generated

| Image | Description |
|-------|-------------|
| `eda_overview.png` | Top countries, monthly orders, top products |
| `rfm_distributions.png` | R/F/M metric distributions with medians |
| `rfm_segments_treemap.png` | Proportional segment sizes |
| `rfm_segment_comparison.png` | Side-by-side R/F/M averages per segment |
| `technique_comparison.png` | 4-algorithm comparison (Silhouette, DB, CH) |
| `dendrogram.png` | Hierarchical clustering dendrogram |
| `elbow_method.png` | K-Means elbow method |
| `kmeans_snake_plot.png` | Cluster profiles across dimensions |
| `kmeans_clusters.png` | Cluster distribution + revenue contribution |
| `cohort_retention.png` | Monthly cohort retention heatmap |
| `retention_curve.png` | Average retention decay curve |
| `revenue_analytics.png` | Lorenz curve + CLV distribution |
| `product_metrics.png` | Monthly revenue, MAU, engagement, ARPU |

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Pandas | Data manipulation |
| Scikit-learn | K-Means, DBSCAN, Hierarchical, GMM, metrics |
| Matplotlib + Seaborn | All visualizations |
| SciPy | Box-Cox transformation, dendrograms |
| Squarify | Treemap visualization |
| HTML/CSS/JS | Interactive dashboard |

## Dataset

[UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) — 541,909 transactions from a UK online retailer, Dec 2010 - Dec 2011.

## License

MIT License — see [LICENSE](LICENSE) for details.
