# Customer Segmentation

**Turn 540K+ transactions into actionable customer groups using RFM Analysis and K-Means Clustering.**

<p align="center">
  <img src="images/rfm_segments_treemap.png" alt="Customer Segments Treemap" width="800">
</p>

---

## The Problem

An online retailer has thousands of customers, but treats them all the same. Some are loyal VIPs spending thousands of pounds. Others bought once and vanished. The business needs to know **who is who** to spend marketing dollars wisely.

## The Solution

We segment customers using **two complementary approaches**:

| Method | Type | What it does |
|--------|------|-------------|
| **RFM Analysis** | Rule-based | Scores customers on Recency, Frequency, and Monetary value (1-4 each), then assigns 7 named segments |
| **K-Means Clustering** | Machine Learning | Automatically discovers 3 natural customer groups from the data |

### Why These Techniques?

| Considered | Verdict | Reason |
|-----------|---------|--------|
| **RFM Analysis** | **Used** | Industry standard since the 1930s. Interpretable, actionable, maps directly to marketing strategy |
| **K-Means** | **Used** | Fast (O(nk)), works well with spherical clusters in normalized RFM space, validates rule-based segments |
| DBSCAN | Not used | Needs `eps` tuning; RFM clusters are spherical, not arbitrary shapes |
| Hierarchical | Not used | O(n^2) memory; dendrograms are hard for business stakeholders to interpret |
| Gaussian Mixture | Not used | More complex than K-Means with no practical benefit for 3 features |
| Neural Networks | Not used | Overkill for 3 features + 4K rows; black-box output can't be explained to marketing teams |

**Using both RFM + K-Means together** gives us business intuition (named segments) validated by statistical rigor (data-driven clusters).

---

## Results (Real Data)

**4,338 customers** analyzed from 397,884 clean transactions totaling **£8.9M** in revenue.

### RFM Segments (7 groups)

<p align="center">
  <img src="images/rfm_segment_comparison.png" alt="Segment Comparison" width="800">
</p>

| Segment | Customers | % | Avg Recency | Avg Orders | Avg Spend | Revenue Share |
|---------|:-:|:-:|:-:|:-:|:-:|:-:|
| **Champions** | 1,679 | 38.7% | 26 days | 8 | £4,411 | **83.1%** |
| Loyal | 432 | 10.0% | 61 days | 3 | £1,136 | 5.5% |
| Potential Loyalists | 432 | 10.0% | 78 days | 2 | £738 | 3.6% |
| Promising | 504 | 11.6% | 95 days | 2 | £666 | 3.8% |
| Need Attention | 484 | 11.2% | 135 days | 1 | £372 | 2.0% |
| At Risk | 504 | 11.6% | 207 days | 1 | £258 | 1.5% |
| Lost | 303 | 7.0% | 268 days | 1 | £163 | 0.6% |

> **Key insight:** 38.7% of customers generate 83% of all revenue — a textbook Pareto distribution.

### K-Means Clusters (3 groups)

<p align="center">
  <img src="images/kmeans_snake_plot.png" alt="K-Means Snake Plot" width="700">
</p>

| Cluster | Customers | % | Avg Recency | Avg Orders | Avg Spend |
|---------|:-:|:-:|:-:|:-:|:-:|
| **Best Customers** | 682 | 15.7% | 16 days | 14 | £8,895 |
| Average Customers | 1,816 | 41.9% | 46 days | 4 | £1,162 |
| Churned / Lost | 1,840 | 42.4% | 167 days | 1 | £400 |

The ML approach independently confirms the RFM segmentation — the 15.7% "Best Customers" maps to the top Champions, while the 42.4% churned group matches the combined bottom tiers.

<p align="center">
  <img src="images/kmeans_clusters.png" alt="K-Means Clusters" width="700">
</p>

---

## Interactive Dashboard

Open **`dashboard.html`** in your browser for a beautiful, interactive visualization with:
- Animated KPI counters
- SVG methodology flowchart
- Detailed segment cards with business recommendations
- RFM vs K-Means comparison

> The dashboard works completely offline — just open the HTML file, no server needed.

---

## Project Structure

```
Customer-Segmentation/
├── notebooks/
│   └── customer_segmentation.ipynb   # Full analysis with interpretation
├── data/
│   ├── Online Retail.xlsx            # Raw dataset (download separately)
│   └── customer_segments.csv         # Output: segmented customers
├── images/                           # 7 generated visualizations
├── dashboard.html                    # Interactive HTML dashboard
├── run_analysis.py                   # Headless script to regenerate everything
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/Customer-Segmentation.git
cd Customer-Segmentation

# 2. Download dataset from UCI ML Repository into data/ folder
#    https://archive.ics.uci.edu/dataset/352/online+retail

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run analysis (generates all images + CSV)
python run_analysis.py

# 5. Or open the notebook interactively
jupyter notebook notebooks/customer_segmentation.ipynb

# 6. View the dashboard
# Just open dashboard.html in any browser
```

---

## Visualizations

| Chart | What it shows |
|-------|--------------|
| `eda_overview.png` | Top countries, monthly orders, top products |
| `rfm_distributions.png` | How Recency/Frequency/Monetary are distributed |
| `rfm_segments_treemap.png` | Proportional size of each RFM segment |
| `rfm_segment_comparison.png` | Side-by-side comparison of segment averages |
| `elbow_method.png` | Finding optimal K for K-Means |
| `kmeans_snake_plot.png` | How clusters differ across RFM dimensions |
| `kmeans_clusters.png` | Cluster distribution + revenue contribution |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.10+** | Core language |
| **Pandas** | Data manipulation & aggregation |
| **Scikit-learn** | K-Means clustering + StandardScaler |
| **Matplotlib + Seaborn** | All visualizations |
| **SciPy** | Box-Cox transformation for normalization |
| **Squarify** | Treemap visualization |
| **HTML/CSS/JS** | Interactive dashboard with animations |

## Dataset

| Attribute | Value |
|-----------|-------|
| Source | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail) |
| Raw transactions | 541,909 |
| After cleaning | 397,884 |
| Unique customers | 4,338 |
| Total revenue | £8,911,408 |
| Period | Dec 2010 - Dec 2011 |
| Countries | 37 |

---

## License

MIT License - see [LICENSE](LICENSE) for details.
