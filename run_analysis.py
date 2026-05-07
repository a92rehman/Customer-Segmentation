"""
Customer Segmentation — Product Analytics Pipeline
===================================================
Runs the full analysis: EDA, RFM, 4 clustering techniques with comparison,
product analytics (cohort, CLV, retention), and generates all outputs.

Outputs:
  - images/*.png          (all visualizations)
  - data/customer_segments.csv
  - results.json          (all metrics for dashboard/README)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from datetime import timedelta
import squarify
import json
import os
import warnings

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.family'] = 'sans-serif'

COLORS = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22']
sns.set_palette(COLORS)

os.makedirs('images', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 65)
print("  CUSTOMER SEGMENTATION — PRODUCT ANALYTICS PIPELINE")
print("=" * 65)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. LOAD & CLEAN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[1/9] Loading and cleaning data...")
data = pd.read_excel('data/Online Retail.xlsx')
raw_rows = len(data)

data = data.dropna(subset=['CustomerID'])
data = data[~data['InvoiceNo'].astype(str).str.startswith('C')]
data = data[data['Quantity'] > 0]
data = data[data['UnitPrice'] > 0]
data['Revenue'] = data['Quantity'] * data['UnitPrice']
data['InvoiceDate'] = pd.to_datetime(data['InvoiceDate'])

clean_rows = len(data)
total_customers = data['CustomerID'].nunique()
total_revenue = data['Revenue'].sum()
countries = data['Country'].nunique()

print(f"  {raw_rows:,} -> {clean_rows:,} rows ({raw_rows-clean_rows:,} removed)")
print(f"  {total_customers:,} customers | £{total_revenue:,.0f} revenue | {countries} countries")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. EDA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[2/9] Generating EDA plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

country_rev = data.groupby('Country')['Revenue'].sum().sort_values(ascending=False).head(10)
axes[0].barh(country_rev.index[::-1], country_rev.values[::-1], color=COLORS[1])
axes[0].set_title('Top 10 Countries by Revenue', fontweight='bold')
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'£{x/1e6:.1f}M'))

monthly = data.set_index('InvoiceDate').resample('M')['InvoiceNo'].nunique()
axes[1].plot(monthly.index, monthly.values, marker='o', color=COLORS[0], linewidth=2)
axes[1].fill_between(monthly.index, monthly.values, alpha=0.15, color=COLORS[0])
axes[1].set_title('Monthly Orders Over Time', fontweight='bold')
axes[1].set_ylabel('Orders')
axes[1].tick_params(axis='x', rotation=45)

top_products = data.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
axes[2].barh(top_products.index[::-1], top_products.values[::-1], color=COLORS[3])
axes[2].set_title('Top 10 Products by Qty', fontweight='bold')

plt.tight_layout()
plt.savefig('images/eda_overview.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. RFM COMPUTATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[3/9] Computing RFM metrics...")
snapshot_date = data['InvoiceDate'].max() + timedelta(days=1)

rfm = data.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'Revenue': 'sum'
})
rfm.columns = ['Recency', 'Frequency', 'Monetary']
print(f"  {len(rfm):,} customers in RFM table")

# RFM distributions
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (col, color, label) in enumerate([
    ('Recency', COLORS[2], 'Days since last purchase'),
    ('Frequency', COLORS[1], 'Number of orders'),
    ('Monetary', COLORS[0], 'Total spend (GBP)')
]):
    axes[i].hist(rfm[col], bins=50, color=color, edgecolor='white', alpha=0.8)
    axes[i].set_title(col, fontweight='bold', fontsize=14)
    axes[i].set_xlabel(label)
    axes[i].set_ylabel('Customers')
    med = rfm[col].median()
    axes[i].axvline(med, color='black', linestyle='--', alpha=0.5, label=f'Median: {med:,.0f}')
    axes[i].legend()
plt.suptitle('Distribution of RFM Metrics', fontweight='bold', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('images/rfm_distributions.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. RFM SCORING & SEGMENTATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[4/9] RFM scoring & segmentation...")

rfm['R_Score'] = pd.qcut(rfm['Recency'], q=4, labels=[4, 3, 2, 1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=4, labels=[1, 2, 3, 4])
rfm['M_Score'] = pd.qcut(rfm['Monetary'], q=4, labels=[1, 2, 3, 4])
rfm['RFM_Score'] = rfm[['R_Score', 'F_Score', 'M_Score']].astype(int).sum(axis=1)

def assign_segment(score):
    if score >= 9: return 'Champions'
    elif score == 8: return 'Loyal'
    elif score == 7: return 'Potential Loyalists'
    elif score == 6: return 'Promising'
    elif score == 5: return 'Need Attention'
    elif score == 4: return 'At Risk'
    else: return 'Lost'

rfm['Segment'] = rfm['RFM_Score'].apply(assign_segment)

# Treemap
segment_colors = {
    'Champions': '#2ecc71', 'Loyal': '#27ae60', 'Potential Loyalists': '#3498db',
    'Promising': '#f39c12', 'Need Attention': '#e67e22', 'At Risk': '#e74c3c', 'Lost': '#95a5a6'
}
seg_data = rfm['Segment'].value_counts()
labels = [f'{s}\n{c:,} ({c/len(rfm)*100:.1f}%)' for s, c in seg_data.items()]
colors = [segment_colors.get(s, '#bdc3c7') for s in seg_data.index]

fig, ax = plt.subplots(figsize=(16, 9))
squarify.plot(sizes=seg_data.values, label=labels, color=colors, alpha=0.85,
              text_kwargs={'fontsize': 12, 'fontweight': 'bold', 'color': 'white'})
ax.set_title('Customer Segments (RFM Analysis)', fontsize=20, fontweight='bold', pad=20)
ax.axis('off')
plt.savefig('images/rfm_segments_treemap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# Segment comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
seg_order = ['Champions', 'Loyal', 'Potential Loyalists', 'Promising', 'Need Attention', 'At Risk', 'Lost']
seg_means = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().reindex(seg_order)
seg_c = [segment_colors[s] for s in seg_order]

for i, (col, title) in enumerate([
    ('Recency', 'Avg Days Since Last Purchase\n(lower is better)'),
    ('Frequency', 'Avg Number of Orders\n(higher is better)'),
    ('Monetary', 'Avg Total Spend (GBP)\n(higher is better)')
]):
    bars = axes[i].barh(seg_order[::-1], seg_means[col].values[::-1], color=seg_c[::-1], edgecolor='white', height=0.7)
    axes[i].set_title(title, fontweight='bold', fontsize=12)
    for bar, val in zip(bars, seg_means[col].values[::-1]):
        axes[i].text(bar.get_width() + max(seg_means[col]) * 0.02, bar.get_y() + bar.get_height() / 2,
                     f'{val:,.0f}', va='center', fontsize=9)
plt.suptitle('How Do Segments Compare?', fontweight='bold', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('images/rfm_segment_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. PREPARE DATA FOR CLUSTERING COMPARISON
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[5/9] Preparing normalized data for clustering...")

rfm_km = pd.DataFrame(index=rfm.index)
rfm_km['Recency'] = stats.boxcox(rfm['Recency'].clip(lower=1))[0]
rfm_km['Frequency'] = stats.boxcox(rfm['Frequency'].clip(lower=1))[0]
rfm_km['Monetary'] = np.cbrt(rfm['Monetary'].clip(lower=0.01))
rfm_km = rfm_km.replace([np.inf, -np.inf], np.nan).dropna()

scaler = StandardScaler()
X = scaler.fit_transform(rfm_km)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. FOUR CLUSTERING TECHNIQUES + COMPARISON
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[6/9] Running 4 clustering techniques...")

comparison = {}

# --- A. K-Means (K=3) ---
print("  [A] K-Means...")
km = KMeans(n_clusters=3, random_state=42, n_init=10)
km_labels = km.fit_predict(X)
comparison['K-Means'] = {
    'labels': km_labels,
    'n_clusters': 3,
    'silhouette': round(silhouette_score(X, km_labels), 4),
    'davies_bouldin': round(davies_bouldin_score(X, km_labels), 4),
    'calinski_harabasz': round(calinski_harabasz_score(X, km_labels), 2),
}

# Elbow method
sse = {}
for k in range(1, 11):
    sse[k] = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(list(sse.keys()), list(sse.values()), 'o-', color=COLORS[1], linewidth=2, markersize=8)
ax.axvline(x=3, color=COLORS[2], linestyle='--', alpha=0.7, label='Optimal K = 3')
ax.set_xlabel('Number of Clusters (K)', fontsize=12)
ax.set_ylabel('SSE', fontsize=12)
ax.set_title('Elbow Method (K-Means)', fontweight='bold', fontsize=14)
ax.set_xticks(range(1, 11))
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig('images/elbow_method.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# --- B. DBSCAN ---
print("  [B] DBSCAN...")
# Try multiple eps values and pick the one with best silhouette (excluding noise)
best_dbscan = {'score': -1, 'eps': 0, 'labels': None}
for eps in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
    db = DBSCAN(eps=eps, min_samples=10)
    db_labels = db.fit_predict(X)
    n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    mask = db_labels != -1
    if n_clusters >= 2 and mask.sum() > 100:
        sc = silhouette_score(X[mask], db_labels[mask])
        if sc > best_dbscan['score']:
            best_dbscan = {'score': sc, 'eps': eps, 'labels': db_labels, 'n_clusters': n_clusters}

if best_dbscan['labels'] is not None:
    db_labels = best_dbscan['labels']
    mask = db_labels != -1
    noise_pct = round((db_labels == -1).sum() / len(db_labels) * 100, 1)
    comparison['DBSCAN'] = {
        'labels': db_labels,
        'n_clusters': best_dbscan['n_clusters'],
        'eps': best_dbscan['eps'],
        'noise_pct': noise_pct,
        'silhouette': round(silhouette_score(X[mask], db_labels[mask]), 4),
        'davies_bouldin': round(davies_bouldin_score(X[mask], db_labels[mask]), 4),
        'calinski_harabasz': round(calinski_harabasz_score(X[mask], db_labels[mask]), 2),
    }
    print(f"    Best eps={best_dbscan['eps']}, {best_dbscan['n_clusters']} clusters, {noise_pct}% noise")
else:
    comparison['DBSCAN'] = {
        'labels': np.zeros(len(X), dtype=int), 'n_clusters': 1,
        'silhouette': 0, 'davies_bouldin': 99, 'calinski_harabasz': 0,
        'noise_pct': 100, 'eps': 'N/A'
    }

# --- C. Hierarchical (Agglomerative) ---
print("  [C] Hierarchical (Agglomerative)...")
agg = AgglomerativeClustering(n_clusters=3, linkage='ward')
agg_labels = agg.fit_predict(X)
comparison['Hierarchical'] = {
    'labels': agg_labels,
    'n_clusters': 3,
    'silhouette': round(silhouette_score(X, agg_labels), 4),
    'davies_bouldin': round(davies_bouldin_score(X, agg_labels), 4),
    'calinski_harabasz': round(calinski_harabasz_score(X, agg_labels), 2),
}

# Dendrogram (on sample for performance)
np.random.seed(42)
sample_idx = np.random.choice(len(X), 200, replace=False)
Z = linkage(X[sample_idx], method='ward')

fig, ax = plt.subplots(figsize=(14, 5))
dendrogram(Z, truncate_mode='lastp', p=30, leaf_rotation=90, leaf_font_size=8,
           show_contracted=True, ax=ax)
ax.set_title('Hierarchical Clustering Dendrogram (200 sample)', fontweight='bold', fontsize=14)
ax.set_xlabel('Cluster Size')
ax.set_ylabel('Distance')
ax.axhline(y=15, color='red', linestyle='--', alpha=0.7, label='Cut at 3 clusters')
ax.legend()
plt.tight_layout()
plt.savefig('images/dendrogram.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# --- D. Gaussian Mixture Model ---
print("  [D] Gaussian Mixture Model...")
gmm = GaussianMixture(n_components=3, random_state=42, covariance_type='full')
gmm_labels = gmm.fit_predict(X)
comparison['GMM'] = {
    'labels': gmm_labels,
    'n_clusters': 3,
    'silhouette': round(silhouette_score(X, gmm_labels), 4),
    'davies_bouldin': round(davies_bouldin_score(X, gmm_labels), 4),
    'calinski_harabasz': round(calinski_harabasz_score(X, gmm_labels), 2),
    'bic': round(gmm.bic(X), 2),
    'aic': round(gmm.aic(X), 2),
}

# --- COMPARISON CHART ---
print("\n  Comparison Results:")
print(f"  {'Method':<16} {'Clusters':>8} {'Silhouette':>11} {'Davies-B':>10} {'Calinski-H':>12}")
print("  " + "-" * 60)
for name, m in comparison.items():
    print(f"  {name:<16} {m['n_clusters']:>8} {m['silhouette']:>11.4f} {m['davies_bouldin']:>10.4f} {m['calinski_harabasz']:>12.2f}")

# Comparison bar chart
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
methods = list(comparison.keys())
method_colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6']

# Silhouette (higher is better)
vals = [comparison[m]['silhouette'] for m in methods]
bars = axes[0].bar(methods, vals, color=method_colors, edgecolor='white', width=0.6)
axes[0].set_title('Silhouette Score\n(higher = better separation)', fontweight='bold', fontsize=12)
axes[0].set_ylim(0, max(vals) * 1.3)
for bar, val in zip(bars, vals):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', fontweight='bold', fontsize=10)
best_sil = methods[np.argmax(vals)]
axes[0].bar(methods.index(best_sil), vals[methods.index(best_sil)],
            color=method_colors[methods.index(best_sil)], edgecolor='gold', linewidth=3, width=0.6)

# Davies-Bouldin (lower is better)
vals = [comparison[m]['davies_bouldin'] for m in methods]
bars = axes[1].bar(methods, vals, color=method_colors, edgecolor='white', width=0.6)
axes[1].set_title('Davies-Bouldin Index\n(lower = tighter clusters)', fontweight='bold', fontsize=12)
for bar, val in zip(bars, vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.4f}', ha='center', fontweight='bold', fontsize=10)
best_db = methods[np.argmin(vals)]
axes[1].bar(methods.index(best_db), vals[methods.index(best_db)],
            color=method_colors[methods.index(best_db)], edgecolor='gold', linewidth=3, width=0.6)

# Calinski-Harabasz (higher is better)
vals = [comparison[m]['calinski_harabasz'] for m in methods]
bars = axes[2].bar(methods, vals, color=method_colors, edgecolor='white', width=0.6)
axes[2].set_title('Calinski-Harabasz Index\n(higher = better defined)', fontweight='bold', fontsize=12)
for bar, val in zip(bars, vals):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{val:,.0f}', ha='center', fontweight='bold', fontsize=10)
best_ch = methods[np.argmax(vals)]
axes[2].bar(methods.index(best_ch), vals[methods.index(best_ch)],
            color=method_colors[methods.index(best_ch)], edgecolor='gold', linewidth=3, width=0.6)

plt.suptitle('Clustering Technique Comparison (Gold Border = Winner)', fontweight='bold', fontsize=15, y=1.03)
plt.tight_layout()
plt.savefig('images/technique_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/technique_comparison.png")

# Assign best method (K-Means) clusters to rfm
best_cl = km_labels
cluster_summary_df = pd.DataFrame({'Cluster': best_cl}, index=rfm_km.index)
rfm.loc[rfm_km.index, 'Cluster'] = best_cl
rfm = rfm.dropna(subset=['Cluster'])
rfm['Cluster'] = rfm['Cluster'].astype(int)

cs = rfm.groupby('Cluster').agg(
    Customers=('Recency', 'count'), Avg_Recency=('Recency', 'mean'),
    Avg_Frequency=('Frequency', 'mean'), Avg_Monetary=('Monetary', 'mean')).round(1)
best = cs['Avg_Monetary'].idxmax()
worst = cs['Avg_Recency'].idxmax()
middle = [c for c in cs.index if c not in [best, worst]][0]
cluster_names = {best: 'Best Customers', worst: 'Churned / Lost', middle: 'Average Customers'}
rfm['Cluster_Name'] = rfm['Cluster'].map(cluster_names)

# K-Means snake plot
cluster_colors_map = {'Best Customers': '#2ecc71', 'Average Customers': '#3498db', 'Churned / Lost': '#e74c3c'}
df_plot = pd.DataFrame(X, columns=['Recency', 'Frequency', 'Monetary'], index=rfm_km.index)
df_plot['Cluster'] = rfm.loc[rfm_km.index, 'Cluster_Name'].values
df_melt = df_plot.melt(id_vars='Cluster', var_name='Metric', value_name='Value')

fig, ax = plt.subplots(figsize=(12, 6))
for name, color in cluster_colors_map.items():
    sub = df_melt[df_melt['Cluster'] == name]
    means = sub.groupby('Metric')['Value'].mean()
    ax.plot(means.index, means.values, 'o-', label=name, color=color, linewidth=3, markersize=10)
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='Average')
ax.set_ylabel('Normalized Value', fontsize=12)
ax.set_title('K-Means Clusters: Profile Comparison', fontweight='bold', fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('images/kmeans_snake_plot.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# Cluster pie + revenue
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
cc = rfm['Cluster_Name'].value_counts()
pc = [cluster_colors_map[n] for n in cc.index]
axes[0].pie(cc.values, labels=cc.index, autopct='%1.1f%%', colors=pc, startangle=90,
            textprops={'fontsize': 12}, pctdistance=0.75,
            wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2))
axes[0].set_title('Cluster Distribution', fontweight='bold', fontsize=14)

cr = rfm.groupby('Cluster_Name')['Monetary'].sum().sort_values(ascending=True)
rc = [cluster_colors_map[n] for n in cr.index]
bars = axes[1].barh(cr.index, cr.values, color=rc, edgecolor='white', height=0.5)
axes[1].set_title('Revenue Contribution', fontweight='bold', fontsize=14)
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'£{x/1e6:.1f}M'))
for bar, val in zip(bars, cr.values):
    pct = val / cr.sum() * 100
    axes[1].text(bar.get_width() + cr.max() * 0.02, bar.get_y() + bar.get_height() / 2,
                 f'{pct:.1f}%', va='center', fontweight='bold', fontsize=11)
plt.tight_layout()
plt.savefig('images/kmeans_clusters.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7. PRODUCT ANALYTICS: COHORT ANALYSIS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[7/9] Product analytics — cohort analysis...")

data['OrderMonth'] = data['InvoiceDate'].dt.to_period('M')
data['CohortMonth'] = data.groupby('CustomerID')['InvoiceDate'].transform('min').dt.to_period('M')
data['CohortIndex'] = (data['OrderMonth'] - data['CohortMonth']).apply(lambda x: x.n)

cohort_data = data.groupby(['CohortMonth', 'CohortIndex'])['CustomerID'].nunique().reset_index()
cohort_data.columns = ['CohortMonth', 'CohortIndex', 'Customers']
cohort_pivot = cohort_data.pivot(index='CohortMonth', columns='CohortIndex', values='Customers')
cohort_size = cohort_pivot.iloc[:, 0]
cohort_pct = cohort_pivot.divide(cohort_size, axis=0) * 100

fig, ax = plt.subplots(figsize=(16, 8))
sns.heatmap(cohort_pct.iloc[:, :13], annot=True, fmt='.0f', cmap='YlGnBu',
            linewidths=0.5, ax=ax, vmin=0, vmax=50,
            cbar_kws={'label': 'Retention %', 'shrink': 0.8})
ax.set_title('Monthly Cohort Retention Analysis', fontweight='bold', fontsize=16, pad=15)
ax.set_xlabel('Months Since First Purchase', fontsize=12)
ax.set_ylabel('Cohort (First Purchase Month)', fontsize=12)
ax.set_yticklabels([str(p) for p in cohort_pct.index[:13]], rotation=0)
plt.tight_layout()
plt.savefig('images/cohort_retention.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/cohort_retention.png")

# Average retention curve
avg_retention = cohort_pct.mean(axis=0).iloc[:13]
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(avg_retention.index, avg_retention.values, 'o-', color=COLORS[1], linewidth=2.5, markersize=8)
ax.fill_between(avg_retention.index, avg_retention.values, alpha=0.1, color=COLORS[1])
ax.set_xlabel('Months Since First Purchase', fontsize=12)
ax.set_ylabel('Retention Rate (%)', fontsize=12)
ax.set_title('Average Customer Retention Curve', fontweight='bold', fontsize=14)
ax.set_xticks(range(13))
ax.set_ylim(0, 105)
ax.axhline(y=avg_retention.values[1] if len(avg_retention) > 1 else 0, color='red', linestyle='--', alpha=0.5,
           label=f'Month 1 retention: {avg_retention.values[1]:.0f}%' if len(avg_retention) > 1 else '')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('images/retention_curve.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/retention_curve.png")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 8. PRODUCT ANALYTICS: CLV & REVENUE CONCENTRATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[8/9] Product analytics — CLV & revenue analysis...")

# Revenue concentration (Pareto/Lorenz)
sorted_rev = rfm['Monetary'].sort_values(ascending=True).values
cum_rev = np.cumsum(sorted_rev) / sorted_rev.sum() * 100
cum_cust = np.arange(1, len(sorted_rev) + 1) / len(sorted_rev) * 100

# Find 80/20
idx_80 = np.argmin(np.abs(cum_rev - 80))
top_pct = 100 - cum_cust[idx_80]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Lorenz curve
axes[0].plot(cum_cust, cum_rev, color=COLORS[1], linewidth=2.5, label='Actual')
axes[0].plot([0, 100], [0, 100], 'k--', alpha=0.3, label='Perfect equality')
axes[0].fill_between(cum_cust, cum_rev, alpha=0.1, color=COLORS[1])
axes[0].axhline(y=80, color='red', linestyle=':', alpha=0.5)
axes[0].axvline(x=cum_cust[idx_80], color='red', linestyle=':', alpha=0.5)
axes[0].annotate(f'Top {top_pct:.0f}% of customers\ngenerate 80% of revenue',
                xy=(cum_cust[idx_80], 80), fontsize=11, fontweight='bold', color='red',
                xytext=(30, 50), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='red'))
axes[0].set_xlabel('% of Customers (sorted by spend)', fontsize=12)
axes[0].set_ylabel('% of Total Revenue', fontsize=12)
axes[0].set_title('Revenue Concentration (Lorenz Curve)', fontweight='bold', fontsize=14)
axes[0].legend(fontsize=11)

# CLV distribution by segment
seg_order = ['Champions', 'Loyal', 'Potential Loyalists', 'Promising', 'Need Attention', 'At Risk', 'Lost']
clv_data = [rfm[rfm['Segment'] == s]['Monetary'].values for s in seg_order if s in rfm['Segment'].values]
seg_labels = [s for s in seg_order if s in rfm['Segment'].values]
seg_colors_list = [segment_colors[s] for s in seg_labels]

bp = axes[1].boxplot(clv_data, labels=seg_labels, patch_artist=True, vert=True, showfliers=False)
for patch, color in zip(bp['boxes'], seg_colors_list):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1].set_ylabel('Customer Lifetime Value (GBP)', fontsize=12)
axes[1].set_title('CLV Distribution by Segment', fontweight='bold', fontsize=14)
axes[1].tick_params(axis='x', rotation=35)
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'£{x:,.0f}'))

plt.tight_layout()
plt.savefig('images/revenue_analytics.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/revenue_analytics.png")

# Purchase frequency over time
monthly_rev = data.set_index('InvoiceDate').resample('M').agg(
    Revenue=('Revenue', 'sum'),
    Customers=('CustomerID', 'nunique'),
    Orders=('InvoiceNo', 'nunique'),
    AOV=('Revenue', 'mean')
)
monthly_rev['Revenue_per_Customer'] = monthly_rev['Revenue'] / monthly_rev['Customers']

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

axes[0, 0].bar(monthly_rev.index, monthly_rev['Revenue'], color=COLORS[0], width=25)
axes[0, 0].set_title('Monthly Revenue', fontweight='bold')
axes[0, 0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'£{x/1e6:.1f}M'))
axes[0, 0].tick_params(axis='x', rotation=45)

axes[0, 1].plot(monthly_rev.index, monthly_rev['Customers'], 'o-', color=COLORS[1], linewidth=2)
axes[0, 1].set_title('Monthly Active Customers', fontweight='bold')
axes[0, 1].tick_params(axis='x', rotation=45)

axes[1, 0].plot(monthly_rev.index, monthly_rev['Orders'] / monthly_rev['Customers'], 'o-', color=COLORS[3], linewidth=2)
axes[1, 0].set_title('Orders per Customer (Engagement)', fontweight='bold')
axes[1, 0].tick_params(axis='x', rotation=45)

axes[1, 1].bar(monthly_rev.index, monthly_rev['Revenue_per_Customer'], color=COLORS[4], width=25)
axes[1, 1].set_title('Revenue per Customer', fontweight='bold')
axes[1, 1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
axes[1, 1].tick_params(axis='x', rotation=45)

plt.suptitle('Product Metrics Over Time', fontweight='bold', fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig('images/product_metrics.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/product_metrics.png")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 9. SAVE ALL RESULTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[9/9] Saving results...")

output = rfm[['Recency', 'Frequency', 'Monetary', 'RFM_Score', 'Segment', 'Cluster', 'Cluster_Name']].copy()
output.to_csv('data/customer_segments.csv')

# Build results JSON
results = {
    "raw_rows": int(raw_rows),
    "clean_rows": int(clean_rows),
    "total_customers": int(total_customers),
    "countries": int(countries),
    "total_revenue": round(float(total_revenue), 2),
    "date_start": str(data['InvoiceDate'].min().date()),
    "date_end": str(data['InvoiceDate'].max().date()),
    "pareto_top_pct": round(float(top_pct), 1),
    "retention_month1": round(float(avg_retention.values[1]), 1) if len(avg_retention) > 1 else 0,
    "rfm_segments": {},
    "kmeans_clusters": {},
    "technique_comparison": {},
    "elbow_sse": {str(k): round(v, 2) for k, v in sse.items()},
}

# RFM segments
rfm_agg = rfm.groupby('Segment').agg(
    count=('Recency', 'count'), avg_recency=('Recency', 'mean'),
    avg_frequency=('Frequency', 'mean'), avg_monetary=('Monetary', 'mean'),
    total_revenue=('Monetary', 'sum')).round(1)
for seg, row in rfm_agg.iterrows():
    results["rfm_segments"][seg] = {
        "count": int(row['count']),
        "pct": round(float(row['count'] / len(rfm) * 100), 1),
        "avg_recency": round(float(row['avg_recency'])),
        "avg_frequency": round(float(row['avg_frequency'])),
        "avg_monetary": round(float(row['avg_monetary'])),
        "total_revenue": round(float(row['total_revenue'])),
        "revenue_share": round(float(row['total_revenue'] / rfm['Monetary'].sum() * 100), 1),
    }

# K-Means clusters
for cl, row in cs.iterrows():
    name = cluster_names[cl]
    results["kmeans_clusters"][name] = {
        "count": int(row['Customers']),
        "pct": round(float(row['Customers'] / len(rfm) * 100), 1),
        "avg_recency": round(float(row['Avg_Recency'])),
        "avg_frequency": round(float(row['Avg_Frequency'])),
        "avg_monetary": round(float(row['Avg_Monetary'])),
    }

# Technique comparison
for name, m in comparison.items():
    results["technique_comparison"][name] = {
        "n_clusters": m['n_clusters'],
        "silhouette": m['silhouette'],
        "davies_bouldin": m['davies_bouldin'],
        "calinski_harabasz": m['calinski_harabasz'],
    }
    if 'noise_pct' in m:
        results["technique_comparison"][name]['noise_pct'] = m['noise_pct']
    if 'bic' in m:
        results["technique_comparison"][name]['bic'] = m['bic']

with open('results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"  Saved: data/customer_segments.csv ({len(rfm):,} rows)")
print(f"  Saved: results.json")
print(f"  Saved: {len(os.listdir('images'))} images")

print("\n" + "=" * 65)
print("  ALL DONE!")
print("=" * 65)
