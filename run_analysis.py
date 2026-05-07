"""
Run the full Customer Segmentation analysis and generate all outputs.
This script produces:
  - images/*.png (all visualizations)
  - data/customer_segments.csv (segmented customer data)
  - results.json (summary stats for dashboard/README)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
from datetime import timedelta
import squarify
import json
import os
import warnings

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100

COLORS = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22']
sns.set_palette(COLORS)

os.makedirs('images', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 60)
print("  CUSTOMER SEGMENTATION ANALYSIS")
print("=" * 60)

# ── 1. LOAD DATA ──────────────────────────────────────────
print("\n[1/7] Loading data...")
data = pd.read_excel('data/Online Retail.xlsx')
print(f"  Raw: {len(data):,} rows, {data.shape[1]} columns")
print(f"  Date range: {data['InvoiceDate'].min()} to {data['InvoiceDate'].max()}")
print(f"  Countries: {data['Country'].nunique()}")

raw_rows = len(data)
raw_customers = data['CustomerID'].nunique()

# ── 2. CLEAN DATA ─────────────────────────────────────────
print("\n[2/7] Cleaning data...")
missing_before = data.isnull().sum()
print(f"  Missing CustomerID: {missing_before['CustomerID']:,}")
print(f"  Missing Description: {missing_before['Description']:,}")

data = data.dropna(subset=['CustomerID'])
data = data[~data['InvoiceNo'].astype(str).str.startswith('C')]
data = data[data['Quantity'] > 0]
data = data[data['UnitPrice'] > 0]

clean_rows = len(data)
clean_customers = data['CustomerID'].nunique()
countries = data['Country'].nunique()

data['Revenue'] = data['Quantity'] * data['UnitPrice']
total_revenue = data['Revenue'].sum()

print(f"  After cleaning: {clean_rows:,} rows ({raw_rows - clean_rows:,} removed)")
print(f"  Unique customers: {clean_customers:,}")
print(f"  Total revenue: £{total_revenue:,.0f}")

# ── 3. EDA PLOTS ──────────────────────────────────────────
print("\n[3/7] Generating EDA visualizations...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Top 10 countries by revenue
country_rev = data.groupby('Country')['Revenue'].sum().sort_values(ascending=False).head(10)
axes[0].barh(country_rev.index[::-1], country_rev.values[::-1], color=COLORS[1])
axes[0].set_title('Top 10 Countries by Revenue', fontweight='bold', fontsize=13)
axes[0].set_xlabel('Revenue (GBP)')
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'£{x/1e6:.1f}M'))

# Orders over time
monthly = data.set_index('InvoiceDate').resample('M')['InvoiceNo'].nunique()
axes[1].plot(monthly.index, monthly.values, marker='o', color=COLORS[0], linewidth=2)
axes[1].fill_between(monthly.index, monthly.values, alpha=0.15, color=COLORS[0])
axes[1].set_title('Monthly Orders Over Time', fontweight='bold', fontsize=13)
axes[1].set_ylabel('Number of Orders')
axes[1].tick_params(axis='x', rotation=45)

# Top 10 products
top_products = data.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
axes[2].barh(top_products.index[::-1], top_products.values[::-1], color=COLORS[3])
axes[2].set_title('Top 10 Products by Qty Sold', fontweight='bold', fontsize=13)
axes[2].set_xlabel('Quantity')

plt.tight_layout()
plt.savefig('images/eda_overview.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/eda_overview.png")

# ── 4. RFM CALCULATION ────────────────────────────────────
print("\n[4/7] Computing RFM metrics...")
snapshot_date = data['InvoiceDate'].max() + timedelta(days=1)

rfm = data.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'Revenue': 'sum'
})
rfm.columns = ['Recency', 'Frequency', 'Monetary']

print(f"  Snapshot date: {snapshot_date.date()}")
print(f"  Customers in RFM: {len(rfm):,}")
print(f"  Recency range: {rfm['Recency'].min()} - {rfm['Recency'].max()} days")
print(f"  Frequency range: {rfm['Frequency'].min()} - {rfm['Frequency'].max()} orders")
print(f"  Monetary range: £{rfm['Monetary'].min():,.0f} - £{rfm['Monetary'].max():,.0f}")

# RFM distribution plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (col, color, label) in enumerate([
    ('Recency', COLORS[2], 'Days since last purchase'),
    ('Frequency', COLORS[1], 'Number of orders'),
    ('Monetary', COLORS[0], 'Total spend (GBP)')
]):
    axes[i].hist(rfm[col], bins=50, color=color, edgecolor='white', alpha=0.8)
    axes[i].set_title(col, fontweight='bold', fontsize=14)
    axes[i].set_xlabel(label)
    axes[i].set_ylabel('Number of Customers')
    median_val = rfm[col].median()
    axes[i].axvline(median_val, color='black', linestyle='--', alpha=0.5, label=f'Median: {median_val:,.0f}')
    axes[i].legend()

plt.suptitle('Distribution of RFM Metrics Across All Customers', fontweight='bold', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('images/rfm_distributions.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/rfm_distributions.png")

# ── 5. RFM SCORING & SEGMENTATION ────────────────────────
print("\n[5/7] Scoring and segmenting customers (RFM)...")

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

segment_summary = rfm.groupby('Segment').agg(
    Customers=('Recency', 'count'),
    Avg_Recency=('Recency', 'mean'),
    Avg_Frequency=('Frequency', 'mean'),
    Avg_Monetary=('Monetary', 'mean')
).round(1)
segment_summary['Pct'] = (segment_summary['Customers'] / len(rfm) * 100).round(1)
segment_summary = segment_summary.sort_values('Avg_Monetary', ascending=False)

print("\n  RFM Segment Summary:")
print("  " + "-" * 70)
for seg, row in segment_summary.iterrows():
    print(f"  {seg:<22} {int(row['Customers']):>5} ({row['Pct']:>5.1f}%)  "
          f"R={row['Avg_Recency']:>6.0f}d  F={row['Avg_Frequency']:>5.0f}  M=£{row['Avg_Monetary']:>8,.0f}")

# Treemap
segment_colors = {
    'Champions': '#2ecc71', 'Loyal': '#27ae60', 'Potential Loyalists': '#3498db',
    'Promising': '#f39c12', 'Need Attention': '#e67e22', 'At Risk': '#e74c3c', 'Lost': '#95a5a6'
}

seg_data = rfm['Segment'].value_counts()
labels = [f'{seg}\n{count:,} customers\n({count/len(rfm)*100:.1f}%)' for seg, count in seg_data.items()]
colors = [segment_colors.get(seg, '#bdc3c7') for seg in seg_data.index]

fig, ax = plt.subplots(figsize=(16, 9))
squarify.plot(sizes=seg_data.values, label=labels, color=colors, alpha=0.85,
              text_kwargs={'fontsize': 12, 'fontweight': 'bold', 'color': 'white'})
ax.set_title('Customer Segments (RFM Analysis)', fontsize=20, fontweight='bold', pad=20)
ax.axis('off')
plt.savefig('images/rfm_segments_treemap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/rfm_segments_treemap.png")

# Segment comparison bars
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
segment_order = ['Champions', 'Loyal', 'Potential Loyalists', 'Promising', 'Need Attention', 'At Risk', 'Lost']
seg_means = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().reindex(segment_order)
seg_colors_list = [segment_colors[s] for s in segment_order]

for i, (col, title) in enumerate([
    ('Recency', 'Avg Days Since Last Purchase\n(lower is better)'),
    ('Frequency', 'Avg Number of Orders\n(higher is better)'),
    ('Monetary', 'Avg Total Spend (GBP)\n(higher is better)')
]):
    bars = axes[i].barh(segment_order[::-1], seg_means[col].values[::-1],
                        color=seg_colors_list[::-1], edgecolor='white', height=0.7)
    axes[i].set_title(title, fontweight='bold', fontsize=12)
    for bar, val in zip(bars, seg_means[col].values[::-1]):
        axes[i].text(bar.get_width() + max(seg_means[col]) * 0.02, bar.get_y() + bar.get_height() / 2,
                     f'{val:,.0f}', va='center', fontsize=9)

plt.suptitle('How Do Segments Compare?', fontweight='bold', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('images/rfm_segment_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/rfm_segment_comparison.png")

# ── 6. K-MEANS CLUSTERING ────────────────────────────────
print("\n[6/7] Running K-Means clustering...")

rfm_km = pd.DataFrame(index=rfm.index)
# Box-Cox requires strictly positive values
rfm_km['Recency'] = stats.boxcox(rfm['Recency'].clip(lower=1))[0]
rfm_km['Frequency'] = stats.boxcox(rfm['Frequency'].clip(lower=1))[0]
rfm_km['Monetary'] = np.cbrt(rfm['Monetary'].clip(lower=0.01))  # clip near-zero

# Drop any remaining NaN/inf
rfm_km = rfm_km.replace([np.inf, -np.inf], np.nan).dropna()

scaler = StandardScaler()
rfm_normalized = scaler.fit_transform(rfm_km)

# Elbow method
sse = {}
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(rfm_normalized)
    sse[k] = kmeans.inertia_

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(list(sse.keys()), list(sse.values()), 'o-', color=COLORS[1], linewidth=2, markersize=8)
ax.axvline(x=3, color=COLORS[2], linestyle='--', alpha=0.7, label='Optimal K = 3')
ax.set_xlabel('Number of Clusters (K)', fontsize=12)
ax.set_ylabel('Sum of Squared Errors (SSE)', fontsize=12)
ax.set_title('Elbow Method: Finding the Optimal Number of Clusters', fontweight='bold', fontsize=14)
ax.set_xticks(range(1, 11))
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig('images/elbow_method.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/elbow_method.png")

# Fit K=3
model = KMeans(n_clusters=3, random_state=42, n_init=10)
# Assign clusters only to rows that survived cleaning
labels = model.fit_predict(rfm_normalized)
rfm.loc[rfm_km.index, 'Cluster'] = labels
# Drop any customers that didn't get clustered (very rare edge cases)
rfm = rfm.dropna(subset=['Cluster'])
rfm['Cluster'] = rfm['Cluster'].astype(int)

cluster_summary = rfm.groupby('Cluster').agg(
    Customers=('Recency', 'count'),
    Avg_Recency=('Recency', 'mean'),
    Avg_Frequency=('Frequency', 'mean'),
    Avg_Monetary=('Monetary', 'mean')
).round(1)

best = cluster_summary['Avg_Monetary'].idxmax()
worst = cluster_summary['Avg_Recency'].idxmax()
middle = [c for c in cluster_summary.index if c not in [best, worst]][0]

cluster_names = {best: 'Best Customers', worst: 'Churned / Lost', middle: 'Average Customers'}
rfm['Cluster_Name'] = rfm['Cluster'].map(cluster_names)

print("\n  K-Means Cluster Summary:")
print("  " + "-" * 70)
for cl, row in cluster_summary.iterrows():
    name = cluster_names[cl]
    pct = row['Customers'] / len(rfm) * 100
    print(f"  Cluster {cl} ({name:<20}) {int(row['Customers']):>5} ({pct:>5.1f}%)  "
          f"R={row['Avg_Recency']:>6.0f}d  F={row['Avg_Frequency']:>5.0f}  M=£{row['Avg_Monetary']:>8,.0f}")

# Snake plot
cluster_colors = {'Best Customers': '#2ecc71', 'Average Customers': '#3498db', 'Churned / Lost': '#e74c3c'}

df_plot = pd.DataFrame(rfm_normalized, columns=['Recency', 'Frequency', 'Monetary'], index=rfm_km.index)
df_plot['Cluster'] = rfm.loc[rfm_km.index, 'Cluster_Name'].values

df_melt = df_plot.melt(id_vars='Cluster', var_name='Metric', value_name='Normalized Value')

fig, ax = plt.subplots(figsize=(12, 6))
for name, color in cluster_colors.items():
    subset = df_melt[df_melt['Cluster'] == name]
    means = subset.groupby('Metric')['Normalized Value'].mean()
    ax.plot(means.index, means.values, 'o-', label=name, color=color, linewidth=3, markersize=10)

ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.set_ylabel('Normalized Value (0 = average customer)', fontsize=12)
ax.set_title('K-Means Clusters: How Each Group Differs', fontweight='bold', fontsize=14)
ax.legend(fontsize=12, loc='upper right')
ax.tick_params(axis='x', labelsize=12)
ax.annotate('Higher = bought longer ago', xy=(0, ax.get_ylim()[1] * 0.85), fontsize=9, color='gray', style='italic')
ax.annotate('Higher = buys more often', xy=(1, ax.get_ylim()[1] * 0.85), fontsize=9, color='gray', style='italic')
ax.annotate('Higher = spends more', xy=(2, ax.get_ylim()[1] * 0.85), fontsize=9, color='gray', style='italic')

plt.tight_layout()
plt.savefig('images/kmeans_snake_plot.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/kmeans_snake_plot.png")

# Cluster pie + revenue
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

cluster_counts = rfm['Cluster_Name'].value_counts()
pie_colors = [cluster_colors[n] for n in cluster_counts.index]
wedges, texts, autotexts = axes[0].pie(
    cluster_counts.values, labels=cluster_counts.index,
    autopct='%1.1f%%', colors=pie_colors, startangle=90,
    textprops={'fontsize': 12}, pctdistance=0.75,
    wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2)
)
for autotext in autotexts:
    autotext.set_fontweight('bold')
axes[0].set_title('Cluster Distribution', fontweight='bold', fontsize=14)

cluster_rev = rfm.groupby('Cluster_Name')['Monetary'].sum().sort_values(ascending=True)
rev_colors = [cluster_colors[n] for n in cluster_rev.index]
bars = axes[1].barh(cluster_rev.index, cluster_rev.values, color=rev_colors, edgecolor='white', height=0.5)
axes[1].set_title('Revenue Contribution by Cluster', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Total Revenue (GBP)')
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'£{x/1e6:.1f}M'))
for bar, val in zip(bars, cluster_rev.values):
    pct = val / cluster_rev.sum() * 100
    axes[1].text(bar.get_width() + cluster_rev.max() * 0.02, bar.get_y() + bar.get_height() / 2,
                 f'{pct:.1f}%', va='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig('images/kmeans_clusters.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved: images/kmeans_clusters.png")

# ── 7. SAVE RESULTS ──────────────────────────────────────
print("\n[7/7] Saving results...")

output = rfm[['Recency', 'Frequency', 'Monetary', 'RFM_Score', 'Segment', 'Cluster', 'Cluster_Name']].copy()
output.to_csv('data/customer_segments.csv')
print("  Saved: data/customer_segments.csv")

# Build results JSON for dashboard/README
results = {
    "raw_rows": int(raw_rows),
    "clean_rows": int(clean_rows),
    "removed_rows": int(raw_rows - clean_rows),
    "total_customers": int(clean_customers),
    "countries": int(countries),
    "total_revenue": round(float(total_revenue), 2),
    "date_start": str(data['InvoiceDate'].min().date()),
    "date_end": str(data['InvoiceDate'].max().date()),
    "rfm_segments": {},
    "kmeans_clusters": {},
    "elbow_sse": {str(k): round(v, 2) for k, v in sse.items()},
}

for cl, row in cluster_summary.iterrows():
    name = cluster_names[cl]
    results["kmeans_clusters"][name] = {
        "count": int(row['Customers']),
        "pct": round(float(row['Customers'] / len(rfm) * 100), 1),
        "avg_recency": round(float(row['Avg_Recency']), 0),
        "avg_frequency": round(float(row['Avg_Frequency']), 0),
        "avg_monetary": round(float(row['Avg_Monetary']), 0),
    }

rfm_seg_summary = rfm.groupby('Segment').agg(
    Customers=('Recency', 'count'),
    Avg_Recency=('Recency', 'mean'),
    Avg_Frequency=('Frequency', 'mean'),
    Avg_Monetary=('Monetary', 'mean'),
    Total_Revenue=('Monetary', 'sum'),
).round(1)

for seg, row in rfm_seg_summary.iterrows():
    results["rfm_segments"][seg] = {
        "count": int(row['Customers']),
        "pct": round(float(row['Customers'] / len(rfm) * 100), 1),
        "avg_recency": round(float(row['Avg_Recency']), 0),
        "avg_frequency": round(float(row['Avg_Frequency']), 0),
        "avg_monetary": round(float(row['Avg_Monetary']), 0),
        "total_revenue": round(float(row['Total_Revenue']), 0),
    }

with open('results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("  Saved: results.json")

print("\n" + "=" * 60)
print("  ALL DONE!")
print("=" * 60)
print(f"\n  Images generated: {len(os.listdir('images'))} files")
print(f"  Customer segments: {len(rfm):,} customers segmented")
print(f"  Total revenue analyzed: £{total_revenue:,.0f}")
print()
