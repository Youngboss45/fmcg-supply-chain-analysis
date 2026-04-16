# =============================================================================
# FMCG Supply Chain & Inventory Optimisation Analysis
# =============================================================================
# Dataset : Kaggle — Supply Chain Analysis (amirmotefaker)
# Tools   : Python, pandas, numpy, scipy, matplotlib, seaborn
# Pipeline: Ingestion → Cleaning → Modelling → Analysis → Visualisation
# =============================================================================

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
import os
warnings.filterwarnings('ignore')

# ── OUTPUT DIRECTORY ─────────────────────────────────────────────────────────
os.makedirs('charts', exist_ok=True)

# ── CHART STYLE ──────────────────────────────────────────────────────────────
BLUE   = '#1F4E8C'
RED    = '#C0392B'
GREEN  = '#1E6B3A'
AMBER  = '#D68910'
TEAL   = '#0D6E8A'
GREY   = '#95A5A6'
DGREY  = '#2C3E50'
CORAL  = '#E74C3C'

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'grid.color':        '#EEEEEE',
    'grid.linewidth':    0.6,
    'axes.labelcolor':   DGREY,
    'axes.titlecolor':   DGREY,
    'xtick.color':       DGREY,
    'ytick.color':       DGREY,
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
})


# =============================================================================
# STEP 1 — DATA INGESTION & PROFILING
# =============================================================================
print("=" * 60)
print("STEP 1 — DATA INGESTION & PROFILING")
print("=" * 60)

df = pd.read_csv('data/supply_chain_data.csv')

print(f"\nShape         : {df.shape}")
print(f"Null values   : {df.isnull().sum().sum()}")
print(f"\nColumn dtypes :\n{df.dtypes}")
print(f"\nFirst 3 rows  :\n{df.head(3).to_string()}")
print(f"\nNumeric summary:\n{df.describe().round(2).to_string()}")

# Categorical unique values
cat_cols = df.select_dtypes(include=['object', 'str']).columns
print("\nCategorical columns:")
for c in cat_cols:
    print(f"  {c}: {df[c].nunique()} unique → {list(df[c].unique()[:5])}")

# Investigate the two lead time columns
print(f"\nLead times vs Lead time correlation: "
      f"{df['Lead times'].corr(df['Lead time']):.4f}")
print("(Near-zero → they measure different things — keep both, rename)")


# =============================================================================
# STEP 2 — DATA CLEANING & VALIDATION
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2 — DATA CLEANING & VALIDATION")
print("=" * 60)

# ── 1. Resolve duplicate lead time columns ────────────────────────────────────
# 'Lead times' = supplier lead time (days from PO to receipt)
# 'Lead time'  = total end-to-end supply chain lead time
# Correlation = -0.003 → genuinely different measures → keep both, rename
df = df.rename(columns={
    'Lead times': 'supplier_lead_time',
    'Lead time':  'total_lead_time'
})

# ── 2. Standardise all column names ──────────────────────────────────────────
df.columns = (df.columns
              .str.strip()
              .str.lower()
              .str.replace(' ', '_', regex=False)
              .str.replace('/', '_', regex=False))

# ── 3. Standardise categorical values ────────────────────────────────────────
df['product_type']       = df['product_type'].str.strip().str.lower()
df['supplier_name']      = df['supplier_name'].str.strip()
df['inspection_results'] = df['inspection_results'].str.strip().str.lower()
df['shipping_carriers']  = df['shipping_carriers'].str.strip()
df['transportation_modes'] = df['transportation_modes'].str.strip().str.lower()

# ── 4. Outlier check (IQR method) ────────────────────────────────────────────
num_cols = ['price', 'stock_levels', 'supplier_lead_time', 'order_quantities',
            'shipping_times', 'shipping_costs', 'defect_rates',
            'number_of_products_sold', 'revenue_generated', 'costs']
print("\nOutlier check (IQR):")
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    n = len(df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)])
    print(f"  {col:35s}: {n} outliers")

# ── 5. Feature engineering ───────────────────────────────────────────────────

# Stockout flag: 1 if zero stock on hand
df['stockout_flag'] = (df['stock_levels'] == 0).astype(int)

# Daily demand proxy (assuming ~90-day sales window — documented assumption)
df['daily_demand_proxy'] = df['number_of_products_sold'] / 90

# Days of cover: how many days of stock remain at current demand rate
df['days_of_cover'] = np.where(
    df['daily_demand_proxy'] > 0,
    df['stock_levels'] / df['daily_demand_proxy'],
    np.nan
)

# Stockout risk: HIGH if days_of_cover < supplier lead time
df['stockout_risk'] = np.where(
    df['days_of_cover'] < df['supplier_lead_time'], 'HIGH',
    np.where(df['days_of_cover'] < df['supplier_lead_time'] * 1.5, 'MEDIUM', 'LOW')
)

# Profit margin proxy
df['profit_margin'] = (
    (df['revenue_generated'] - df['costs'] - df['manufacturing_costs'])
    / df['revenue_generated'] * 100
).round(2)

# ── 6. Validation checks ─────────────────────────────────────────────────────
print("\nValidation checks:")
print(f"  Nulls after cleaning       : {df.isnull().sum().sum()}")
print(f"  Negative revenue           : {(df['revenue_generated'] < 0).sum()}")
print(f"  Negative stock             : {(df['stock_levels'] < 0).sum()}")
print(f"  Lead time > 0 (all SKUs)   : {(df['supplier_lead_time'] > 0).all()}")
print(f"  Defect rate in range 0-100 : {((df['defect_rates'] >= 0) & (df['defect_rates'] <= 100)).all()}")
print(f"  SKU uniqueness             : {df['sku'].nunique()} unique SKUs")
print(f"  Stockout risk distribution : {df['stockout_risk'].value_counts().to_dict()}")

# Save clean dataset
df.to_csv('data/supply_chain_clean.csv', index=False)
print(f"\nClean dataset saved → data/supply_chain_clean.csv")
print(f"Final shape: {df.shape}  (100 rows × 29 columns)")


# =============================================================================
# STEP 3 — DATA MODELLING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3 — DATA MODELLING")
print("=" * 60)

# ── 3a. ABC Classification ───────────────────────────────────────────────────
print("\n[3a] ABC Classification by revenue")

df_abc = df.sort_values('revenue_generated', ascending=False).reset_index(drop=True)
total_rev = df_abc['revenue_generated'].sum()
df_abc['cumulative_pct'] = (df_abc['revenue_generated'].cumsum() / total_rev * 100)

def assign_abc(pct):
    if pct <= 70:   return 'A'
    elif pct <= 90: return 'B'
    else:           return 'C'

df_abc['abc_class'] = df_abc['cumulative_pct'].apply(assign_abc)

# Merge abc_class and cumulative_pct back to main dataframe
df = df.merge(df_abc[['sku', 'abc_class', 'cumulative_pct']], on='sku', how='left')

summary = df.groupby('abc_class').agg(
    skus=('sku', 'count'),
    total_revenue=('revenue_generated', 'sum'),
    avg_margin=('profit_margin', 'mean')
).round(2)
summary['pct_revenue'] = (summary['total_revenue'] / total_rev * 100).round(1)
print(summary.to_string())

# ── 3b. XYZ Classification ───────────────────────────────────────────────────
# NOTE: True XYZ requires time-series demand history. This dataset has one row
# per SKU with no dates. XYZ collapses to near-all X — documented as a
# data limitation. With weekly WMS history, use CoV = std/mean per SKU.
print("\n[3b] XYZ Classification — demand variability proxy")
print("     NOTE: No date column in dataset. Using order/demand ratio as proxy.")
print("     Result collapses to near-all X — documented limitation.")

df['demand_ratio']      = df['order_quantities'] / df['number_of_products_sold'].replace(0, np.nan)
dr_min, dr_max          = df['demand_ratio'].min(), df['demand_ratio'].max()
df['demand_variability'] = (df['demand_ratio'] - dr_min) / (dr_max - dr_min)
df['xyz_class']         = pd.cut(df['demand_variability'],
                                  bins=[-np.inf, 0.33, 0.66, np.inf],
                                  labels=['X', 'Y', 'Z'])
print(df['xyz_class'].value_counts().sort_index().to_string())

# ── 3c. Reorder Point Model ──────────────────────────────────────────────────
print("\n[3c] Reorder Point Model — safety stock formula")

# Per-supplier lead time statistics
lt_stats = df.groupby('supplier_name')['supplier_lead_time'].agg(
    lt_mean='mean', lt_std='std'
).round(3)
lt_stats['lt_std'] = lt_stats['lt_std'].fillna(1.0)

# Per-product-type demand statistics
demand_stats = df.groupby('product_type')['daily_demand_proxy'].agg(
    d_mean='mean', d_std='std'
).round(4)

# Merge stats back to df
df = df.merge(lt_stats, on='supplier_name', how='left')
df = df.merge(demand_stats, on='product_type', how='left')

# Service level Z-scores by ABC class
# A = 97.5% (z=1.96), B = 95% (z=1.645), C = 90% (z=1.28)
df['service_z'] = df['abc_class'].map({'A': 1.96, 'B': 1.645, 'C': 1.28})

# Safety stock formula: accounts for BOTH demand variance and lead time variance
# SS = Z × sqrt(LT_mean × σ_demand² + demand_mean² × σ_LT²)
df['safety_stock'] = (
    df['service_z'] * np.sqrt(
        df['lt_mean'] * df['d_std']**2 +
        df['d_mean']**2 * df['lt_std']**2
    )
).round(1)

# Reorder Point = demand during lead time + safety stock
df['reorder_point'] = (
    df['daily_demand_proxy'] * df['supplier_lead_time'] + df['safety_stock']
).round(1)

# Flag SKUs below ROP and calculate the gap
df['below_rop'] = df['stock_levels'] < df['reorder_point']
df['stock_gap'] = (df['reorder_point'] - df['stock_levels']).round(1)

print(f"\n  SKUs BELOW reorder point : {df['below_rop'].sum()} / 100")
print(f"  SKUs above reorder point : {(~df['below_rop']).sum()} / 100")
print(f"\n  Below ROP by ABC class:")
print(df.groupby('abc_class')['below_rop'].agg(['sum', 'count'])
        .rename(columns={'sum': 'below_rop', 'count': 'total'}).to_string())
print(f"\n  Top 5 most urgent SKUs:")
urgent = df[df['below_rop']].sort_values('stock_gap', ascending=False)
print(urgent[['sku', 'product_type', 'abc_class', 'stock_levels',
              'reorder_point', 'stock_gap']].head(5).to_string(index=False))

df.to_csv('data/supply_chain_clean.csv', index=False)
print(f"\nModelled dataset saved → data/supply_chain_clean.csv")


# =============================================================================
# STEP 4 — ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4 — ANALYSIS")
print("=" * 60)

# ── 4a. Supplier Performance ─────────────────────────────────────────────────
print("\n[4a] Supplier performance")

defect = df.groupby('supplier_name').agg(
    skus=('sku', 'count'),
    avg_defect_rate=('defect_rates', 'mean'),
    total_revenue=('revenue_generated', 'sum')
).round(2).sort_values('avg_defect_rate', ascending=False)
print(defect.to_string())

insp = pd.crosstab(df['supplier_name'], df['inspection_results'])
insp['fail_rate_%'] = (insp.get('fail', 0) / insp.sum(axis=1) * 100).round(1)
print(f"\nInspection results:\n{insp.to_string()}")

lt_rel = df.groupby('supplier_name')['supplier_lead_time'].agg(
    avg=('mean'), std=('std'), min=('min'), max=('max')
).round(2)
print(f"\nLead time reliability:\n{lt_rel.to_string()}")

# ── 4b. Product Type Analysis ────────────────────────────────────────────────
print("\n[4b] Product type profitability")

prod = df.groupby('product_type').agg(
    skus=('sku', 'count'),
    total_revenue=('revenue_generated', 'sum'),
    avg_revenue_per_sku=('revenue_generated', 'mean'),
    avg_margin=('profit_margin', 'mean'),
    avg_days_cover=('days_of_cover', 'mean'),
    pct_below_rop=('below_rop', 'mean'),
    high_risk_skus=('stockout_risk', lambda x: (x == 'HIGH').sum())
).round(2)
prod['revenue_share_%'] = (prod['total_revenue'] / total_rev * 100).round(1)
print(prod.to_string())

# ── 4c. Stockout Risk Deep Dive ──────────────────────────────────────────────
print("\n[4c] Stockout risk")

high_rev = df[df['stockout_risk'] == 'HIGH']['revenue_generated'].sum()
print(f"  Revenue at HIGH risk : £{high_rev:,.0f} ({high_rev/total_rev*100:.1f}% of total)")
print(f"  SKUs with <5 days cover: {(df['days_of_cover'] < 5).sum()}")
print(f"\n  SKUs already at zero stock:")
print(df[df['stock_levels'] == 0][
    ['sku', 'product_type', 'abc_class', 'stock_levels', 'reorder_point', 'supplier_lead_time']
].to_string(index=False))

# ── 4d. Transport Mode ───────────────────────────────────────────────────────
print("\n[4d] Transport mode cost vs speed")

transport = df.groupby('transportation_modes').agg(
    skus=('sku', 'count'),
    avg_cost=('costs', 'mean'),
    avg_ship_time=('shipping_times', 'mean'),
    avg_defect=('defect_rates', 'mean')
).round(2).sort_values('avg_cost', ascending=False)
print(transport.to_string())


# =============================================================================
# STEP 5 — VISUALISATION
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5 — VISUALISATION")
print("=" * 60)

# ── Chart 1: ABC Pareto ───────────────────────────────────────────────────────
print("\nGenerating Chart 1: ABC Pareto...")

df_sorted = df.sort_values('revenue_generated', ascending=False).reset_index(drop=True)
df_sorted['cum_pct'] = (df_sorted['revenue_generated'].cumsum() / total_rev * 100)
bar_colors = [RED if c == 'A' else AMBER if c == 'B' else GREY
              for c in df_sorted['abc_class']]

fig, ax1 = plt.subplots(figsize=(14, 6))
ax2 = ax1.twinx()

ax1.bar(range(len(df_sorted)), df_sorted['revenue_generated'],
        color=bar_colors, width=0.85, zorder=3)
ax2.plot(range(len(df_sorted)), df_sorted['cum_pct'],
         color=BLUE, linewidth=2.2, zorder=4)
ax2.axhline(70, color=RED,   linestyle='--', linewidth=1, alpha=0.7)
ax2.axhline(90, color=AMBER, linestyle='--', linewidth=1, alpha=0.7)

a_end = (df_sorted['abc_class'] == 'A').sum()
b_end = a_end + (df_sorted['abc_class'] == 'B').sum()
for xpos, lbl, col in [
    (a_end/2,              'A-class\n49 SKUs', RED),
    (a_end+(b_end-a_end)/2,'B-class\n24 SKUs', AMBER),
    (b_end+(100-b_end)/2,  'C-class\n27 SKUs', GREY)
]:
    ax1.text(xpos, 9200, lbl, ha='center', fontsize=10, fontweight='bold', color=col)

ax1.set_xlabel('SKUs ranked by revenue (highest to lowest)', fontsize=11)
ax1.set_ylabel('Revenue generated (£)', fontsize=11)
ax2.set_ylabel('Cumulative revenue %', fontsize=11, color=BLUE)
ax2.tick_params(axis='y', colors=BLUE)
ax2.set_ylim(0, 110)
ax2.text(102, 71, '70%', fontsize=9, color=RED)
ax2.text(102, 91, '90%', fontsize=9, color=AMBER)

patches = [mpatches.Patch(color=RED,   label='A-class (70% revenue)'),
           mpatches.Patch(color=AMBER, label='B-class (next 20%)'),
           mpatches.Patch(color=GREY,  label='C-class (bottom 10%)')]
ax1.legend(handles=patches, loc='upper right', fontsize=9)
plt.title('Chart 1 — ABC Pareto: Revenue Concentration by SKU',
          fontsize=13, fontweight='bold', pad=14, loc='left')
plt.tight_layout()
plt.savefig('charts/chart1_abc_pareto.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ charts/chart1_abc_pareto.png")

# ── Chart 2: Stock vs ROP scatter ────────────────────────────────────────────
print("Generating Chart 2: Stock vs Reorder Point...")

fig, ax = plt.subplots(figsize=(11, 8))
risk_colors  = {'HIGH': RED, 'MEDIUM': AMBER, 'LOW': GREEN}
risk_markers = {'A': 'D', 'B': 's', 'C': 'o'}
risk_sizes   = {'A': 110, 'B': 70, 'C': 45}

for risk in ['LOW', 'MEDIUM', 'HIGH']:
    for abc in ['C', 'B', 'A']:
        mask = (df['stockout_risk'] == risk) & (df['abc_class'] == abc)
        sub  = df[mask]
        if len(sub) == 0:
            continue
        ax.scatter(sub['stock_levels'], sub['reorder_point'],
                   color=risk_colors[risk], marker=risk_markers[abc],
                   s=risk_sizes[abc], alpha=0.82, zorder=4,
                   edgecolors='white', linewidths=0.5)

max_val = max(df['stock_levels'].max(), df['reorder_point'].max()) + 20
ax.plot([0, max_val], [0, max_val], color=DGREY, linewidth=1.4,
        linestyle='--', alpha=0.5, zorder=2, label='Stock = ROP threshold')
ax.fill_between([0, max_val], [0, max_val], [max_val, max_val],
                color=RED, alpha=0.04, zorder=1)
ax.text(20, max_val * 0.88, 'DANGER ZONE\n(Stock < ROP)',
        fontsize=9, color=RED, alpha=0.7, style='italic')
ax.text(max_val * 0.55, 30, 'SAFE ZONE\n(Stock ≥ ROP)',
        fontsize=9, color=GREEN, alpha=0.7, style='italic')

critical = df[df['days_of_cover'] < 1].sort_values('revenue_generated', ascending=False)
for _, row in critical.head(5).iterrows():
    ax.annotate(row['sku'],
                xy=(row['stock_levels'], row['reorder_point']),
                xytext=(row['stock_levels'] + 8, row['reorder_point'] + 12),
                fontsize=8, color=RED, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=RED, lw=0.8))

risk_patches  = [mpatches.Patch(color=c, label=f'{r} risk')
                 for r, c in risk_colors.items()]
shape_patches = [plt.scatter([], [], marker=m, color=GREY, s=sz, label=f'Class {a}')
                 for a, m, sz in [('A', 'D', 110), ('B', 's', 70), ('C', 'o', 45)]]
leg1 = ax.legend(handles=risk_patches, loc='lower right',
                 fontsize=9, title='Stockout risk')
ax.add_artist(leg1)
ax.legend(handles=shape_patches, loc='upper left',
          fontsize=9, title='ABC class')

ax.set_xlabel('Current stock level (units)', fontsize=11)
ax.set_ylabel('Reorder point (units)', fontsize=11)
plt.title('Chart 2 — Stock Level vs Reorder Point\n'
          '(points above dashed line are below their reorder point)',
          fontsize=13, fontweight='bold', pad=14, loc='left')
plt.tight_layout()
plt.savefig('charts/chart2_stock_vs_rop.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ charts/chart2_stock_vs_rop.png")

# ── Chart 3: Supplier Dashboard ──────────────────────────────────────────────
print("Generating Chart 3: Supplier Performance Dashboard...")

sup_order  = ['Supplier 1', 'Supplier 2', 'Supplier 3', 'Supplier 4', 'Supplier 5']
sup_colors = [GREEN, AMBER, AMBER, RED, AMBER]

fig, axes = plt.subplots(1, 4, figsize=(16, 6))
fig.suptitle('Chart 3 — Supplier Performance Dashboard',
             fontsize=13, fontweight='bold', y=1.01, x=0.02, ha='left')

defects_s = df.groupby('supplier_name')['defect_rates'].mean().reindex(sup_order)
bars = axes[0].barh(sup_order, defects_s, color=sup_colors, height=0.6, zorder=3)
axes[0].set_xlabel('Avg defect rate (%)', fontsize=10)
axes[0].set_title('Defect rate', fontsize=11, fontweight='bold')
for bar, val in zip(bars, defects_s):
    axes[0].text(val + 0.01, bar.get_y() + bar.get_height()/2,
                 f'{val:.2f}%', va='center', fontsize=9)

insp_s = pd.crosstab(df['supplier_name'], df['inspection_results'])
fail_r = (insp_s.get('fail', 0) / insp_s.sum(axis=1) * 100).reindex(sup_order)
c_fail = [GREEN if f < 30 else RED if f > 50 else AMBER for f in fail_r]
bars = axes[1].barh(sup_order, fail_r, color=c_fail, height=0.6, zorder=3)
axes[1].set_xlabel('Inspection fail rate (%)', fontsize=10)
axes[1].set_title('Fail rate', fontsize=11, fontweight='bold')
axes[1].set_yticklabels([])
for bar, val in zip(bars, fail_r):
    axes[1].text(val + 0.5, bar.get_y() + bar.get_height()/2,
                 f'{val:.0f}%', va='center', fontsize=9,
                 fontweight='bold', color=RED if val > 50 else DGREY)

lt_std_s = df.groupby('supplier_name')['supplier_lead_time'].std().reindex(sup_order)
c_lt = [RED if s > 9 else AMBER if s > 8 else GREEN for s in lt_std_s]
bars = axes[2].barh(sup_order, lt_std_s, color=c_lt, height=0.6, zorder=3)
axes[2].set_xlabel('Lead time std dev (days)', fontsize=10)
axes[2].set_title('Lead time variability', fontsize=11, fontweight='bold')
axes[2].set_yticklabels([])
for bar, val in zip(bars, lt_std_s):
    axes[2].text(val + 0.05, bar.get_y() + bar.get_height()/2,
                 f'±{val:.1f}d', va='center', fontsize=9)

rev_s = df.groupby('supplier_name')['revenue_generated'].sum().reindex(sup_order) / 1000
bars = axes[3].barh(sup_order, rev_s, color=BLUE, height=0.6, alpha=0.8, zorder=3)
axes[3].set_xlabel('Total revenue (£000s)', fontsize=10)
axes[3].set_title('Revenue supplied', fontsize=11, fontweight='bold')
axes[3].set_yticklabels([])
for bar, val in zip(bars, rev_s):
    axes[3].text(val + 0.5, bar.get_y() + bar.get_height()/2,
                 f'£{val:.0f}K', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('charts/chart3_supplier_performance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ charts/chart3_supplier_performance.png")

# ── Chart 4: Product Type Analysis ───────────────────────────────────────────
print("Generating Chart 4: Product Type Analysis...")

prod_order  = ['skincare', 'haircare', 'cosmetics']
prod_labels = ['Skincare', 'Haircare', 'Cosmetics']

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle('Chart 4 — Product Type Analysis: Revenue, Margin & Stock Risk',
             fontsize=13, fontweight='bold', y=1.01, x=0.02, ha='left')

abc_bd = pd.crosstab(df['product_type'], df['abc_class']).reindex(prod_order)
bottom = np.zeros(3)
for abc, col, alpha in [('A', RED, 1.0), ('B', AMBER, 0.85), ('C', GREY, 0.75)]:
    vals = abc_bd.get(abc, pd.Series([0]*3)).values
    axes[0].bar(prod_labels, vals, bottom=bottom, color=col,
                alpha=alpha, label=f'Class {abc}', width=0.55, zorder=3)
    for i, (v, b) in enumerate(zip(vals, bottom)):
        if v > 1:
            axes[0].text(i, b + v/2, str(int(v)), ha='center', va='center',
                         fontsize=10, fontweight='bold', color='white')
    bottom += vals
axes[0].set_ylabel('Number of SKUs', fontsize=10)
axes[0].set_title('SKU count by ABC class', fontsize=11, fontweight='bold')
axes[0].legend(fontsize=9, loc='upper right')
axes[0].set_ylim(0, 48)

margins_p = df.groupby('product_type')['profit_margin'].mean().reindex(prod_order)
bar_c_m = [GREEN if m > 87 else AMBER for m in margins_p]
bars = axes[1].bar(prod_labels, margins_p, color=bar_c_m, width=0.55, zorder=3)
axes[1].set_ylabel('Avg profit margin (%)', fontsize=10)
axes[1].set_title('Average profit margin', fontsize=11, fontweight='bold')
axes[1].set_ylim(80, 92)
for bar, val in zip(bars, margins_p):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f'{val:.1f}%', ha='center', va='bottom',
                 fontsize=11, fontweight='bold', color=DGREY)

x = np.arange(3)
w = 0.35
avg_cov = df.groupby('product_type')['days_of_cover'].mean().reindex(prod_order)
hr_pct  = (df[df['stockout_risk'] == 'HIGH']
           .groupby('product_type')['sku'].count() /
           df.groupby('product_type')['sku'].count() * 100).reindex(prod_order)
ax2p = axes[2].twinx()
b1 = axes[2].bar(x - w/2, avg_cov, width=w, color=BLUE, alpha=0.8, zorder=3)
b2 = ax2p.bar(x + w/2, hr_pct, width=w, color=RED, alpha=0.75, zorder=3)
axes[2].set_xticks(x)
axes[2].set_xticklabels(prod_labels)
axes[2].set_ylabel('Avg days of cover', fontsize=10, color=BLUE)
ax2p.set_ylabel('HIGH risk SKUs (%)', fontsize=10, color=RED)
axes[2].tick_params(axis='y', colors=BLUE)
ax2p.tick_params(axis='y', colors=RED)
axes[2].set_title('Days of cover vs HIGH risk %', fontsize=11, fontweight='bold')
lines = [mpatches.Patch(color=BLUE, alpha=0.8, label='Days of cover'),
         mpatches.Patch(color=RED,  alpha=0.75, label='HIGH risk %')]
axes[2].legend(handles=lines, fontsize=9, loc='upper left')
for bar, val in zip(b1, avg_cov):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}d', ha='center', va='bottom', fontsize=9, color=BLUE)
for bar, val in zip(b2, hr_pct):
    ax2p.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
              f'{val:.0f}%', ha='center', va='bottom', fontsize=9, color=RED)

plt.tight_layout()
plt.savefig('charts/chart4_product_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ charts/chart4_product_analysis.png")

# ── Chart 5: Quality & Logistics ─────────────────────────────────────────────
print("Generating Chart 5: Quality & Logistics...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Chart 5 — Quality & Logistics: Defect Rates and Transport Tradeoffs',
             fontsize=13, fontweight='bold', y=1.01, x=0.02, ha='left')

data_by_type = [df[df['product_type'] == p]['defect_rates'].values
                for p in ['cosmetics', 'haircare', 'skincare']]
prod_colors  = [CORAL, BLUE, TEAL]
bp = axes[0].boxplot(data_by_type, patch_artist=True, widths=0.5,
                     medianprops=dict(color='white', linewidth=2.5),
                     whiskerprops=dict(linewidth=1.3),
                     capprops=dict(linewidth=1.3),
                     flierprops=dict(marker='o', markersize=5, alpha=0.6))
for patch, color in zip(bp['boxes'], prod_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
for whisker, color in zip(bp['whiskers'], [c for c in prod_colors for _ in range(2)]):
    whisker.set_color(color)
for cap, color in zip(bp['caps'], [c for c in prod_colors for _ in range(2)]):
    cap.set_color(color)
for i, (p, col) in enumerate(zip(['cosmetics', 'haircare', 'skincare'], prod_colors)):
    axes[0].scatter(i + 1, df[df['product_type'] == p]['defect_rates'].mean(),
                    color='white', s=60, zorder=5, edgecolors=col, linewidths=2)
axes[0].set_xticklabels(['Cosmetics', 'Haircare', 'Skincare'], fontsize=11)
axes[0].set_ylabel('Defect rate (%)', fontsize=10)
axes[0].set_title('Defect rate distribution by product type', fontsize=11, fontweight='bold')
axes[0].axhline(df['defect_rates'].mean(), color=DGREY, linestyle='--',
                linewidth=1.2, alpha=0.6)

t_stats = df.groupby('transportation_modes').agg(
    avg_cost=('costs', 'mean'),
    avg_ship_time=('shipping_times', 'mean'),
    sku_count=('sku', 'count')
).reset_index()
mode_colors  = {'air': RED, 'road': AMBER, 'rail': BLUE, 'sea': GREEN}
mode_labels  = {'air': 'Air', 'road': 'Road', 'rail': 'Rail', 'sea': 'Sea'}
for _, row in t_stats.iterrows():
    col  = mode_colors[row['transportation_modes']]
    axes[1].scatter(row['avg_ship_time'], row['avg_cost'],
                    s=row['sku_count'] * 28, color=col, alpha=0.75,
                    edgecolors='white', linewidths=1.5, zorder=4)
    axes[1].text(row['avg_ship_time'] + 0.08, row['avg_cost'] + 3,
                 f"{mode_labels[row['transportation_modes']]}\n"
                 f"£{row['avg_cost']:.0f}\n{row['sku_count']} SKUs",
                 fontsize=8.5, color=col, fontweight='bold')
axes[1].set_xlabel('Avg shipping time (days)', fontsize=10)
axes[1].set_ylabel('Avg total cost (£)', fontsize=10)
axes[1].set_title('Transport mode: cost vs speed\n(bubble size = SKU count)',
                  fontsize=11, fontweight='bold')
patches = [mpatches.Patch(color=c, alpha=0.75, label=mode_labels[m])
           for m, c in mode_colors.items()]
axes[1].legend(handles=patches, fontsize=9, loc='upper right')

plt.tight_layout()
plt.savefig('charts/chart5_quality_logistics.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ charts/chart5_quality_logistics.png")


# =============================================================================
# STEP 6 — INSIGHTS SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6 — KEY INSIGHTS SUMMARY")
print("=" * 60)

print(f"""
INSIGHT 1 — Revenue concentration
  49 SKUs (A-class) drive 69.8% of revenue (£403,163) at 93.2% avg margin.
  27 C-class SKUs share only 10.2% of revenue at 72.8% margin.

INSIGHT 2 — Portfolio-wide replenishment crisis
  93 of 100 SKUs are below their reorder point.
  £{df[df['below_rop']]['revenue_generated'].sum():,.0f} of revenue cannot survive its own supplier lead time.
  SKU68 is already at zero stock.

INSIGHT 3 — Skincare: highest revenue, most exposed
  Skincare = 41.8% of revenue (£241,628) but only 11.5 avg days of cover.
  97.5% of skincare SKUs are below their reorder point.

INSIGHT 4 — Supplier 4: critical quality failure
  66.7% inspection fail rate — 12 fails, 0 passes across 18 SKUs.
  6 A-class SKUs supplied by Supplier 4 are at direct revenue risk.

INSIGHT 5 — Lead time variance makes average-based planning unreliable
  Every supplier ranges 28–29 days (std dev 8.6–9.6 days).
  Safety stock must use actual std dev, not averages.
""")

print("=" * 60)
print("Pipeline complete. Outputs:")
print("  data/supply_chain_clean.csv  — cleaned + modelled dataset")
print("  charts/chart1_abc_pareto.png")
print("  charts/chart2_stock_vs_rop.png")
print("  charts/chart3_supplier_performance.png")
print("  charts/chart4_product_analysis.png")
print("  charts/chart5_quality_logistics.png")
print("=" * 60)
