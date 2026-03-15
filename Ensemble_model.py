#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# In[2]:


sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
BLUE   = '#2C7BB6'
ORANGE = '#D7191C'
GREEN  = '#1A9641'
GRAY   = '#AAAAAA'


# In[3]:


train = pd.read_csv('train_v9rqX0R.csv')
test = pd.read_csv('test_AbJTz2l.csv')


# In[4]:


print("\n[1.1] DATASET SHAPES")
print(f"  Train : {train.shape[0]:,} rows × {train.shape[1]} columns")
print(f"  Test  : {test.shape[0]:,} rows × {test.shape[1]} columns")


# In[5]:


print("\n[1.2] COLUMN DTYPES & SAMPLE")
print(train.dtypes.to_string())

print("\n[1.3] FIRST 5 ROWS (Train)")
print(train.head().to_string())

print("\n[1.4] STATISTICAL SUMMARY — Numeric")
print(train.describe().round(2).to_string())

print("\n[1.5] STATISTICAL SUMMARY — Categorical")
print(train.describe(include='object').to_string())


# In[6]:


### Missing Values
print("\n[1.6] MISSING VALUES")
missing_train = train.isnull().sum()
missing_pct   = (missing_train / len(train) * 100).round(2)
missing_df = pd.DataFrame({'Count': missing_train, 'Percent (%)': missing_pct})
missing_df = missing_df[missing_df['Count'] > 0]
print(missing_df.to_string())
#train.isna().mean()


# ## TARGET DISTRIBUTION

# In[16]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Target Variable: Item_Outlet_Sales Distribution', fontsize=14, fontweight='bold')

axes[0].hist(train['Item_Outlet_Sales'], bins=50, color=BLUE, edgecolor='white', linewidth=0.5)
axes[0].set_title('Original Scale')
axes[0].set_xlabel('Item_Outlet_Sales')
axes[0].set_ylabel('Frequency')
axes[0].axvline(train['Item_Outlet_Sales'].mean(),   color=ORANGE, linestyle='--', label=f"Mean  {train['Item_Outlet_Sales'].mean():.0f}")
axes[0].axvline(train['Item_Outlet_Sales'].median(), color=GREEN,  linestyle='--', label=f"Median {train['Item_Outlet_Sales'].median():.0f}")
axes[0].legend()

axes[1].hist(np.log1p(train['Item_Outlet_Sales']), bins=50, color=GREEN, edgecolor='white', linewidth=0.5)
axes[1].set_title('Log-Transformed (log1p)')
axes[1].set_xlabel('log1p(Item_Outlet_Sales)')
axes[1].set_ylabel('Frequency')

plt.show()


# In[17]:


num_cols = ['Item_Weight', 'Item_Visibility', 'Item_MRP']

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Numeric Feature Distributions', fontsize=14, fontweight='bold')

for i, col in enumerate(num_cols):
    # Histogram
    axes[0, i].hist(train[col].dropna(), bins=40, color=BLUE, edgecolor='white', linewidth=0.5)
    axes[0, i].set_title(col)
    axes[0, i].set_xlabel(col)
    axes[0, i].set_ylabel('Frequency')

    # Scatter vs target
    axes[1, i].scatter(train[col], train['Item_Outlet_Sales'],
                       alpha=0.15, s=8, color=BLUE)
    axes[1, i].set_xlabel(col)
    axes[1, i].set_ylabel('Item_Outlet_Sales')
    axes[1, i].set_title(f'{col} vs Sales')

plt.tight_layout()
plt.show()


# In[18]:


cat_cols = ['Item_Fat_Content', 'Item_Type', 'Outlet_Size',
            'Outlet_Location_Type', 'Outlet_Type']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Categorical Features — Value Counts', fontsize=14, fontweight='bold')
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    vc = train[col].value_counts()
    axes[i].barh(vc.index.astype(str), vc.values, color=BLUE)
    axes[i].set_title(col)
    axes[i].set_xlabel('Count')
    for j, v in enumerate(vc.values):
        axes[i].text(v + 10, j, str(v), va='center', fontsize=9)

axes[5].axis('off')
plt.tight_layout()
plt.show()


# ## Categorical vs Sales

# In[19]:


fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Sales by Categorical Feature', fontsize=14, fontweight='bold')
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    order = train.groupby(col)['Item_Outlet_Sales'].median().sort_values(ascending=False).index
    sns.boxplot(data=train, x=col, y='Item_Outlet_Sales',
                order=order, ax=axes[i], palette='Blues_r')
    axes[i].set_title(f'Sales by {col}')
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=30)

axes[5].axis('off')
plt.tight_layout()
plt.show()


# In[20]:


print("\n[1.7] Item_Fat_Content — Raw Values (data quality issue)")
print(train['Item_Fat_Content'].value_counts().to_string())


# # OUTLET IDENTIFIER ANALYSIS

# In[22]:


fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle('Outlet-level Analysis', fontsize=14, fontweight='bold')

outlet_sales = train.groupby('Outlet_Identifier')['Item_Outlet_Sales'].mean().sort_values(ascending=False)
axes[0].bar(outlet_sales.index, outlet_sales.values, color=BLUE)
axes[0].set_title('Average Sales per Outlet')
axes[0].set_xlabel('Outlet')
axes[0].set_ylabel('Avg Sales')
axes[0].tick_params(axis='x', rotation=45)

outlet_count = train['Outlet_Identifier'].value_counts()
axes[1].bar(outlet_count.index, outlet_count.values, color=GREEN)
axes[1].set_title('Number of Products per Outlet')
axes[1].set_xlabel('Outlet')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=45)
plt.show()


# #  MRP ANALYSIS

# In[23]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Item MRP Analysis', fontsize=14, fontweight='bold')

axes[0].hist(train['Item_MRP'], bins=50, color=ORANGE, edgecolor='white', linewidth=0.5)
axes[0].set_title('MRP Distribution')
axes[0].set_xlabel('Item_MRP')
axes[0].set_ylabel('Frequency')

axes[1].scatter(train['Item_MRP'], train['Item_Outlet_Sales'],
                alpha=0.2, s=8, color=ORANGE)
# Overlay trend
from numpy.polynomial.polynomial import polyfit
x = train['Item_MRP'].values
y_s = train['Item_Outlet_Sales'].values
b, m = polyfit(x, y_s, 1)
x_line = np.linspace(x.min(), x.max(), 100)
axes[1].plot(x_line, b + m * x_line, color='black', linewidth=2, label=f'Trend (r={np.corrcoef(x, y_s)[0,1]:.2f})')
axes[1].set_title('MRP vs Sales (strong positive correlation)')
axes[1].set_xlabel('Item_MRP')
axes[1].set_ylabel('Item_Outlet_Sales')
axes[1].legend()

plt.tight_layout()
plt.show()


# # CORRELATION HEATMAP

# In[27]:


fig, ax = plt.subplots(figsize=(8, 6))
num_df = train[['Item_Weight', 'Item_Visibility', 'Item_MRP',
                'Outlet_Establishment_Year', 'Item_Outlet_Sales']].dropna()
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5)
ax.set_title('Correlation Matrix — Numeric Features', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()


# In[7]:


zero_vis = (train['Item_Visibility'] == 0).sum()
print(f"\n[1.8] Items with 0 visibility: {zero_vis} ({zero_vis/len(train)*100:.1f}%) — needs fixing")


# #  OUTLET ESTABLISHMENT YEAR

# In[29]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Outlet Establishment Year', fontsize=14, fontweight='bold')

yr_cnt = train['Outlet_Establishment_Year'].value_counts().sort_index()
axes[0].bar(yr_cnt.index.astype(str), yr_cnt.values, color=GREEN)
axes[0].set_title('Stores by Establishment Year')
axes[0].set_xlabel('Year')
axes[0].set_ylabel('Product Count')
axes[0].tick_params(axis='x', rotation=45)

yr_sales = train.groupby('Outlet_Establishment_Year')['Item_Outlet_Sales'].mean()
axes[1].plot(yr_sales.index, yr_sales.values, marker='o', color=ORANGE, linewidth=2)
axes[1].set_title('Avg Sales by Establishment Year')
axes[1].set_xlabel('Year')
axes[1].set_ylabel('Avg Sales')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()


# In[30]:





# # Data Cleaning

# ## COMBINE TRAIN + TEST

# In[8]:


test['Item_Outlet_Sales'] = np.nan
combined = pd.concat([train, test], ignore_index=True)
print(f"\n[2.1] Combined shape: {combined.shape}")


# ## FIX Item_Fat_Content INCONSISTENCIES

# In[12]:


print("\nItem_Fat_Content — Before:")
print(combined['Item_Fat_Content'].value_counts().to_string())

fat_map = {'low fat': 'Low Fat', 'LF': 'Low Fat', 'reg': 'Regular'}
combined['Item_Fat_Content'] = combined['Item_Fat_Content'].replace(fat_map)

# Non-consumable items should not have a fat content label
nc_types = ['Health and Hygiene', 'Household', 'Others']
combined.loc[combined['Item_Type'].isin(nc_types), 'Item_Fat_Content'] = 'Non-Edible'

print("\nItem_Fat_Content — After:")
print(combined['Item_Fat_Content'].value_counts().to_string())


# ## IMPUTE Item_Weight

# In[14]:


print(f"\nItem_Weight missing before: {combined['Item_Weight'].isnull().sum()}")

# Step 1: item-level mean (same product in another outlet)
item_weight_map = combined.groupby('Item_Identifier')['Item_Weight'].mean()
combined['Item_Weight'] = combined['Item_Weight'].fillna(
    combined['Item_Identifier'].map(item_weight_map))

# Step 2: item-type median (fallback)
type_weight_map = combined.groupby('Item_Type')['Item_Weight'].median()
combined['Item_Weight'] = combined['Item_Weight'].fillna(
    combined['Item_Type'].map(type_weight_map))

# Step 3: global median (safety net)
combined['Item_Weight'] = combined['Item_Weight'].fillna(combined['Item_Weight'].median())

print(f"Item_Weight missing after : {combined['Item_Weight'].isnull().sum()}")


# ## IMPUTE Outlet_Size

# In[15]:


print(f"\nOutlet_Size missing before: {combined['Outlet_Size'].isnull().sum()}")

def fill_outlet_mode(x):
    m = x.mode()
    return x.fillna(m[0] if len(m) else 'Small')

combined['Outlet_Size'] = combined.groupby(
    'Outlet_Identifier')['Outlet_Size'].transform(fill_outlet_mode)
print(f"Outlet_Size missing after : {combined['Outlet_Size'].isnull().sum()}")
print("       Distribution:", dict(combined['Outlet_Size'].value_counts()))


# In[17]:


zero_before = (combined['Item_Visibility'] == 0).sum()
print(f"Items with 0 visibility before: {zero_before}")

combined['Item_Visibility'] = combined['Item_Visibility'].replace(0, np.nan)

item_vis_map = combined.groupby('Item_Identifier')['Item_Visibility'].mean()
combined['Item_Visibility'] = combined['Item_Visibility'].fillna(
    combined['Item_Identifier'].map(item_vis_map))
combined['Item_Visibility'] = combined['Item_Visibility'].fillna(
    combined['Item_Visibility'].mean())

zero_after = (combined['Item_Visibility'] == 0).sum()
print(f"Items with 0 visibility after : {zero_after}")


# # FEATURE ENGINEERING

# In[36]:


combined.head()


# In[21]:


combined['Outlet_Age'] = 2013 - combined['Outlet_Establishment_Year']
combined['Item_Category'] = combined['Item_Identifier'].str[:2].map(
    {'FD': 'Food', 'DR': 'Drinks', 'NC': 'Non-Consumable'}).fillna('Other')
combined['MRP_Cluster'] = pd.qcut(
    combined['Item_MRP'], q=4, labels=['Low', 'Medium', 'High', 'Very_High'])
combined['Visibility_Mean_Ratio'] = (
    combined['Item_Visibility'] /
    combined['Item_Identifier'].map(item_vis_map).replace(0, np.nan)
).fillna(1.0)
size_ord = {'Small': 0, 'Medium': 1, 'High': 2}
combined['Outlet_Size_Ord'] = combined['Outlet_Size'].map(size_ord).fillna(0)

loc_ord = {'Tier 3': 0, 'Tier 2': 1, 'Tier 1': 2}
combined['Location_Ord'] = combined['Outlet_Location_Type'].map(loc_ord).fillna(0)
combined['Is_Grocery'] = (combined['Outlet_Type'] == 'Grocery Store').astype(int)
combined['Price_per_Weight'] = (
    combined['Item_MRP'] / combined['Item_Weight'].replace(0, np.nan)
).fillna(combined['Item_MRP'])


# In[22]:


check = combined.drop(columns=['Item_Outlet_Sales']).isnull().sum()
print(check[check > 0].to_string() if check[check > 0].any() else "None")


# In[23]:


train_mask = combined['Item_Outlet_Sales'].notna()


# In[24]:


train_mask


# In[25]:


from sklearn.preprocessing import LabelEncoder

cat_cols = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier',
            'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type',
            'Item_Category', 'MRP_Cluster']

le = LabelEncoder()
for col in cat_cols:
    combined[col] = le.fit_transform(combined[col].astype(str))

print(f"\n Label-encoded {len(cat_cols)} categorical columns")


# In[26]:


combined.head()


# # SPLIT BACK & SAVE CLEANED DATA

# In[27]:


drop_cols = ['Item_Identifier', 'Outlet_Establishment_Year', 'Item_Outlet_Sales']
feature_cols = [c for c in combined.columns if c not in drop_cols]

train_clean = combined[combined['Item_Outlet_Sales'].notna()].copy()
test_clean  = combined[combined['Item_Outlet_Sales'].isna()].copy()

X_train = train_clean[feature_cols].astype(float)
y_train = train_clean['Item_Outlet_Sales']
X_test  = test_clean[feature_cols].astype(float)


# # Model Building

# In[42]:


from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               HistGradientBoostingRegressor)
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import KFold, cross_val_score, learning_curve
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# In[44]:


KF = KFold(n_splits=5, shuffle=True, random_state=123)


# In[29]:


models = {
    'Ridge Regression': Ridge(alpha=10.0),
    'Random Forest': RandomForestRegressor(
        n_estimators=200, max_depth=10, min_samples_split=5,
        max_features=0.7, random_state=123, n_jobs=-1),
    'Extra Trees': ExtraTreesRegressor(
        n_estimators=200, max_depth=10, min_samples_split=5,
        max_features=0.7, random_state=123, n_jobs=-1),
    'HistGradientBoosting': HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=6,
        min_samples_leaf=15, l2_regularization=0.1, random_state=123),
}


# In[52]:


baseline_preds = np.full(len(y_train), y_train.mean())
baseline_rmse  = np.sqrt(mean_squared_error(y_train, baseline_preds))
print(f"\nBaseline (predict mean) RMSE: {baseline_rmse:.2f}")


# ## CROSS-VALIDATION COMPARISON

# In[53]:


print("\n 5-Fold Cross-Validation Results:")
print(f"  {'Model':<25} {'CV RMSE':>10} {'± Std':>8}  {'R²':>6}")
print("  " + "-" * 55)
y_log = np.log1p(y_train)
cv_results = {}
for name, mdl in models.items():
    scores = cross_val_score(mdl, X_train, y_log, cv=KF,
                             scoring='neg_root_mean_squared_error', n_jobs=-1)
    # Convert log-RMSE back to original scale via OOF
    oof = np.zeros(len(X_train)) # creating a zero array 
    for tr_idx, val_idx in KF.split(X_train):
        mdl.fit(X_train.iloc[tr_idx], y_log.iloc[tr_idx])
        oof[val_idx] = mdl.predict(X_train.iloc[val_idx])
    oof_rmse = np.sqrt(mean_squared_error(y_train, np.expm1(oof)))
    oof_r2   = r2_score(y_train, np.expm1(oof))
    cv_results[name] = {'rmse': oof_rmse, 'std': scores.std(), 'r2': oof_r2, 'oof': oof.copy()}
    print(f"  {name:<25} {oof_rmse:>10.2f} {scores.std():>8.4f}  {oof_r2:>6.4f}")

print(f"\n  Baseline RMSE: {baseline_rmse:.2f} (predict global mean)")


#  # STACKING ENSEMBLE (OOF meta-learner)

# In[54]:


base_models = [m for m in models.items() if m[0] != 'Ridge Regression']
oof_stack  = np.zeros((len(X_train), len(base_models)))
test_stack = np.zeros((len(X_test),  len(base_models)))

for i, (name, mdl) in enumerate(base_models):
    fold_test = np.zeros((len(X_test), 5))
    for fold, (tr_idx, val_idx) in enumerate(KF.split(X_train)):
        mdl.fit(X_train.iloc[tr_idx], y_log.iloc[tr_idx])
        oof_stack[val_idx, i] = mdl.predict(X_train.iloc[val_idx])
        fold_test[:, fold]    = mdl.predict(X_test)
    test_stack[:, i] = fold_test.mean(axis=1)

meta = Ridge(alpha=1.0)
meta.fit(oof_stack, y_log)
ensemble_oof  = np.expm1(meta.predict(oof_stack))
ensemble_rmse = np.sqrt(mean_squared_error(y_train, ensemble_oof))
ensemble_r2   = r2_score(y_train, ensemble_oof)
print(f"  Stacked Ensemble OOF RMSE : {ensemble_rmse:.2f}  R²: {ensemble_r2:.4f}")
print(f"  Meta weights: {dict(zip([n for n,_ in base_models], meta.coef_.round(3)))}")

# Final test predictions
final_preds = np.clip(np.expm1(meta.predict(test_stack)), 0, None)


# ## FEATURE IMPORTANCE

# In[56]:


rf_model = dict(models)['Random Forest']
rf_model.fit(X_train, y_log)
feat_imp = pd.Series(rf_model.feature_importances_,
                     index=X_train.columns).sort_values(ascending=False)

print("\nTop 15 Feature Importances (Random Forest):")
print(feat_imp.head(15).round(4).to_string())


# In[57]:


fig, ax = plt.subplots(figsize=(10, 5))
all_names  = list(cv_results.keys()) + ['Stacked Ensemble', 'Baseline']
all_rmses  = [cv_results[n]['rmse'] for n in cv_results] + [ensemble_rmse, baseline_rmse]
colors = [GREEN if r == min(all_rmses) else BLUE for r in all_rmses]
colors[-1] = ORANGE
bars = ax.barh(all_names, all_rmses, color=colors, edgecolor='white')
for bar, val in zip(bars, all_rmses):
    ax.text(val + 5, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}', va='center', fontsize=10)
ax.set_xlabel('OOF RMSE (lower is better)')
ax.set_title('Model Comparison — OOF RMSE', fontsize=13, fontweight='bold')
ax.axvline(baseline_rmse, color=ORANGE, linestyle='--', linewidth=1.5, label='Baseline')
ax.legend()
plt.show()


# In[58]:


fig, ax = plt.subplots(figsize=(10, 7))
top15 = feat_imp.head(15)
colors_fi = [GREEN if i == 0 else BLUE for i in range(len(top15))]
ax.barh(top15.index[::-1], top15.values[::-1], color=colors_fi[::-1])
ax.set_xlabel('Feature Importance')
ax.set_title('Top 15 Feature Importances (Random Forest)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()


# In[60]:


best_name = min(cv_results, key=lambda n: cv_results[n]['rmse'])
best_oof  = np.expm1(cv_results[best_name]['oof'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'Predicted vs Actual — {best_name}', fontsize=13, fontweight='bold')

axes[0].scatter(y_train, best_oof, alpha=0.2, s=8, color=BLUE)
lim = max(y_train.max(), best_oof.max())
axes[0].plot([0, lim], [0, lim], 'r--', linewidth=1.5, label='Perfect fit')
axes[0].set_xlabel('Actual Sales')
axes[0].set_ylabel('Predicted Sales')
axes[0].set_title('Predicted vs Actual')
axes[0].legend()

residuals = y_train.values - best_oof
axes[1].scatter(best_oof, residuals, alpha=0.2, s=8, color=BLUE)
axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_xlabel('Predicted Sales')
axes[1].set_ylabel('Residuals')
axes[1].set_title('Residual Plot')

plt.tight_layout()
plt.show()


# In[61]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Ensemble — Residuals Analysis', fontsize=13, fontweight='bold')

ens_residuals = y_train.values - ensemble_oof
axes[0].hist(ens_residuals, bins=60, color=GREEN, edgecolor='white', linewidth=0.5)
axes[0].axvline(0, color='red', linestyle='--')
axes[0].set_xlabel('Residual (Actual − Predicted)')
axes[0].set_title('Residuals Distribution')
axes[0].set_ylabel('Frequency')

axes[1].scatter(ensemble_oof, ens_residuals, alpha=0.2, s=8, color=GREEN)
axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_xlabel('Predicted Sales')
axes[1].set_ylabel('Residuals')
axes[1].set_title('Residuals vs Fitted')
plt.tight_layout()
plt.show()


# In[62]:


best_model = models[best_name]
train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_train, y_log, cv=3,
    train_sizes=np.linspace(0.1, 1.0, 8),
    scoring='neg_root_mean_squared_error', n_jobs=-1)

train_mean = -train_scores.mean(axis=1)
val_mean   = -val_scores.mean(axis=1)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(train_sizes, train_mean, 'o-', color=BLUE,   label='Train log-RMSE')
ax.plot(train_sizes, val_mean,   'o-', color=ORANGE, label='Val log-RMSE')
ax.fill_between(train_sizes,
                train_mean - train_scores.std(axis=1),
                train_mean + train_scores.std(axis=1), alpha=0.15, color=BLUE)
ax.fill_between(train_sizes,
                val_mean - val_scores.std(axis=1),
                val_mean + val_scores.std(axis=1), alpha=0.15, color=ORANGE)
ax.set_xlabel('Training Size')
ax.set_ylabel('Log-RMSE')
ax.set_title(f'Learning Curve — {best_name}', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.show()


# In[63]:


print("\n" + "=" * 60)
print("FINAL EVALUATION REPORT")
print("=" * 60)
print(f"\n{'Model':<25} {'OOF RMSE':>10} {'OOF MAE':>10} {'OOF R²':>8}")
print("-" * 57)
for name in cv_results:
    oof_pred = np.expm1(cv_results[name]['oof'])
    mae = mean_absolute_error(y_train, oof_pred)
    print(f"{name:<25} {cv_results[name]['rmse']:>10.2f} {mae:>10.2f} {cv_results[name]['r2']:>8.4f}")

ens_mae = mean_absolute_error(y_train, ensemble_oof)
print(f"{'Stacked Ensemble':<25} {ensemble_rmse:>10.2f} {ens_mae:>10.2f} {ensemble_r2:>8.4f}")
print(f"{'Baseline (mean)':<25} {baseline_rmse:>10.2f} {'N/A':>10} {'N/A':>8}")
print(f"\n  → Improvement over baseline: {((baseline_rmse - ensemble_rmse)/baseline_rmse)*100:.1f}%")


# In[66]:


Final_prediction = pd.DataFrame({
    'Item_Identifier'  : test['Item_Identifier'],
    'Outlet_Identifier': test['Outlet_Identifier'],
    'Item_Outlet_Sales': final_preds
})


# In[67]:


Final_prediction.to_csv('D:/MS AI and ML/C4/Ensembles Material/bigmart_final_submission.csv', index=False)


# In[68]:


jupyter nbconvert --to script Ensemble_model.ipynb


# In[ ]:




