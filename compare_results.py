# compare_results.py
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

res_files = sorted(Path('results').glob('exp_*_.csv'))
dfs = []
for f in res_files:
    df = pd.read_csv(f)
    # each file contains rows for dims; compute mean per-dim if repeated rows exist
    df_group = df.groupby('dim').agg({'mse':'mean','mae':'mean','r2':'mean','ang_err':'mean'}).reset_index()
    df_group['exp'] = f.name
    dfs.append(df_group)
if not dfs:
    print("No result CSVs found in results/")
    raise SystemExit(1)

all_df = pd.concat(dfs, ignore_index=True)
pivot_mse = all_df.pivot(index='dim', columns='exp', values='mse')
print("Per-dim MSE comparison:")
print(pivot_mse)

# simple barplot for dim0/dim1
for dim in pivot_mse.index:
    pivot_mse.loc[dim].plot(kind='bar', title=f'Dim {dim} MSE comparison')
    plt.ylabel('MSE')
    plt.tight_layout()
    plt.savefig(f'results/compare_dim{dim}_mse.png')
    plt.clf()
print("Saved comparison plots to results/")
