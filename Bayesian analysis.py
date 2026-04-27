"""
Bayesian analysis of FMT theta power across BCI runs
tACS-BCI experiment: Active (P822, P521) vs Sham (P522)

Inputs are the per-run theta values already extracted from EEG.
No raw EEG required.

Run: python bayesian_analysis.py
"""

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats
import matplotlib.pyplot as plt

# ============================================================
# DATA: per-run FMT theta (Run 2-8, Run 1 excluded as baseline)
# ============================================================

# raw theta power (uV^2 or whatever your unit is — same as zscore-fmt-power.py output)
P822_raw = np.array([3.3824, 3.9213, 3.2629, 3.3896, 4.0478, 6.4882, 3.0955])  # Active
P521_raw = np.array([3.1087, 4.8164, 2.3853, 3.3237, 2.5993, 3.8053, 2.7037])  # Active
P522_raw = np.array([5.4218, 5.2326, 5.0465, 5.5778, 4.2610, 2.8363, 4.0165])  # Sham

# z-scored within subject (Run 1 excluded baseline)
P822_z = np.array([-0.5133, -0.0182, -0.6232, -0.5068,  0.0980,  2.3404, -0.7770])
P521_z = np.array([-0.1799,  2.0101, -1.1074,  0.0959, -0.8331,  0.7134, -0.6991])
P522_z = np.array([ 0.8732,  0.6653,  0.4606,  1.0447, -0.4029, -1.9692, -0.6717])

runs = np.arange(2, 9)  # Run 2..8

active_mean_z   = (P822_z   + P521_z)   / 2
active_mean_raw = (P822_raw + P521_raw) / 2


# ============================================================
# Helper: BF10 interpretation (Lee & Wagenmakers 2014)
# ============================================================
def interpret_bf(bf):
    bf = float(bf)
    if bf > 100:    return "Extreme H1"
    if bf > 30:     return "Very strong H1"
    if bf > 10:     return "Strong H1"
    if bf > 3:      return "Moderate H1"
    if bf > 1:      return "Anecdotal H1"
    if bf > 1/3:    return "Anecdotal H0"
    if bf > 1/10:   return "Moderate H0"
    if bf > 1/30:   return "Strong H0"
    return "Very strong H0"


# ============================================================
# 1. Bayesian correlation: trajectory across runs
# ============================================================
print("=" * 70)
print("1) BAYESIAN CORRELATION — theta trajectory across BCI runs")
print("=" * 70)

trajectories = [
    ("P822 (Active)",     P822_z,         P822_raw),
    ("P521 (Active)",     P521_z,         P521_raw),
    ("Active mean",       active_mean_z,  active_mean_raw),
    ("P522 (Sham)",       P522_z,         P522_raw),
    ("Active − Sham",     active_mean_z - P522_z, active_mean_raw - P522_raw),
]

rows = []
for label, y_z, y_raw in trajectories:
    c_z   = pg.corr(runs, y_z,   method='pearson')
    c_raw = pg.corr(runs, y_raw, method='pearson')
    rows.append({
        "Series": label,
        "r (z)":     f"{c_z['r'].iloc[0]:+.3f}",
        "BF10 (z)":  f"{float(c_z['BF10'].iloc[0]):.2f}",
        "r (raw)":   f"{c_raw['r'].iloc[0]:+.3f}",
        "BF10 (raw)":f"{float(c_raw['BF10'].iloc[0]):.2f}",
        "Interp (raw)": interpret_bf(c_raw['BF10'].iloc[0]),
    })
df_traj = pd.DataFrame(rows)
print(df_traj.to_string(index=False))


# ============================================================
# 2. Run 7 spike: one-sample t-BF on (active − sham) at Run 7
# ============================================================
print()
print("=" * 70)
print("2) RUN 7 SPIKE — one-sample t-BF on (active − sham) ≠ 0")
print("=" * 70)

for label, P822_arr, P521_arr, P522_arr in [
    ("Z-score", P822_z, P521_z, P522_z),
    ("Raw",     P822_raw, P521_raw, P522_raw),
]:
    diff = np.array([P822_arr[5], P521_arr[5]]) - P522_arr[5]
    t, p_two = stats.ttest_1samp(diff, 0)
    bf10 = float(pg.bayesfactor_ttest(t, nx=len(diff)))
    print(f"  [{label}] diff = {diff.round(3)}, "
          f"t = {t:+.3f}, p = {p_two:.3f}, "
          f"BF10 = {bf10:.3f}  ({interpret_bf(bf10)})")


# ============================================================
# 3. Descriptive: absolute level and time-on-task drop
# ============================================================
print()
print("=" * 70)
print("3) DESCRIPTIVE — baseline levels & late-session decline")
print("=" * 70)
print(f"  P822 (Active) raw mean: {P822_raw.mean():.3f}")
print(f"  P521 (Active) raw mean: {P521_raw.mean():.3f}")
print(f"  P522 (Sham)   raw mean: {P522_raw.mean():.3f}")
print(f"  → Sham starts {P522_raw.mean()/active_mean_raw.mean():.2f}x higher than active mean")
print()
print(f"  Sham Run 2-5 mean: {P522_raw[:4].mean():.3f}")
print(f"  Sham Run 7-8 mean: {P522_raw[5:].mean():.3f}")
print(f"  Sham decline:      {P522_raw[:4].mean() - P522_raw[5:].mean():+.3f}")
print()
print(f"  Active Run 2-5 mean: {active_mean_raw[:4].mean():.3f}")
print(f"  Active Run 7-8 mean: {active_mean_raw[5:].mean():.3f}")
print(f"  Active decline:      {active_mean_raw[:4].mean() - active_mean_raw[5:].mean():+.3f}")


# ============================================================
# 4. Plots — z-scored AND raw side by side
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

for ax, (P822_arr, P521_arr, P522_arr, am, title, ylabel) in zip(
    axes,
    [(P822_z,   P521_z,   P522_z,   active_mean_z,
      "FMT Theta — Z-scored", "Z-scored theta power"),
     (P822_raw, P521_raw, P522_raw, active_mean_raw,
      "FMT Theta — Raw", "Theta power (raw)")]
):
    ax.plot(runs, P822_arr, '--', color='#9ecae1', label='Active P822', alpha=0.8)
    ax.plot(runs, P521_arr, '--', color='#a1d99b', label='Active P521', alpha=0.8)
    ax.plot(runs, P522_arr, 'o-', color='#ff7f0e', label='Sham P522', linewidth=2)
    ax.plot(runs, am,        'o-', color='#1f77b4', label='Active mean', linewidth=2)
    ax.axhline(0 if "Z" in title else am.mean(),
               color='gray', linestyle=':', alpha=0.4)
    ax.set_xlabel('BCI Run')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.suptitle("FMT Theta across BCI Runs (Run 1 excluded)", fontsize=13)
plt.tight_layout()
plt.savefig('fmt_theta_bayesian.png', dpi=150, bbox_inches='tight')
print()
print("Saved figure: fmt_theta_bayesian.png")
plt.show()


# ============================================================
# 5. Save summary table
# ============================================================
df_traj.to_csv('bayesian_results.csv', index=False)
print("Saved table:  bayesian_results.csv")

print()
print("=" * 70)
print("INTERPRETATION (Lee & Wagenmakers 2014)")
print("  BF10 < 1/3 : evidence for H0 (no effect)")
print("  1/3 - 1    : anecdotal for H0")
print("  1 - 3      : anecdotal for H1")
print("  3 - 10     : moderate for H1")
print("  10 - 30    : strong for H1")
print("  > 30       : very strong for H1")
print("=" * 70)