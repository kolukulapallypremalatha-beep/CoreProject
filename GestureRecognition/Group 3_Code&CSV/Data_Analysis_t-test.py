#GROUP-3
#NAME: KAUSHIK BUDIDA & PREMA LATHA KOLUKULAPALLY


import pandas as pd
from scipy.stats import ttest_ind
from itertools import combinations
import matplotlib.pyplot as plt

# Load gesture log CSV
df = pd.read_csv("gesture_log.csv")

# Clean and calculate durations
df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce")
df["end_time"] = pd.to_numeric(df["end_time"], errors="coerce")
df = df.dropna(subset=["start_time", "end_time"])
df["duration"] = df["end_time"] - df["start_time"]

# Get gestures and sort to prioritize 'A'
gestures = sorted(df["gesture"].unique(), key=lambda x: (x != 'A', x))

# Generate combinations, prioritizing A
all_combinations = list(combinations(gestures, 2))
a_first = [pair for pair in all_combinations if pair[0] == 'A']
remaining = [pair for pair in all_combinations if pair[0] != 'A']
ordered_combinations = a_first + remaining

# Store results
results = []

print("T-Test Results for Gesture Duration Comparisons:\n")

for g1, g2 in ordered_combinations:
    g1_times = df[df["gesture"] == g1]["duration"]
    g2_times = df[df["gesture"] == g2]["duration"]

    t_stat, p_value = ttest_ind(g1_times, g2_times, equal_var=False)

    result = {
        "Comparison": f"{g1} vs {g2}",
        "T-statistic": t_stat,
        "P-value": p_value,
        "Significant": p_value < 0.05
    }
    results.append(result)

    print(f"{g1} vs {g2}:")
    print(f"  T-statistic: {t_stat:.4f}")
    print(f"  P-value    : {p_value:.4f}")
    if p_value < 0.05:
        print("Statistically significant difference\n")
    else:
        print("Not statistically significant\n")

# Convert results to DataFrame
results_df = pd.DataFrame(results)

# Plotting
plt.figure(figsize=(6, 6))
bars = plt.bar(results_df["Comparison"], results_df["P-value"], color="skyblue")

# Highlight significant differences
for i, bar in enumerate(bars):
    if results_df.loc[i, "Significant"]:
        bar.set_color("red")

# Plotting
plt.axhline(y=0.05, color="black", linestyle="--", label="Significance Threshold (p=0.05)")

plt.title("P-values for Gesture Duration Comparisons (T-Test)")
plt.ylabel("P-value")
plt.xlabel("Gesture Comparison")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()
