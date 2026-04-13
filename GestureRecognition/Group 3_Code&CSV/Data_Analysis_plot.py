#GROUP-3
#NAME: KAUSHIK BUDIDA & PREMA LATHA KOLUKULAPALLY


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
import numpy as np

# Load gesture log CSV
df = pd.read_csv("gesture_log.csv")
# Clean and calculate durations
df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce")
df["end_time"] = pd.to_numeric(df["end_time"], errors="coerce")
df = df.dropna(subset=["start_time", "end_time"])
df["duration"] = df["end_time"] - df["start_time"]

# Group by user and gesture
gesture_summary = df.groupby(["user", "gesture"]).agg(
    total_duration=("duration", "sum"),
    total_gestures=("gesture", "count")
).reset_index()

# Compute average time per gesture
gesture_summary["avg_time_per_gesture"] = (
    gesture_summary["total_duration"] / gesture_summary["total_gestures"]
)

# Extract user number and sort numerically
gesture_summary["user_num"] = gesture_summary["user"].str.extract(r'(\d+)').astype(int)
gesture_summary = gesture_summary.sort_values("user_num")

# Reassign user as a categorical column in sorted order
sorted_users = gesture_summary["user"].drop_duplicates().tolist()
gesture_summary["user"] = pd.Categorical(gesture_summary["user"], categories=sorted_users, ordered=True)

# Plotting
plt.figure(figsize=(10, 6))
sns.barplot(data=gesture_summary, x="gesture", y="avg_time_per_gesture", hue="user")
plt.title("Average Time Taken to Perform Each Gesture (Per User)")
plt.xlabel("Gesture")
plt.ylabel("Average Time (seconds)")
plt.legend(title="User", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
