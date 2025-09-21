# ===============================
# 📊 Analyzing Data with Pandas and Matplotlib
# ===============================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------
# Task 1: Load and Explore the Dataset
# -------------------------------

print("Loading dataset...")

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame

    # Add target (species) column
    df['species'] = iris.target_names[iris.target]

    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    print("\nDataset Info:")
    print(df.info())

    print("\nChecking for missing values:")
    print(df.isnull().sum())

except FileNotFoundError:
    print("❌ Dataset file not found. Please check the path.")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

print("\nBasic Statistics:")
print(df.describe())

print("\nAverage petal length by species:")
print(df.groupby("species")["petal length (cm)"].mean())

# -------------------------------
# Task 3: Data Visualization
# -------------------------------

# Set Seaborn style for better visuals
sns.set(style="whitegrid")

# 1. Line Chart (trend of petal length across samples)
plt.figure(figsize=(8, 5))
plt.plot(df["petal length (cm)"], label="Petal Length")
plt.title("Line Chart: Petal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average sepal width by species)
plt.figure(figsize=(8, 5))
df.groupby("species")["sepal width (cm)"].mean().plot(kind="bar", color="skyblue")
plt.title("Bar Chart: Average Sepal Width by Species")
plt.xlabel("Species")
plt.ylabel("Average Sepal Width (cm)")
plt.show()

# 3. Histogram (distribution of petal width)
plt.figure(figsize=(8, 5))
plt.hist(df["petal width (cm)"], bins=15, color="lightgreen", edgecolor="black")
plt.title("Histogram: Distribution of Petal Width")
plt.xlabel("Petal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal length vs petal length)
plt.figure(figsize=(8, 5))
for species in df["species"].unique():
    subset = df[df["species"] == species]
    plt.scatter(subset["sepal length (cm)"], subset["petal length (cm)"], label=species)

plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# -------------------------------
# Findings / Observations
# -------------------------------
print("\nObservations:")
print("- Setosa flowers generally have smaller petal lengths and widths.")
print("- Virginica flowers tend to have the largest petal dimensions.")
print("- There’s a clear positive correlation between sepal length and petal length.")
