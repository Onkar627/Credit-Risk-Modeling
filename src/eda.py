import duckdb
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Connect to DuckDB
con = duckdb.connect(
    "data/credit_risk.duckdb",
    read_only=True
)

# Retrieve numerical training data
df = con.execute("""
    SELECT
        loan_amnt,
        annual_inc,
        dti,
        fico_range_low,
        delinq_2yrs,
        inq_last_6mths,
        open_acc,
        total_acc,
        revol_bal,
        revol_util,
        pub_rec,
        default_flag
    FROM modeling_loans
    WHERE issue_date < DATE '2013-01-01'
""").df()

con.close()

# Verify dataset dimensions
print("Training data shape:", df.shape)

# Calculate Pearson correlation matrix
corr = df.corr()

# Correlation of each predictor with the target
print("\nCorrelation with default flag:")
print(
    corr["default_flag"]
    .drop("default_flag")
    .sort_values()
    .round(3)
)

# Create directory for visualizations
Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)

# Generate heatmap
plt.figure(figsize=(12, 9))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Training Data Correlation Matrix")
plt.tight_layout()

plt.savefig(
    "reports/figures/correlation_matrix.png",
    dpi=300
)

plt.close()
print("\nStrong predictor correlations:")

feature_corr = corr.drop(
    index="default_flag",
    columns="default_flag"
)

for i, feature1 in enumerate(feature_corr.columns):

    for feature2 in feature_corr.columns[i + 1:]:

        value = feature_corr.loc[feature1, feature2]

        if abs(value) >= 0.5:

            print(
                f"{feature1} vs {feature2}: {value:.3f}"
            )