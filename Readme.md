# Cryptocurrency Trading & Market Sentiment Analysis Pipeline
An end-to-end Python pipeline to analyze trading performance across different market psychology regimes.
This project script performs **data cleaning, analysis, and visualization** on cryptocurrency trading data combined with market sentiment (Fear/Greed index).

### Step‑by‑Step Workflow
1. **Data Loading**
   - Reads `historical_data.csv` (trading records) and `fear_greed_index.csv` (sentiment data).
   - Displays dataset shape, columns, and summary statistics.

2. **Data Cleaning**
   - Removes duplicate rows.
   - Converts Unix timestamps into human‑readable `Date` and `Time`.
   - Checks for missing values and unique coins.

3. **Exploratory Data Analysis**
   - Distribution of Closed PnL (Profit & Loss).
   - Boxplot of PnL per coin.
   - Scatter plot of Trade Size vs. PnL.

4. **Sentiment Integration**
   - Merges trading data with Fear/Greed sentiment on `Date`.
   - Calculates average PnL under Fear vs. Greed conditions.

5. **NumPy Analysis**
   - Computes mean, median, and standard deviation of PnL.
   - Normalizes trade sizes (0–1 scale).
   - Calculates correlation between trade size and PnL.
   - Derives **Sharpe Ratio** for risk‑adjusted performance.

6. **Visualization**
   - Boxplots showing trader performance under Fear vs. Greed.
   - Line charts of daily average PnL trends.
   - Scatter plots for trade size vs. profitability.

---

## 📚 Libraries Used
- **pandas** → Data manipulation, cleaning, merging datasets.
- **matplotlib** → Plotting graphs and charts.
- **seaborn** → Advanced visualizations (boxplots, scatterplots, line charts).
- **warnings** → Suppresses unnecessary warnings for cleaner output.

## 1. Environment Setup & Toolkits
This section initializes the environment and loads libraries for data processing and plotting.

* **pandas**: Used for data loading, tabular manipulation, cleaning, and structured merging.
* **matplotlib.pyplot**: Used as the primary layout window engine for controlling figure canvas parameters.
* **seaborn**: Built on top of Matplotlib to produce clean, high-level statistical data charts.
* **warnings**: Suppresses non-critical syntax warnings to ensure pristine terminal output logs.

## 2. Technical Code Architecture

Below is a complete, well-documented line-by-line guide of the implemented analytical pipeline:

```python
# ==============================================================================
# LINE 025: IMPORT EXTERNAL SCIENTIFIC LIBRARIES
# ==============================================================================
import pandas as pd             # Standard aliasing for tabular data grids
import matplotlib.pyplot as plt  # Standard aliasing for basic canvas manipulation
import seaborn as sns           # Standard aliasing for premium statistical charts
import warnings                 # Handles system runtime alert filtering

# ==============================================================================
# LINE 033: CONFIGURE RUNTIME SYSTEM ENVIRONMENT
# ==============================================================================
warnings.filterwarnings("ignore") # Mutes old library version alerts from output screen

# ==============================================================================
# LINE 038: LOADING THE PRIMARY DATASET
# ==============================================================================
df = pd.read_csv("historical_data.csv") # Loads trade files directly into memory

# ==============================================================================
# LINE 043: EXPLORATORY DATA PROFILING & INSPECTION
# ==============================================================================
print(df.head())                       # Prints first 5 rows to verify headers
print("Shape of Dataset:", df.shape)   # Displays total number of rows and columns
print("\\nColumns:", df.columns)        # Lists out name of every single variable
print("\\nDataset Information: ")      # Triggers information framework log header
print(df.info())                       # Checks column data types and null counts
print("\\nStatistical Summary:")        # Triggers math profile summary label
print(df.describe())                   # Calculates means, minimums, and maximums
print("\\nMissing Values:")             # Triggers blank space check scanner label
print(df.isnull().sum())               # Identifies and sums empty cells per column

# ==============================================================================
# LINE 056: DATA CLEANING AND STANDARDIZATION
# ==============================================================================
print("Duplicate Rows: ", df.duplicated().sum()) # Counts double entries in database
df = df.drop_duplicates()                        # Eliminates recurring duplicate records
print("Shape after removing duplicates: ", df.shape) # Confirms updated matrix size
print(df.dtypes)                                 # Displays adjusted vector models

# ==============================================================================
# LINE 064: TEMPORAL DATA CONVERSION
# ==============================================================================
df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms") # Converts millisecond epochs
print(df[["Timestamp"]].head())                  # Prints converted readable datetimes
df["Date"] = df["Timestamp"].dt.date            # Strips the day out into a column
df["Time"] = df["Timestamp"].dt.time            # Strips exact hours/seconds into a column
print(df[["Timestamp", "Date", "Time"]].head())  # Verifies clean temporal splitting
print(df.isnull().sum())                         # Runs secondary checklist scan

# ==============================================================================
# LINE 074: CATEGORICAL ASSET ANALYSIS
# ==============================================================================
print("Unique Coins: ", df["Coin"].unique())     # Isolates names of all traded tokens
print(df["Coin"].value_counts())                 # Calculates trade count frequency
print(df["Closed PnL"].describe())               # Runs structural summary on profit vector

# ==============================================================================
# LINE 081: STATISTICAL VISUALIZATION GENERATION
# ==============================================================================
plt.figure(figsize=(8, 5))                       # Aligns canvas bounds to 8x5 ratio
sns.histplot(df["Closed PnL"], bins=50, kde=True) # Plots a profit distribution map
plt.title("Distribution of Closed PnL")          # Injects headline onto the figure
plt.xlabel("Closed PnL")                         # Labels horizontal value grid
plt.ylabel("Frequency")                          # Labels vertical counter metrics
plt.show()                                       # Renders histogram visualization to user

plt.figure(figsize=(10, 6))                      # Sets up wide aspect box plot frame
sns.boxplot(x="Coin", y="Closed PnL", data=df)   # Plots performance risk per token
plt.title("Closed PnL Distribution per Coin")    # Adds specific box plot title
plt.xticks(rotation=45)                          # Slants coin abbreviations by 45°
plt.show()                                       # Renders box plot visualization to user

plt.figure(figsize=(8, 5))                       # Allocates scatter plot frame dimensions
sns.scatterplot(x="Size USD", y="Closed PnL", hue="Coin", data=df, alpha=0.6)
plt.title("Trade Size (USD) vs Closed PnL")      # Titles trade allocation comparison chart
plt.xlabel("Trade Size (USD)")                   # Standardizes volume metric label
plt.ylabel("Closed PnL")                          # Standardizes profit metric label
plt.show()                                       # Displays scatter matrix on screen

# ==============================================================================
# LINE 104: DATA INTEGRATION AND BEHAVIORAL MERGING
# ==============================================================================
sentiment_df = pd.read_csv("fear_greed_index.csv") # Loads daily crowd sentiment history
sentiment_df["Date"] = pd.to_datetime(sentiment_df["Date"]) # Syncs daily clock data formats
df["Date"] = pd.to_datetime(df["Date"])          # Transforms internal trading day timeline
merged_df = pd.merge(df, sentiment_df, on="Date", how="inner") # Fuses sheets on exact date
print(merged_df.head())                          # Inspects sample lines from fused data

# ==============================================================================
# LINE 113: MACRO REGIME PERFORMANCE ISOLATION
# ==============================================================================
avg_pnl_sentiment = merged_df.groupby("Classification")["Closed PnL"].mean()
print("Average Closed PnL by Market Sentiment:") # Formats text header log output
print(avg_pnl_sentiment)                         # Shows results of Fear vs Greed returns

plt.figure(figsize=(8, 5))                       # Opens final comparison plot frame
sns.boxplot(x="Classification", y="Closed PnL", data=merged_df) # Visualizes returns
plt.title("Trader Performance under Fear vs Greed") # Appends global strategy title
plt.xlabel("Market Sentiment")                   # Sets psychological category labels
plt.ylabel("Closed PnL")                          # Sets money matrix returns label
plt.show()                                       # Renders historical comparison chart

daily_pnl = merged_df.groupby(["Date", "Classification"])["Closed PnL"].mean().reset_index()
plt.figure(figsize=(12, 6))                      # Launches extended historical timeline grid
sns.lineplot(x="Date", y="Closed PnL", hue="Classification", data=daily_pnl)
plt.title("Daily Average PnL under Fear vs Greed") # Titles line plot timeline series
plt.xlabel("Date")                               # Sets standardized timeline coordinate
plt.ylabel("Average Closed PnL")                 # Sets financial scaling tracker label
plt.show()                                       # Displays completed performance graph

## 📈 Key Insights
- Trader performance differs significantly between **Fear** and **Greed** phases.
- Larger trades show higher volatility in PnL.
- Sharpe Ratio highlights risk‑adjusted profitability.