# Data Manupulation
import pandas as pd

# Data Visualization
import matplotlib.pyplot as plt
# plt.ion()
import seaborn as sns

# Ignore Warnings
import warnings
warnings.filterwarnings("ignore")

# Display graphs inside notebook
# %matplotlib inline
# Load the dataset
df = pd.read_csv("historical_data.csv")

# Display first 5 rows
print(df.head())

# Shape of the dataset
print("Shape of Dataset:", df.shape)

# coloumn names
print("\nColumns:")
print(df.columns)

# Information about dataset
print("\nDataset Information: ")
print(df.info())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# check Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# DATA CLEANING
# Check for duplicate rows
print("Duplicate Rows: ", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()
print("Shape after removing duplicates: ", df.shape)

# check datatypes
print(df.dtypes)

# Convert Unix timestamp to Readable Date
df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms")

# Display first few converted values
print(df[["Timestamp"]].head())

# for separate date and time columns
# create date column
df["Date"] = df["Timestamp"].dt.date

# create Time column
df["Time"] = df["Timestamp"].dt.time

print(df[["Timestamp", "Date", "Time"]].head())

# check missing value again
print(df.isnull().sum())

# For checking unique coin
print("Unique Coins: ")
print(df["Coin"].unique())

# count trades for Each Coin
print(df["Coin"].value_counts())

# check closed Pnl statistics
print(df["Closed PnL"].describe())

# closed PnL Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Closed PnL"], bins=50, kde=True)
plt.title("Distribution of cclosed PnL")
plt.xlabel("Closed PnL")
plt.ylabel("Frequency")
plt.show()

# PnL by Coin
plt.figure(figsize=(10, 6))
sns.boxplot(x="Coin", y="Closed PnL", data=df)
plt.title("Closed PnL Distribution per coin")
plt.xticks(rotation=45)
plt.show()

# Trade size vs PnL
plt.figure(figsize=(8, 5))
sns.scatterplot(x="Size USD", y="Closed PnL", hue="Coin", data=df, alpha=0.6)
plt.title("Trade size (USD) vs Closed PnL")
plt.xlabel("Trade size (USD)")
plt.ylabel("Closed PnL")
plt.show()

# Merge sentiment data
# Load the fear/ gread dataset
sentiment_df = pd.read_csv("fear_greed_index.csv")

# convert date columns to datetime
sentiment_df["Date"] = pd.to_datetime(sentiment_df["Date"])
df["Date"] = pd.to_datetime(df["Date"])
# Merge datasets on Date
merged_df = pd.merge(df, sentiment_df, on="Date", how="inner")
print(merged_df.head())

avg_pnl_sentiment = merged_df.groupby("Classification")["Closed PnL"].mean()
print("Average Closed PnL by Market Sentiment:")
print(avg_pnl_sentiment)


# visualize sentiment impact
plt.figure(figsize=(8,5))
sns.boxplot(x="Classification", y="Closed PnL", data=merged_df)
plt.title("Trader Performance under Fear vs Greed")
plt.xlabel("Market Sentiment")
plt.ylabel("Closed PnL")
plt.show()

# Trend Over Time
daily_pnl = merged_df.groupby(["Date", "Classification"])["Closed PnL"].mean().reset_index()
plt.figure(figsize=(12, 6))
sns.lineplot(x="Date", y="Closed PnL", hue="Classification", data=daily_pnl)
plt.title("Daily Average PnL under Fear vs Greed")
plt.xlabel("Date")
plt.ylabel("Average Closed PnL")
plt.show()

