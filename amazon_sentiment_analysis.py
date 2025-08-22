import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("Reviews.csv")

# Drop nulls
df = df.dropna(subset=["Text"])

# Take only 5000 reviews for speed
df = df.head(5000)

# Sentiment Analysis
df['Polarity'] = df['Text'].apply(lambda x: TextBlob(x).sentiment.polarity)
df['Sentiment'] = df['Polarity'].apply(lambda x: 'Positive' if x > 0 else ('Negative' if x < 0 else 'Neutral'))

# Save as CSV for Tableau
df.to_csv("amazon_reviews_sentiment.csv", index=False)

# Plot Sentiment Count
sns.countplot(data=df, x="Sentiment")
plt.title("Amazon Review Sentiment Analysis")
plt.show()
