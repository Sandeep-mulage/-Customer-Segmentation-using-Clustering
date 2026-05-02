import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
import joblib

##Load Dataset
df = pd.read_csv("marketing_campaign.csv", sep="\t")

print(df.head())
print(df.info())

##Handle Missing Values
df = df.dropna()

df['Age'] = 2026 - df['Year_Birth']

##Encode Categorical Data
le = LabelEncoder()

df['Education'] = le.fit_transform(df['Education'])
df['Marital_Status'] = le.fit_transform(df['Marital_Status'])


###Create Total Spending Feature (IMPORTANT 🚀)
df['Total_Spending'] = (
    df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] +
    df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds']
)

##Feature Selection (SMART WAY)
features = [
    'Income',
    'Age',
    'Total_Spending',
    'NumWebPurchases',
    'NumStorePurchases'
]

X = df[features]

##Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


##Elbow Method

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

###Train Model
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters


##Visualization
plt.figure(figsize=(8,5))
sns.scatterplot(
    x=df['Income'],
    y=df['Total_Spending'],
    hue=df['Cluster'],
    palette='viridis'
)
plt.title("Customer Segmentation")
plt.show()

##Cluster Analysis (VERY IMPORTANT)
print(df.groupby('Cluster')[features].mean())

