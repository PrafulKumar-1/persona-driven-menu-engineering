
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic customer data
data = {
    'CustomerID': range(1, 101),
    'Age': np.random.randint(18, 65, 100),
    'Gender': np.random.choice(['Male', 'Female'], 100),
    'OrderFrequency': np.random.randint(1, 15, 100),
    'AvgOrderValue': np.random.uniform(10, 50, 100),
    'Preference_Spicy': np.random.choice([0, 1], 100, p=[0.7, 0.3]),
    'Preference_Vegetarian': np.random.choice([0, 1], 100, p=[0.8, 0.2])
}

df = pd.DataFrame(data)

# Convert Gender to numerical data
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Select features for clustering
features = ['Age', 'Gender', 'OrderFrequency', 'AvgOrderValue', 'Preference_Spicy', 'Preference_Vegetarian']
X = df[features]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Determine optimal number of clusters using the Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=0)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow Method graph
plt.figure(figsize=(8, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# Apply KMeans clustering with the chosen number of clusters (e.g., 3)
kmeans = KMeans(n_clusters=3, init='k-means++', max_iter=300, n_init=10, random_state=0)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Analyze the clusters
cluster_summary = df.groupby('Cluster').mean()
print("Cluster Summary:")
print(cluster_summary)

# Visualize the clusters (example: Age vs AvgOrderValue)
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Age', y='AvgOrderValue', hue='Cluster', data=df, palette='viridis')
plt.title('Customer Segmentation: Age vs AvgOrderValue')
plt.xlabel('Age')
plt.ylabel('Average Order Value')
plt.show()

# Example: Analyze cluster characteristics
for cluster_id in range(3):
    cluster_data = df[df['Cluster'] == cluster_id]
    print(f"\nCharacteristics of Cluster {cluster_id}:")
    print(f"  Average Age: {cluster_data['Age'].mean():.2f}")
    print(f"  Gender Ratio (Female): {cluster_data['Gender'].mean():.2f}") # 1 is female, 0 is male
    print(f"  Average Order Frequency: {cluster_data['OrderFrequency'].mean():.2f}")
    print(f"  Average Order Value: ${cluster_data['AvgOrderValue'].mean():.2f}")
    print(f"  Preference for Spicy: {cluster_data['Preference_Spicy'].mean():.2f}")
    print(f"  Preference for Vegetarian: {cluster_data['Preference_Vegetarian'].mean():.2f}")