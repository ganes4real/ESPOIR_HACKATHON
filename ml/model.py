
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

def create_model(data):
    # Assuming data is a pandas DataFrame with columns like 'pm2_5', 'so2', 'no2', etc.
    features = data[['pm2_5', 'so2', 'no2']]
    
    # Using KMeans for clustering
    kmeans = KMeans(n_clusters=3, random_state=0)
    data['cluster'] = kmeans.fit_predict(features)
    
    # Visualizing the clusters
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=data, x='pm2_5', y='so2', hue='cluster', palette='viridis', s=100)
    plt.title('Air Pollution Components Clustering')
    plt.xlabel('PM2.5')
    plt.ylabel('SO2')
    plt.legend(title='Cluster')
    
    # Save the plot to a file
    plt.savefig('static/pollution_clusters.png')
    
    return 'static/pollution_clusters.png'
