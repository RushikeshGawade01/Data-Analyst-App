import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid threading issues
import matplotlib.pyplot as plt
import os

def run_kmeans(df, n_clusters=3):
    """
    Run K-Means clustering on numeric columns
    """
    # Get numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        return {"error": "Need at least 2 numeric columns for clustering"}, None
    
    # Remove rows with missing values
    df_clean = df[numeric_cols].dropna()
    
    if len(df_clean) < n_clusters:
        return {"error": f"Not enough data points for {n_clusters} clusters"}, None
    
    # Use first two numeric columns for visualization
    X = df_clean[numeric_cols[:2]].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    os.makedirs('static', exist_ok=True)

    # Generate main scatter plot with distinct colors and legend
    plt.figure(figsize=(12, 8))
    
    # Define distinct colors for clusters
    colors = ['red', 'yellow', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'cyan']
    
    # Plot points with distinct colors
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        plt.scatter(X[mask, 0], X[mask, 1], 
                   c=colors[cluster_id % len(colors)], 
                   alpha=0.7, edgecolors='k', s=100,
                   label=f'Cluster {cluster_id}')
    
    # Plot centroids with same colors
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    for i, centroid in enumerate(centroids):
        plt.scatter(centroid[0], centroid[1], 
                   marker='X', s=300, c=colors[i % len(colors)], 
                   edgecolors='black', linewidths=2,
                   label=f'Centroid {i}')
    
    plt.xlabel(numeric_cols[0])
    plt.ylabel(numeric_cols[1])
    plt.title(f'K-Means Clustering (k={n_clusters})')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path1 = 'static/clustering_plot.png'
    plt.savefig(plot_path1, dpi=110, bbox_inches='tight')
    plt.close()

    # Remove silhouette image to keep a single concise plot
    sil_score = None
    plot_path2 = None
    
    # Calculate cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = dict(zip(unique, counts))
    
    # Calculate inertia (sum of squared distances)
    inertia = kmeans.inertia_
    
    # Interpretation
    interpretation = generate_clustering_interpretation(n_clusters, cluster_sizes, inertia, numeric_cols[:2], sil_score)
    conclusion = generate_clustering_conclusion(sil_score, n_clusters)
    
    # Add centroid values to results
    centroid_values = {}
    for i, centroid in enumerate(centroids):
        centroid_values[f'Cluster {i}'] = {
            numeric_cols[0]: f"{centroid[0]:.3f}",
            numeric_cols[1]: f"{centroid[1]:.3f}"
        }
    
    results = {
        'n_clusters': n_clusters,
        'features_used': f"{numeric_cols[0]}, {numeric_cols[1]}",
        'cluster_sizes': cluster_sizes,
        'inertia': f"{inertia:.2f}",
        'centroid_values': centroid_values,
        'interpretation': interpretation + ("<br><br><strong>Conclusion:</strong> " + conclusion)
    }
    
    images = [plot_path1]
    results['images'] = images
    return results, plot_path1

def generate_clustering_interpretation(n_clusters, cluster_sizes, inertia, features, sil_score):
    """Generate automatic interpretation of clustering results"""
    interpretation = []
    
    interpretation.append(f"✓ Created {n_clusters} distinct clusters using '{features[0]}' and '{features[1]}'")
    
    # Cluster balance
    sizes = list(cluster_sizes.values())
    max_size = max(sizes)
    min_size = min(sizes)
    ratio = max_size / min_size if min_size > 0 else float('inf')
    
    if ratio < 2:
        interpretation.append("• Clusters are well-balanced in size")
    else:
        interpretation.append(f"• Clusters are imbalanced (largest/smallest ratio: {ratio:.1f})")
    
    # Size breakdown
    size_str = ", ".join([f"Cluster {k}: {v} points" for k, v in cluster_sizes.items()])
    interpretation.append(f"• Distribution: {size_str}")
    
    # Compactness
    if inertia < 1000:
        interpretation.append("• Clusters are compact and well-separated")
    else:
        interpretation.append("• Clusters show high spread. Consider increasing k or feature engineering")

    # Silhouette
    if sil_score is not None:
        if sil_score >= 0.5:
            interpretation.append(f"✓ Silhouette score {sil_score:.2f}: clear structure")
        elif sil_score >= 0.3:
            interpretation.append(f"○ Silhouette score {sil_score:.2f}: moderate structure")
        else:
            interpretation.append(f"✗ Silhouette score {sil_score:.2f}: weak cluster separation")
    
    interpretation.append("💡 Use these clusters to identify distinct groups in your data for targeted analysis")
    
    return "<br>".join(interpretation)

def generate_clustering_conclusion(sil_score, k):
    if sil_score is None:
        return f"Clustering formed {k} groups. Try varying k to evaluate structure."
    if sil_score >= 0.5:
        return f"Clusters are well-separated at k={k}; suitable for segmentation."
    if sil_score >= 0.3:
        return f"Moderate separation at k={k}; consider tuning features or k."
    return f"Weak separation at k={k}; try different k or normalize/engineer features."