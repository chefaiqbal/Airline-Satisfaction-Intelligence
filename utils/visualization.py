"""
Visualization utilities for PCA, SVD, and clustering results.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import os


# Create output directory for plots
os.makedirs('plots', exist_ok=True)

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def plot_variance_explained(variance_ratio, cumulative_variance, title="Variance Explained", save_path=None):
    """
    Plot variance explained by each component and cumulative variance.
    
    Args:
        variance_ratio (np.ndarray): Variance explained ratio for each component.
        cumulative_variance (np.ndarray): Cumulative variance explained.
        title (str): Plot title.
        save_path (str, optional): Path to save the plot.
    """
    n_components = len(variance_ratio)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Individual variance explained
    ax1.bar(range(1, n_components + 1), variance_ratio, alpha=0.7, color='steelblue')
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Variance Explained Ratio')
    ax1.set_title(f'{title} - Individual Components')
    ax1.grid(True, alpha=0.3)
    
    # Cumulative variance explained
    ax2.plot(range(1, n_components + 1), cumulative_variance, marker='o', linestyle='-', color='darkorange')
    ax2.axhline(y=0.9, color='red', linestyle='--', label='90% Variance')
    ax2.axhline(y=0.95, color='green', linestyle='--', label='95% Variance')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Variance Explained')
    ax2.set_title(f'{title} - Cumulative Variance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = f'plots/{title.lower().replace(" ", "_")}.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()


def compare_pca_svd_variance(pca_variance, svd_variance, save_path=None):
    """
    Compare variance explained by PCA and SVD side by side.
    
    Args:
        pca_variance (tuple): (variance_ratio, cumulative_variance) from PCA.
        svd_variance (tuple): (variance_ratio, cumulative_variance) from SVD.
        save_path (str, optional): Path to save the plot.
    """
    pca_ratio, pca_cumulative = pca_variance
    svd_ratio, svd_cumulative = svd_variance
    
    n_components = min(len(pca_ratio), len(svd_ratio), 20)  # Limit to 20 components for clarity
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Individual variance comparison
    x = np.arange(1, n_components + 1)
    width = 0.35
    
    ax1.bar(x - width/2, pca_ratio[:n_components], width, label='PCA', alpha=0.7, color='steelblue')
    ax1.bar(x + width/2, svd_ratio[:n_components], width, label='SVD', alpha=0.7, color='coral')
    ax1.set_xlabel('Component Number')
    ax1.set_ylabel('Variance Explained Ratio')
    ax1.set_title('PCA vs SVD - Individual Variance Explained')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative variance comparison
    ax2.plot(range(1, n_components + 1), pca_cumulative[:n_components], marker='o', linestyle='-', 
             label='PCA', color='steelblue')
    ax2.plot(range(1, n_components + 1), svd_cumulative[:n_components], marker='s', linestyle='--', 
             label='SVD', color='coral')
    ax2.axhline(y=0.9, color='red', linestyle='--', alpha=0.5, label='90% Variance')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Variance Explained')
    ax2.set_title('PCA vs SVD - Cumulative Variance Explained')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = 'plots/pca_vs_svd_comparison.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()


def plot_2d_clusters(X_2d, labels, title="2D Cluster Visualization", save_path=None):
    """
    Plot 2D visualization of clusters.
    
    Args:
        X_2d (np.ndarray): 2D data (n_samples, 2).
        labels (np.ndarray): Cluster labels.
        title (str): Plot title.
        save_path (str, optional): Path to save the plot.
    """
    plt.figure(figsize=(10, 7))
    
    # Create scatter plot with different colors for each cluster
    scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='viridis', 
                         alpha=0.6, edgecolors='k', s=50)
    
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.title(title)
    plt.colorbar(scatter, label='Cluster')
    plt.grid(True, alpha=0.3)
    
    if save_path is None:
        save_path = f'plots/{title.lower().replace(" ", "_").replace("-", "_")}.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()


def plot_3d_clusters(X_3d, labels, title="3D Cluster Visualization", save_path=None):
    """
    Plot 3D visualization of clusters.
    
    Args:
        X_3d (np.ndarray): 3D data (n_samples, 3).
        labels (np.ndarray): Cluster labels.
        title (str): Plot title.
        save_path (str, optional): Path to save the plot.
    """
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create 3D scatter plot
    scatter = ax.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], c=labels, 
                        cmap='viridis', alpha=0.6, edgecolors='k', s=50)
    
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_zlabel('PC3')
    ax.set_title(title)
    
    plt.colorbar(scatter, label='Cluster', shrink=0.8)
    
    if save_path is None:
        save_path = f'plots/{title.lower().replace(" ", "_").replace("-", "_")}.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()


def plot_elbow_curve(k_range, inertias, save_path=None):
    """
    Plot elbow curve for K-means clustering.
    
    Args:
        k_range (list): Range of k values.
        inertias (list): Inertia values for each k.
        save_path (str, optional): Path to save the plot.
    """
    plt.figure(figsize=(10, 6))
    
    plt.plot(k_range, inertias, marker='o', linestyle='-', color='steelblue', linewidth=2)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal k')
    plt.grid(True, alpha=0.3)
    
    if save_path is None:
        save_path = 'plots/elbow_curve.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()


def plot_silhouette_scores(k_range, silhouette_scores, save_path=None):
    """
    Plot silhouette scores for different k values.
    
    Args:
        k_range (list): Range of k values.
        silhouette_scores (list): Silhouette scores for each k.
        save_path (str, optional): Path to save the plot.
    """
    plt.figure(figsize=(10, 6))
    
    plt.plot(k_range, silhouette_scores, marker='o', linestyle='-', color='darkorange', linewidth=2)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score vs Number of Clusters')
    plt.grid(True, alpha=0.3)
    
    if save_path is None:
        save_path = 'plots/silhouette_scores.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()


def plot_clustering_comparison(X_2d, labels_dict, title="Clustering Comparison", save_path=None):
    """
    Plot multiple clustering results side by side.
    
    Args:
        X_2d (np.ndarray): 2D data (n_samples, 2).
        labels_dict (dict): Dictionary with method names as keys and labels as values.
        title (str): Main title.
        save_path (str, optional): Path to save the plot.
    """
    n_methods = len(labels_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=(7 * n_methods, 6))
    
    if n_methods == 1:
        axes = [axes]
    
    for ax, (method_name, labels) in zip(axes, labels_dict.items()):
        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='viridis', 
                           alpha=0.6, edgecolors='k', s=50)
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_title(f'{method_name}')
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Cluster')
    
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path is None:
        save_path = f'plots/{title.lower().replace(" ", "_")}.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()


def plot_feature_importance(components, feature_names, n_components=3, save_path=None):
    """
    Plot feature importance (loadings) for top principal components.
    
    Args:
        components (np.ndarray): Principal components or singular vectors.
        feature_names (list): Names of features.
        n_components (int): Number of top components to visualize.
        save_path (str, optional): Path to save the plot.
    """
    n_components = min(n_components, components.shape[1])
    
    fig, axes = plt.subplots(1, n_components, figsize=(7 * n_components, 6))
    
    if n_components == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        loadings = components[:, i]
        sorted_idx = np.argsort(np.abs(loadings))[::-1][:10]  # Top 10 features
        
        ax.barh(range(len(sorted_idx)), loadings[sorted_idx], color='steelblue')
        ax.set_yticks(range(len(sorted_idx)))
        ax.set_yticklabels([feature_names[j] for j in sorted_idx])
        ax.set_xlabel('Loading Value')
        ax.set_title(f'PC{i+1} - Top Features')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = 'plots/feature_importance.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  → Plot saved: {save_path}")
    plt.close()
