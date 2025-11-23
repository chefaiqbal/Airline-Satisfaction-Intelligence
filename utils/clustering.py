"""
Clustering utilities and evaluation metrics for dimensionality-reduced data.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def perform_kmeans_clustering(X, n_clusters=2, random_state=42):
    """
    Perform K-means clustering on the data.
    
    Args:
        X (np.ndarray): Data matrix (n_samples, n_features).
        n_clusters (int): Number of clusters.
        random_state (int): Random state for reproducibility.
    
    Returns:
        np.ndarray: Cluster labels for each sample.
        KMeans: Fitted KMeans object.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    
    return cluster_labels, kmeans


def evaluate_clustering(X, labels):
    """
    Evaluate clustering quality using multiple metrics.
    
    Args:
        X (np.ndarray): Data matrix (n_samples, n_features).
        labels (np.ndarray): Cluster labels for each sample.
    
    Returns:
        dict: Dictionary containing evaluation metrics.
    """
    # Check if there are at least 2 clusters
    n_clusters = len(np.unique(labels))
    
    if n_clusters < 2:
        return {
            'silhouette_score': None,
            'davies_bouldin_score': None,
            'calinski_harabasz_score': None,
            'n_clusters': n_clusters
        }
    
    # Silhouette Score (higher is better, range: -1 to 1)
    silhouette = silhouette_score(X, labels)
    
    # Davies-Bouldin Index (lower is better)
    davies_bouldin = davies_bouldin_score(X, labels)
    
    # Calinski-Harabasz Score (higher is better)
    calinski_harabasz = calinski_harabasz_score(X, labels)
    
    metrics = {
        'silhouette_score': silhouette,
        'davies_bouldin_score': davies_bouldin,
        'calinski_harabasz_score': calinski_harabasz,
        'n_clusters': n_clusters
    }
    
    return metrics


def compare_clustering(X_original, X_reduced, n_clusters=2, random_state=42):
    """
    Compare clustering performance on original vs reduced data.
    
    Args:
        X_original (np.ndarray): Original data matrix.
        X_reduced (np.ndarray): Reduced-dimensionality data matrix.
        n_clusters (int): Number of clusters.
        random_state (int): Random state for reproducibility.
    
    Returns:
        dict: Comparison results with metrics for both datasets.
    """
    # Cluster original data
    labels_original, _ = perform_kmeans_clustering(X_original, n_clusters, random_state)
    metrics_original = evaluate_clustering(X_original, labels_original)
    
    # Cluster reduced data
    labels_reduced, kmeans_reduced = perform_kmeans_clustering(X_reduced, n_clusters, random_state)
    metrics_reduced = evaluate_clustering(X_reduced, labels_reduced)
    
    comparison = {
        'original': {
            'labels': labels_original,
            'metrics': metrics_original
        },
        'reduced': {
            'labels': labels_reduced,
            'metrics': metrics_reduced,
            'kmeans': kmeans_reduced
        }
    }
    
    return comparison


def find_optimal_clusters(X, max_clusters=10, random_state=42):
    """
    Find optimal number of clusters using elbow method and silhouette score.
    
    Args:
        X (np.ndarray): Data matrix (n_samples, n_features).
        max_clusters (int): Maximum number of clusters to test.
        random_state (int): Random state for reproducibility.
    
    Returns:
        dict: Dictionary with inertia and silhouette scores for each k.
    """
    inertias = []
    silhouette_scores = []
    k_range = range(2, max_clusters + 1)
    
    for k in k_range:
        labels, kmeans = perform_kmeans_clustering(X, n_clusters=k, random_state=random_state)
        inertias.append(kmeans.inertia_)
        
        # Calculate silhouette score
        sil_score = silhouette_score(X, labels)
        silhouette_scores.append(sil_score)
    
    results = {
        'k_range': list(k_range),
        'inertias': inertias,
        'silhouette_scores': silhouette_scores
    }
    
    return results


def clustering_with_true_labels(X, true_labels, n_clusters=None, random_state=42):
    """
    Perform clustering and compare with true labels (if available).
    
    Args:
        X (np.ndarray): Data matrix (n_samples, n_features).
        true_labels (np.ndarray): True labels for samples (e.g., satisfaction).
        n_clusters (int, optional): Number of clusters. If None, use number of unique true labels.
        random_state (int): Random state for reproducibility.
    
    Returns:
        dict: Clustering results with predicted and true labels.
    """
    if n_clusters is None:
        n_clusters = len(np.unique(true_labels))
    
    # Perform clustering
    predicted_labels, kmeans = perform_kmeans_clustering(X, n_clusters, random_state)
    
    # Evaluate clustering
    metrics = evaluate_clustering(X, predicted_labels)
    
    # Calculate accuracy (simple comparison - may need label alignment)
    # Note: K-means labels are arbitrary, so direct comparison may not be meaningful
    # This is a simplified approach
    accuracy = np.mean(predicted_labels == true_labels)
    
    results = {
        'predicted_labels': predicted_labels,
        'true_labels': true_labels,
        'metrics': metrics,
        'accuracy': accuracy,
        'kmeans': kmeans
    }
    
    return results
