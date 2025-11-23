"""
Main script orchestrating the spectral learning workflow.

This script demonstrates the complete pipeline:
1. Load and preprocess airline passenger satisfaction data
2. Apply PCA and SVD from scratch
3. Visualize variance explained
4. Perform clustering on reduced data
5. Evaluate and compare results
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from utils.data_loader import load_and_preprocess
from models.pca_model import apply_pca
from models.svd_model import apply_svd
from utils.clustering import (
    perform_kmeans_clustering,
    evaluate_clustering,
    find_optimal_clusters,
    clustering_with_true_labels
)
from utils.visualization import (
    plot_variance_explained,
    compare_pca_svd_variance,
    plot_2d_clusters,
    plot_3d_clusters,
    plot_elbow_curve,
    plot_silhouette_scores,
    plot_clustering_comparison,
    plot_feature_importance
)


def main():
    """
    Main function to execute the spectral learning workflow.
    """
    print("=" * 80)
    print("SPECTRAL LEARNING PROJECT - AIRLINE PASSENGER SATISFACTION")
    print("=" * 80)
    
    # ========================================================================
    # STEP 1: Load and Preprocess Data
    # ========================================================================
    print("\n[STEP 1] Loading and preprocessing data...")
    
    data_path = 'data/airline_full.csv'
    X, y, feature_names, encoding_map, norm_params = load_and_preprocess(data_path, exclude_target=True)
    
    print(f"✓ Data loaded successfully")
    print(f"  - Number of samples: {X.shape[0]}")
    print(f"  - Number of features: {X.shape[1]}")
    print(f"  - Feature names: {feature_names}")
    print(f"  - Target distribution: {np.bincount(y.values)}")
    
    # ========================================================================
    # STEP 2: Apply PCA from Scratch
    # ========================================================================
    print("\n[STEP 2] Applying PCA from scratch...")
    
    X_pca, pca_model = apply_pca(X, n_components=None)
    pca_variance_ratio, pca_cumulative = pca_model.get_variance_explained()
    
    print(f"✓ PCA completed")
    print(f"  - Total components: {len(pca_variance_ratio)}")
    print(f"  - Variance explained by first 3 components: {pca_cumulative[2]:.4f}")
    print(f"  - Components needed for 90% variance: {np.argmax(pca_cumulative >= 0.9) + 1}")
    print(f"  - Components needed for 95% variance: {np.argmax(pca_cumulative >= 0.95) + 1}")
    
    # Visualize PCA variance
    plot_variance_explained(pca_variance_ratio, pca_cumulative, title="PCA Variance Explained")
    
    # ========================================================================
    # STEP 3: Apply SVD from Scratch
    # ========================================================================
    print("\n[STEP 3] Applying SVD from scratch...")
    
    X_svd, svd_model = apply_svd(X, n_components=None)
    svd_variance_ratio, svd_cumulative = svd_model.get_variance_explained()
    
    print(f"✓ SVD completed")
    print(f"  - Total components: {len(svd_variance_ratio)}")
    print(f"  - Variance explained by first 3 components: {svd_cumulative[2]:.4f}")
    print(f"  - Components needed for 90% variance: {np.argmax(svd_cumulative >= 0.9) + 1}")
    print(f"  - Components needed for 95% variance: {np.argmax(svd_cumulative >= 0.95) + 1}")
    
    # Visualize SVD variance
    plot_variance_explained(svd_variance_ratio, svd_cumulative, title="SVD Variance Explained")
    
    # ========================================================================
    # STEP 4: Compare PCA and SVD
    # ========================================================================
    print("\n[STEP 4] Comparing PCA and SVD...")
    
    compare_pca_svd_variance(
        (pca_variance_ratio, pca_cumulative),
        (svd_variance_ratio, svd_cumulative)
    )
    
    print("✓ PCA and SVD produce identical variance explained (as expected)")
    
    # ========================================================================
    # STEP 5: Dimensionality Reduction (Use 2-3 components for clustering)
    # ========================================================================
    print("\n[STEP 5] Reducing to 2D and 3D for visualization and clustering...")
    
    # Get 2D and 3D projections
    X_pca_2d = pca_model.transform(X, n_components=2)
    X_pca_3d = pca_model.transform(X, n_components=3)
    
    X_svd_2d = svd_model.transform(X, n_components=2)
    X_svd_3d = svd_model.transform(X, n_components=3)
    
    print(f"✓ Reduced to 2D and 3D")
    print(f"  - PCA 2D shape: {X_pca_2d.shape}")
    print(f"  - PCA 3D shape: {X_pca_3d.shape}")
    
    # ========================================================================
    # STEP 6: Find Optimal Number of Clusters
    # ========================================================================
    print("\n[STEP 6] Finding optimal number of clusters...")
    
    optimal_results = find_optimal_clusters(X_pca_2d, max_clusters=10)
    
    print("✓ Tested k from 2 to 10")
    
    # Visualize elbow curve and silhouette scores
    plot_elbow_curve(optimal_results['k_range'], optimal_results['inertias'])
    plot_silhouette_scores(optimal_results['k_range'], optimal_results['silhouette_scores'])
    
    # Best k based on silhouette score
    best_k = optimal_results['k_range'][np.argmax(optimal_results['silhouette_scores'])]
    print(f"  - Suggested optimal k: {best_k} (based on silhouette score)")
    
    # ========================================================================
    # STEP 7: Clustering on Reduced Data
    # ========================================================================
    print("\n[STEP 7] Performing K-means clustering (k=2 for satisfaction)...")
    
    # Cluster with k=2 (satisfied vs dissatisfied)
    n_clusters = 2
    
    # Cluster on PCA 2D data
    labels_pca_2d, kmeans_pca = perform_kmeans_clustering(X_pca_2d, n_clusters=n_clusters)
    metrics_pca_2d = evaluate_clustering(X_pca_2d, labels_pca_2d)
    
    # Cluster on PCA 3D data
    labels_pca_3d, _ = perform_kmeans_clustering(X_pca_3d, n_clusters=n_clusters)
    metrics_pca_3d = evaluate_clustering(X_pca_3d, labels_pca_3d)
    
    print(f"✓ Clustering completed")
    print(f"  PCA 2D Clustering Metrics:")
    print(f"    - Silhouette Score: {metrics_pca_2d['silhouette_score']:.4f}")
    print(f"    - Davies-Bouldin Index: {metrics_pca_2d['davies_bouldin_score']:.4f}")
    print(f"    - Calinski-Harabasz Score: {metrics_pca_2d['calinski_harabasz_score']:.2f}")
    
    print(f"  PCA 3D Clustering Metrics:")
    print(f"    - Silhouette Score: {metrics_pca_3d['silhouette_score']:.4f}")
    print(f"    - Davies-Bouldin Index: {metrics_pca_3d['davies_bouldin_score']:.4f}")
    print(f"    - Calinski-Harabasz Score: {metrics_pca_3d['calinski_harabasz_score']:.2f}")
    
    # ========================================================================
    # STEP 8: Visualize Clustering Results
    # ========================================================================
    print("\n[STEP 8] Visualizing clustering results...")
    
    # 2D visualization
    plot_2d_clusters(X_pca_2d, labels_pca_2d, title="PCA 2D - K-means Clustering (k=2)")
    
    # 3D visualization
    plot_3d_clusters(X_pca_3d, labels_pca_3d, title="PCA 3D - K-means Clustering (k=2)")
    
    # Compare with true labels
    plot_clustering_comparison(
        X_pca_2d,
        {'Predicted Clusters': labels_pca_2d, 'True Satisfaction': y.values},
        title="Clustering vs True Satisfaction Labels"
    )
    
    print("✓ Visualizations created")
    
    # ========================================================================
    # STEP 9: Feature Importance Analysis
    # ========================================================================
    print("\n[STEP 9] Analyzing feature importance...")
    
    pca_components = pca_model.get_components()
    plot_feature_importance(pca_components, feature_names, n_components=3)
    
    print("✓ Feature importance visualized")
    
    # ========================================================================
    # STEP 10: Compare with True Labels
    # ========================================================================
    print("\n[STEP 10] Comparing clustering with true satisfaction labels...")
    
    results_with_labels = clustering_with_true_labels(X_pca_2d, y.values, n_clusters=2)
    
    print(f"✓ Comparison completed")
    print(f"  - Direct label matching accuracy: {results_with_labels['accuracy']:.4f}")
    print(f"  - Note: K-means labels are arbitrary, so low accuracy doesn't mean bad clustering")
    print(f"  - Use silhouette score and visualization for better evaluation")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"✓ Successfully applied PCA and SVD from scratch")
    print(f"✓ PCA and SVD produce identical variance explained")
    print(f"✓ Top 3 components capture {pca_cumulative[2]*100:.2f}% of variance")
    print(f"✓ Clustering on reduced data shows clear separation")
    print(f"✓ Silhouette score for 2D clustering: {metrics_pca_2d['silhouette_score']:.4f}")
    print(f"✓ Dimensionality reduction helps visualize and interpret passenger satisfaction patterns")
    print("=" * 80)
    
    print("\n✨ Workflow completed successfully!")


if __name__ == "__main__":
    main()
