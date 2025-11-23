"""
Principal Component Analysis (PCA) implementation from scratch using NumPy.
"""

import numpy as np
from utils.matrix_operations import (
    compute_covariance_matrix,
    compute_eigenvalues_eigenvectors,
    project_data,
    compute_variance_explained
)


class PCA:
    """
    Principal Component Analysis (PCA) implementation from scratch.
    
    This implementation uses eigenvalue decomposition of the covariance matrix
    to find principal components without relying on scikit-learn.
    """
    
    def __init__(self, n_components=None):
        """
        Initialize PCA.
        
        Args:
            n_components (int, optional): Number of components to keep.
                                          If None, keep all components.
        """
        self.n_components = n_components
        self.components_ = None
        self.eigenvalues_ = None
        self.variance_explained_ratio_ = None
        self.cumulative_variance_ = None
        self.mean_ = None
        
    def fit(self, X):
        """
        Fit PCA on the data by computing principal components.
        
        Args:
            X (np.ndarray): Data matrix (n_samples, n_features). Should be normalized.
        
        Returns:
            self: Fitted PCA object.
        """
        # Store mean for centering (though data should already be normalized)
        self.mean_ = np.mean(X, axis=0)
        
        # Center the data
        X_centered = X - self.mean_
        
        # Compute covariance matrix
        covariance_matrix = compute_covariance_matrix(X_centered)
        
        # Compute eigenvalues and eigenvectors
        eigenvalues, eigenvectors = compute_eigenvalues_eigenvectors(covariance_matrix)
        
        # Store eigenvalues
        self.eigenvalues_ = eigenvalues
        
        # Principal components are eigenvectors
        self.components_ = eigenvectors
        
        # Compute variance explained
        self.variance_explained_ratio_, self.cumulative_variance_ = compute_variance_explained(eigenvalues)
        
        return self
    
    def transform(self, X, n_components=None):
        """
        Transform data by projecting onto principal components.
        
        Args:
            X (np.ndarray): Data matrix (n_samples, n_features).
            n_components (int, optional): Number of components to use for projection.
                                          If None, use self.n_components.
        
        Returns:
            np.ndarray: Projected data (n_samples, n_components).
        """
        if self.components_ is None:
            raise ValueError("PCA must be fitted before transform.")
        
        # Center the data
        X_centered = X - self.mean_
        
        # Determine number of components
        if n_components is None:
            n_components = self.n_components
        
        # Project data onto principal components
        X_transformed = project_data(X_centered, self.components_, n_components)
        
        return X_transformed
    
    def fit_transform(self, X, n_components=None):
        """
        Fit PCA and transform data in one step.
        
        Args:
            X (np.ndarray): Data matrix (n_samples, n_features).
            n_components (int, optional): Number of components to use.
        
        Returns:
            np.ndarray: Projected data (n_samples, n_components).
        """
        self.fit(X)
        return self.transform(X, n_components)
    
    def get_variance_explained(self):
        """
        Get variance explained by each component.
        
        Returns:
            np.ndarray: Variance explained ratio.
            np.ndarray: Cumulative variance explained.
        """
        if self.variance_explained_ratio_ is None:
            raise ValueError("PCA must be fitted first.")
        
        return self.variance_explained_ratio_, self.cumulative_variance_
    
    def get_components(self, n_components=None):
        """
        Get principal components.
        
        Args:
            n_components (int, optional): Number of components to return.
        
        Returns:
            np.ndarray: Principal components (eigenvectors).
        """
        if self.components_ is None:
            raise ValueError("PCA must be fitted first.")
        
        if n_components is None:
            return self.components_
        else:
            return self.components_[:, :n_components]


def apply_pca(X, n_components=None):
    """
    Apply PCA on data and return transformed data and PCA object.
    
    Args:
        X (np.ndarray): Normalized data matrix (n_samples, n_features).
        n_components (int, optional): Number of components to keep.
    
    Returns:
        np.ndarray: Transformed data.
        PCA: Fitted PCA object.
    """
    pca = PCA(n_components=n_components)
    X_transformed = pca.fit_transform(X)
    
    return X_transformed, pca
