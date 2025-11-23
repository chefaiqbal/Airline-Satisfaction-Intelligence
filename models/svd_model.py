"""
Singular Value Decomposition (SVD) implementation from scratch using NumPy.
"""

import numpy as np
from utils.matrix_operations import (
    project_data,
    compute_variance_explained
)


class SVD:
    """
    Singular Value Decomposition (SVD) implementation from scratch.
    
    This implementation uses NumPy's linear algebra functions to decompose
    the data matrix into U, Σ, and V^T without relying on scipy or scikit-learn.
    """
    
    def __init__(self, n_components=None):
        """
        Initialize SVD.
        
        Args:
            n_components (int, optional): Number of components to keep.
                                          If None, keep all components.
        """
        self.n_components = n_components
        self.U_ = None
        self.singular_values_ = None
        self.Vt_ = None
        self.variance_explained_ratio_ = None
        self.cumulative_variance_ = None
        self.mean_ = None
        
    def fit(self, X):
        """
        Fit SVD on the data by performing singular value decomposition.
        
        Args:
            X (np.ndarray): Data matrix (n_samples, n_features). Should be normalized.
        
        Returns:
            self: Fitted SVD object.
        """
        # Store mean for centering
        self.mean_ = np.mean(X, axis=0)
        
        # Center the data
        X_centered = X - self.mean_
        
        # Perform SVD using NumPy: X = U * Σ * V^T
        U, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)
        
        # Store results
        self.U_ = U
        self.singular_values_ = singular_values
        self.Vt_ = Vt
        
        # Compute variance explained (using squared singular values)
        # Variance is proportional to singular_values^2
        eigenvalues = singular_values ** 2 / (X.shape[0] - 1)
        self.variance_explained_ratio_, self.cumulative_variance_ = compute_variance_explained(eigenvalues)
        
        return self
    
    def transform(self, X, n_components=None):
        """
        Transform data by projecting onto right singular vectors.
        
        Args:
            X (np.ndarray): Data matrix (n_samples, n_features).
            n_components (int, optional): Number of components to use for projection.
                                          If None, use self.n_components.
        
        Returns:
            np.ndarray: Projected data (n_samples, n_components).
        """
        if self.Vt_ is None:
            raise ValueError("SVD must be fitted before transform.")
        
        # Center the data
        X_centered = X - self.mean_
        
        # Determine number of components
        if n_components is None:
            n_components = self.n_components
        
        # Project data onto right singular vectors (V)
        # V = Vt^T, so we use Vt.T
        V = self.Vt_.T
        X_transformed = project_data(X_centered, V, n_components)
        
        return X_transformed
    
    def fit_transform(self, X, n_components=None):
        """
        Fit SVD and transform data in one step.
        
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
            raise ValueError("SVD must be fitted first.")
        
        return self.variance_explained_ratio_, self.cumulative_variance_
    
    def get_components(self, n_components=None):
        """
        Get right singular vectors (V).
        
        Args:
            n_components (int, optional): Number of components to return.
        
        Returns:
            np.ndarray: Right singular vectors (V).
        """
        if self.Vt_ is None:
            raise ValueError("SVD must be fitted first.")
        
        V = self.Vt_.T
        
        if n_components is None:
            return V
        else:
            return V[:, :n_components]
    
    def get_singular_values(self):
        """
        Get singular values.
        
        Returns:
            np.ndarray: Singular values.
        """
        if self.singular_values_ is None:
            raise ValueError("SVD must be fitted first.")
        
        return self.singular_values_


def apply_svd(X, n_components=None):
    """
    Apply SVD on data and return transformed data and SVD object.
    
    Args:
        X (np.ndarray): Normalized data matrix (n_samples, n_features).
        n_components (int, optional): Number of components to keep.
    
    Returns:
        np.ndarray: Transformed data.
        SVD: Fitted SVD object.
    """
    svd = SVD(n_components=n_components)
    X_transformed = svd.fit_transform(X)
    
    return X_transformed, svd
