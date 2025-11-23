"""
Matrix operations utilities for PCA and SVD implementations.
"""

import numpy as np


def compute_covariance_matrix(X):
    """
    Compute the covariance matrix of the data.
    
    Args:
        X (np.ndarray): Normalized feature matrix (n_samples, n_features).
    
    Returns:
        np.ndarray: Covariance matrix (n_features, n_features).
    """
    n_samples = X.shape[0]
    # Covariance matrix: (1/n) * X^T * X
    covariance_matrix = (1 / n_samples) * np.dot(X.T, X)
    return covariance_matrix


def compute_eigenvalues_eigenvectors(matrix):
    """
    Compute eigenvalues and eigenvectors of a matrix.
    
    Args:
        matrix (np.ndarray): Square matrix (typically covariance matrix).
    
    Returns:
        np.ndarray: Eigenvalues sorted in descending order.
        np.ndarray: Corresponding eigenvectors (column vectors).
    """
    # Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    
    # Sort eigenvalues and eigenvectors in descending order
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Ensure real values (in case of numerical errors)
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)
    
    return eigenvalues, eigenvectors


def project_data(X, components, n_components=None):
    """
    Project data onto principal components or singular vectors.
    
    Args:
        X (np.ndarray): Original data matrix (n_samples, n_features).
        components (np.ndarray): Principal components or singular vectors (n_features, n_components).
        n_components (int, optional): Number of components to use. If None, use all.
    
    Returns:
        np.ndarray: Projected data (n_samples, n_components).
    """
    if n_components is not None:
        components = components[:, :n_components]
    
    # Project data: X_projected = X * components
    X_projected = np.dot(X, components)
    
    return X_projected


def compute_variance_explained(eigenvalues):
    """
    Compute variance explained by each component and cumulative variance.
    
    Args:
        eigenvalues (np.ndarray): Eigenvalues from PCA or singular values squared from SVD.
    
    Returns:
        np.ndarray: Variance explained ratio for each component.
        np.ndarray: Cumulative variance explained.
    """
    total_variance = np.sum(eigenvalues)
    variance_explained_ratio = eigenvalues / total_variance
    cumulative_variance = np.cumsum(variance_explained_ratio)
    
    return variance_explained_ratio, cumulative_variance


def reconstruct_data(X_projected, components):
    """
    Reconstruct original data from projected data.
    
    Args:
        X_projected (np.ndarray): Projected data (n_samples, n_components).
        components (np.ndarray): Principal components or singular vectors (n_features, n_components).
    
    Returns:
        np.ndarray: Reconstructed data (n_samples, n_features).
    """
    # Reconstruct: X_reconstructed = X_projected * components^T
    X_reconstructed = np.dot(X_projected, components.T)
    
    return X_reconstructed


def compute_reconstruction_error(X_original, X_reconstructed):
    """
    Compute the reconstruction error (MSE) between original and reconstructed data.
    
    Args:
        X_original (np.ndarray): Original data matrix.
        X_reconstructed (np.ndarray): Reconstructed data matrix.
    
    Returns:
        float: Mean squared error.
    """
    mse = np.mean((X_original - X_reconstructed) ** 2)
    return mse
