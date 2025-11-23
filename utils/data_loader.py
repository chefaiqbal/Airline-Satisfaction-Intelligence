"""
Data loading and preprocessing utilities for Airline Passenger Satisfaction dataset.
"""

import pandas as pd
import numpy as np


def load_airline_data(filepath):
    """
    Load the airline passenger satisfaction dataset.
    
    Args:
        filepath (str): Path to the CSV file.
    
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    df = pd.read_csv(filepath)
    return df


def clean_data(df):
    """
    Clean the dataset by handling missing values and removing unnecessary columns.
    
    Args:
        df (pd.DataFrame): Raw dataset.
    
    Returns:
        pd.DataFrame: Cleaned dataset.
    """
    # Drop unnecessary columns like ID and unnamed index
    columns_to_drop = ['Unnamed: 0', 'id']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')
    
    # Handle missing values - drop rows with NaN
    df = df.dropna()
    
    return df


def encode_categorical(df):
    """
    Encode categorical variables to numerical values.
    
    Args:
        df (pd.DataFrame): Dataset with categorical features.
    
    Returns:
        pd.DataFrame: Dataset with encoded categorical features.
        dict: Mapping of original values to encoded values for reference.
    """
    encoding_map = {}
    
    # Encode Gender: Male=1, Female=0
    if 'Gender' in df.columns:
        df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
        encoding_map['Gender'] = {'Male': 1, 'Female': 0}
    
    # Encode Customer Type: Loyal Customer=1, disloyal Customer=0
    if 'Customer Type' in df.columns:
        df['Customer Type'] = df['Customer Type'].map({'Loyal Customer': 1, 'disloyal Customer': 0})
        encoding_map['Customer Type'] = {'Loyal Customer': 1, 'disloyal Customer': 0}
    
    # Encode Type of Travel: Business travel=1, Personal Travel=0
    if 'Type of Travel' in df.columns:
        df['Type of Travel'] = df['Type of Travel'].map({'Business travel': 1, 'Personal Travel': 0})
        encoding_map['Type of Travel'] = {'Business travel': 1, 'Personal Travel': 0}
    
    # Encode Class: Business=2, Eco Plus=1, Eco=0
    if 'Class' in df.columns:
        df['Class'] = df['Class'].map({'Business': 2, 'Eco Plus': 1, 'Eco': 0})
        encoding_map['Class'] = {'Business': 2, 'Eco Plus': 1, 'Eco': 0}
    
    # Encode satisfaction: satisfied=1, neutral or dissatisfied=0
    if 'satisfaction' in df.columns:
        df['satisfaction'] = df['satisfaction'].map({'satisfied': 1, 'neutral or dissatisfied': 0})
        encoding_map['satisfaction'] = {'satisfied': 1, 'neutral or dissatisfied': 0}
    
    return df, encoding_map


def prepare_feature_matrix(df, exclude_target=True):
    """
    Prepare the feature matrix for dimensionality reduction.
    
    Args:
        df (pd.DataFrame): Cleaned and encoded dataset.
        exclude_target (bool): Whether to exclude the target variable (satisfaction).
    
    Returns:
        np.ndarray: Feature matrix (X).
        pd.Series: Target variable (y) if exclude_target is True, else None.
        list: Feature names.
    """
    # Separate target variable if needed
    target = None
    if exclude_target and 'satisfaction' in df.columns:
        target = df['satisfaction']
        df = df.drop(columns=['satisfaction'])
    
    # Select only numerical features
    feature_matrix = df.select_dtypes(include=[np.number]).values
    feature_names = df.select_dtypes(include=[np.number]).columns.tolist()
    
    return feature_matrix, target, feature_names


def normalize_features(X):
    """
    Normalize features using standardization (z-score normalization).
    
    Args:
        X (np.ndarray): Feature matrix.
    
    Returns:
        np.ndarray: Normalized feature matrix.
        dict: Mean and std for each feature (for inverse transform if needed).
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    
    # Avoid division by zero
    std[std == 0] = 1
    
    X_normalized = (X - mean) / std
    
    normalization_params = {'mean': mean, 'std': std}
    
    return X_normalized, normalization_params


def load_and_preprocess(filepath, exclude_target=True):
    """
    Complete pipeline: load, clean, encode, and prepare data.
    
    Args:
        filepath (str): Path to the CSV file.
        exclude_target (bool): Whether to exclude the target variable.
    
    Returns:
        np.ndarray: Normalized feature matrix.
        pd.Series: Target variable (if exclude_target is True).
        list: Feature names.
        dict: Encoding map.
        dict: Normalization parameters.
    """
    # Load data
    df = load_airline_data(filepath)
    
    # Clean data
    df = clean_data(df)
    
    # Encode categorical variables
    df, encoding_map = encode_categorical(df)
    
    # Prepare feature matrix
    X, y, feature_names = prepare_feature_matrix(df, exclude_target)
    
    # Normalize features
    X_normalized, normalization_params = normalize_features(X)
    
    return X_normalized, y, feature_names, encoding_map, normalization_params
