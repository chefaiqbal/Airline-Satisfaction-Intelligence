# Spectral Learning Project - Airline Passenger Satisfaction

## Overview

This project demonstrates **spectral learning techniques** for dimensionality reduction and pattern discovery in high-dimensional data. Using the **Airline Passenger Satisfaction** dataset, we implement **Principal Component Analysis (PCA)** and **Singular Value Decomposition (SVD)** **from scratch** using only NumPy (without relying on scikit-learn or SciPy's built-in PCA/SVD functions).

The goal is to understand how these techniques work under the hood, reduce data complexity while retaining meaningful patterns, and apply clustering to discover customer segments.

---

## Business Context

As a data scientist at an airline company, you've been tasked with analyzing passenger satisfaction data. The dataset contains numerous features like flight distance, service ratings, delays, and demographics. Your mission is to:

- Simplify the complex dataset while keeping the most important information
- Identify key factors that drive passenger satisfaction
- Segment passengers into meaningful groups for targeted service improvements
- Communicate findings to business stakeholders in a clear, visual way

---

## Project Structure

```
spectral-learning/
│
├── data/
│   ├── train.csv                  # Training dataset
│   ├── test.csv                   # Test dataset
│   └── airline_full.csv           # Combined full dataset
│
├── models/
│   ├── __init__.py
│   ├── pca_model.py               # PCA implementation from scratch
│   └── svd_model.py               # SVD implementation from scratch
│
├── utils/
│   ├── __init__.py
│   ├── data_loader.py             # Data loading and preprocessing
│   ├── matrix_operations.py       # Matrix utility functions
│   ├── clustering.py              # K-means clustering and metrics
│   └── visualization.py           # Plotting and visualization functions
│
├── main.py                        # Main workflow script
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── project.md                     # Project requirements
```

---

## Key Features

### ✨ Implemented from Scratch
- **PCA**: Uses eigenvalue decomposition of the covariance matrix
- **SVD**: Uses singular value decomposition of the data matrix
- Both implementations use only NumPy for core operations

### 📊 Analysis Capabilities
- Variance explained analysis
- Dimensionality reduction (2D/3D projections)
- K-means clustering on reduced data
- Clustering quality metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz)
- Feature importance analysis

### 📈 Visualizations
- Variance explained (individual and cumulative)
- PCA vs SVD comparison
- 2D and 3D cluster visualizations
- Elbow curves for optimal k
- Feature importance heatmaps

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd /workspaces/playground2/spectral-learning
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify data files:**
   Ensure you have the combined dataset at `data/airline_full.csv`

---

## Usage

### Run the Complete Workflow

Execute the main script to run the entire analysis pipeline:

```bash
python main.py
```

This will:
1. Load and preprocess the airline passenger satisfaction data
2. Encode categorical features to numerical values
3. Normalize all features using z-score standardization
4. Apply PCA and SVD from scratch
5. Visualize variance explained by each method
6. Compare PCA and SVD results
7. Perform dimensionality reduction to 2D and 3D
8. Find optimal number of clusters using elbow method and silhouette scores
9. Apply K-means clustering
10. Evaluate clustering quality with multiple metrics
11. Generate and save all visualizations to `plots/` directory
12. Display comprehensive analysis summary

### Use Individual Components

You can also use individual modules in your own scripts:

```python
# Load and preprocess data
from utils.data_loader import load_and_preprocess
X, y, feature_names, encoding_map, norm_params = load_and_preprocess('data/airline_full.csv')

# Apply PCA
from models.pca_model import apply_pca
X_pca, pca_model = apply_pca(X, n_components=3)

# Apply SVD
from models.svd_model import apply_svd
X_svd, svd_model = apply_svd(X, n_components=3)

# Perform clustering
from utils.clustering import perform_kmeans_clustering, evaluate_clustering
labels, kmeans = perform_kmeans_clustering(X_pca, n_clusters=2)
metrics = evaluate_clustering(X_pca, labels)

# Visualize results
from utils.visualization import plot_2d_clusters
plot_2d_clusters(X_pca[:, :2], labels, title="Passenger Clusters")
```

---

## Dataset

**Airline Passenger Satisfaction Dataset**

- **Source**: Combined training and test datasets (`airline_full.csv`)
- **Samples**: 129,487 passengers
- **Features**: 22 features (mix of numerical and categorical)
- **Target**: Satisfaction (satisfied / neutral or dissatisfied)

**Key Features:**
- Demographics: Gender, Age, Customer Type
- Flight Info: Flight Distance, Class, Type of Travel
- Service Ratings: Inflight wifi, Food and drink, Seat comfort, etc. (0-5 scale)
- Delays: Departure and Arrival delays in minutes

**Data Preprocessing:**
- Categorical features are encoded to numerical values (e.g., Male=1, Female=0)
- All features are normalized using z-score standardization (mean=0, std=1)
- Missing values are removed
- No new features are added - only transformations for analysis

---

## Results & Insights

### Key Findings

1. **Dimensionality Reduction**
   - Top 3 principal components capture 39.43% of variance
   - 14 components needed to capture 90% of variance
   - Successfully reduced 22 features to 2-3 interpretable dimensions for visualization

2. **PCA vs SVD**
   - Both methods produce identical variance explained (validates correct implementation)
   - PCA works with covariance matrix, SVD works directly with data matrix
   - Mathematically equivalent when data is centered

3. **Clustering Performance**
   - K-means clustering identifies 2 optimal passenger segments
   - Silhouette score of 0.39 indicates moderate cluster separation
   - 2D/3D visualizations reveal distinct satisfaction patterns
   - Davies-Bouldin Index: 1.01 (lower is better)
   - Calinski-Harabasz Score: 103,969 (higher is better)

4. **Feature Importance**
   - Principal components reveal key drivers of passenger satisfaction
   - Service-related features (wifi, comfort, entertainment) dominate early components
   - Flight delays and travel type contribute to secondary components
   - Feature loadings show which aspects matter most for different satisfaction dimensions

### Visualizations Generated

All plots are automatically saved to the `plots/` directory:
- **Variance Explained**: Shows how much information each component captures
- **PCA vs SVD Comparison**: Validates both methods produce identical results
- **Elbow Curve**: Helps determine optimal number of customer segments
- **Silhouette Scores**: Quality metrics for clustering
- **2D/3D Cluster Plots**: Visual representation of passenger segments
- **Clustering Comparison**: Predicted groups vs actual satisfaction labels
- **Feature Importance**: Top contributing features for each principal component

---

## Technical Details

### PCA Implementation
- Computes covariance matrix: `C = (1/n) * X^T * X`
- Performs eigenvalue decomposition
- Sorts eigenvectors by eigenvalues (descending)
- Projects data onto principal components

### SVD Implementation
- Performs singular value decomposition: `X = U * Σ * V^T`
- Uses right singular vectors (V) as principal components
- Variance explained calculated from squared singular values
- Equivalent to PCA when data is centered

### Clustering Evaluation
- **Silhouette Score**: Measures cluster cohesion and separation (-1 to 1, higher is better)
- **Davies-Bouldin Index**: Average similarity ratio of clusters (lower is better)
- **Calinski-Harabasz Score**: Ratio of between-cluster to within-cluster variance (higher is better)

### Overfitting Prevention Strategies

Dimensionality reduction techniques like PCA and SVD inherently help prevent overfitting by:

1. **Component Selection Based on Variance**
   - Only retain components explaining significant variance (e.g., 90-95% threshold)
   - Discard low-variance components that may capture noise
   - In this project: 14 components for 90%, 17 for 95% (out of 22 total)

2. **Regularization Through Dimensionality Reduction**
   - Reducing from 22 to 3-5 features naturally regularizes the model
   - Prevents learning noise and spurious correlations in high-dimensional space
   - Focuses on principal patterns rather than random variations

3. **Cross-Validation Compatible**
   - PCA/SVD parameters (n_components) can be tuned via cross-validation
   - Optimal number of components balances information retention vs model complexity
   - Prevents using too many components (underfitting) or too few (information loss)

4. **Cumulative Variance Monitoring**
   - Track cumulative variance explained to avoid overfitting to noise
   - The "elbow" in variance plots indicates optimal component count
   - Components after the elbow often capture noise rather than signal

5. **Data Normalization**
   - Z-score normalization prevents features with large scales from dominating
   - Ensures all features contribute fairly to principal components
   - Reduces sensitivity to outliers that could lead to overfitting

**Implementation in This Project:**
- Variance explained analysis guides component selection
- Justification: 3 components (39% variance) for visualization, 14 (90%) for comprehensive analysis
- Normalized data prevents scale-based bias
- Clustering metrics validate that reduced dimensions preserve meaningful patterns

---

## Dependencies

```
numpy==1.26.0          # Matrix operations and linear algebra
pandas==2.1.1          # Data manipulation
matplotlib==3.8.0      # Visualization
seaborn==0.13.0        # Statistical plotting
scikit-learn==1.3.1    # K-means clustering only (not for PCA/SVD)
```

---

## Learning Outcomes

By completing this project, you will:

✅ Understand the mathematics behind PCA and SVD  
✅ Implement dimensionality reduction algorithms from scratch  
✅ Learn how to evaluate and visualize high-dimensional data  
✅ Apply clustering techniques to discover patterns  
✅ Communicate technical results to business stakeholders  
✅ Build modular, well-documented Python code  

---

## Future Enhancements

- Implement non-linear dimensionality reduction (t-SNE, UMAP)
- Add feature engineering for improved clustering
- Build interactive dashboards with Plotly or Streamlit
- Deploy as a web application for stakeholder exploration
- Experiment with other clustering algorithms (DBSCAN, Hierarchical)

---

## Author

**Data Science Project**  
Spectral Learning - Airline Passenger Satisfaction Analysis

---

## License

This project is for educational purposes.

---

## Acknowledgments

- **Dataset**: Airline Passenger Satisfaction (Kaggle)
- **Inspiration**: Understanding spectral methods in machine learning
- **Goal**: Bridge theory and practice in dimensionality reduction

---

## Contact & Support

For questions or issues, please refer to the project documentation or contact your instructor.

---

**Happy Learning! 🚀📊**
