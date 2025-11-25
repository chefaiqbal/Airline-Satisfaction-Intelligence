# ✈️ Airline Satisfaction Intelligence - Spectral Learning Project

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Matrix%20Math-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Spectral%20Learning-FF6F00?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Data Science](https://img.shields.io/badge/Data%20Science-Analysis-4B8BBE?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

> A deep dive into spectral learning techniques implementing PCA and SVD from scratch to uncover hidden patterns in airline passenger satisfaction data. Transform 22 complex features into actionable insights using pure mathematics and NumPy.

## 🎯 Project Highlights

- **🔬 Built from Scratch**: PCA and SVD implementations using only NumPy - no black boxes
- **📊 Real Dataset**: 129,487 airline passengers with 22 features
- **🎨 Rich Visualizations**: 9 comprehensive plots revealing customer insights
- **🧮 Pure Math**: Eigenvalue decomposition and matrix factorization from first principles
- **💡 Business Value**: Transform technical analysis into actionable business intelligence

## 🚀 What This Project Does

Transform complex airline passenger data into crystal-clear insights:
- **Dimensionality Reduction**: Compress 22 features into 2-3 principal components (39% variance)
- **Customer Segmentation**: Discover distinct passenger groups using K-means clustering
- **Pattern Discovery**: Identify key drivers of satisfaction through spectral analysis
- **Visual Intelligence**: Generate beautiful plots that tell the data story

## 🧠 Technical Implementation

### Core Algorithms

| Algorithm | Implementation | Purpose |
|-----------|---------------|---------|
| **PCA** | Eigenvalue decomposition of covariance matrix | Find maximum variance directions |
| **SVD** | Singular value decomposition | Matrix factorization for dimensionality reduction |
| **K-Means** | Clustering on reduced dimensions | Customer segmentation |
| **Metrics** | Silhouette, Davies-Bouldin, Calinski-Harabasz | Clustering quality evaluation |

### Mathematical Foundation

Our implementations use fundamental linear algebra:
- Covariance matrix computation: `C = (1/n) * X^T * X`
- Eigenvalue decomposition for PCA
- Singular value decomposition: `X = U * Σ * V^T`
- Data projection and transformation

---

## 🏗️ Architecture

### Project Structure

```
spectral-learning/
│
├── data/
│   └── airline_full.csv           # 129K passenger records
│
├── models/
│   ├── pca_model.py               # PCA from scratch (eigenvalue decomposition)
│   └── svd_model.py               # SVD from scratch (matrix factorization)
│
├── utils/
│   ├── data_loader.py             # Data preprocessing & normalization
│   ├── matrix_operations.py       # Reusable linear algebra functions
│   ├── clustering.py              # K-means & evaluation metrics
│   └── visualization.py           # All plotting functions
│
├── notebooks/
│   └── business_insights.ipynb    # Business stakeholder analysis
│
├── plots/                         # Generated visualizations (9 PNG files)
├── main.py                        # Complete workflow orchestration
└── requirements.txt               # Python dependencies
```

### Core Components

- **`models/pca_model.py`**: Eigenvalue decomposition, variance calculation, data transformation
- **`models/svd_model.py`**: Singular value decomposition, component extraction
- **`utils/matrix_operations.py`**: Covariance matrix, eigenvalues, projections (shared utilities)
- **`utils/data_loader.py`**: CSV loading, categorical encoding, z-score normalization
- **`utils/clustering.py`**: K-means clustering with silhouette/DB/CH metrics
- **`utils/visualization.py`**: 9 plotting functions for comprehensive analysis

---

## 📊 Dataset Deep Dive

**Airline Passenger Satisfaction**

| Metric | Value |
|--------|-------|
| **Total Samples** | 129,487 passengers |
| **Features** | 22 (demographics, flight info, service ratings, delays) |
| **Target** | Binary satisfaction (satisfied / neutral or dissatisfied) |
| **Categorical Features** | Gender, Customer Type, Type of Travel, Class |
| **Service Ratings** | 14 features rated 0-5 (wifi, food, seat comfort, etc.) |
| **Continuous Features** | Age, Flight Distance, Departure/Arrival Delays |

**Data Processing Pipeline:**
1. **Categorical Encoding**: Text → Numbers (e.g., Male=1, Female=0)
2. **Z-Score Normalization**: All features scaled to mean=0, std=1
3. **Missing Value Handling**: Removed incomplete records
4. **No Feature Engineering**: Pure transformation, no synthetic features

---

## 🛠️ Installation

### Prerequisites

- **Python**: 3.8 or higher
- **pip**: Package manager

### Quick Start

```bash
# Navigate to project
cd spectral-learning

# Install dependencies
pip install -r requirements.txt

# Run complete analysis
python main.py
```

### Dependencies

```
numpy==1.26.0          # Core matrix operations
pandas==2.1.1          # Data manipulation
matplotlib==3.8.0      # Visualization
seaborn==0.13.0        # Statistical plots
scikit-learn==1.3.1    # K-means only (NOT used for PCA/SVD)
```

---

## 🎮 Usage

### Complete Workflow

Execute the main pipeline to run all 10 analysis steps:

```bash
python main.py
```

**What happens:**
1. ✅ Load 129K passenger records from CSV
2. ✅ Encode 4 categorical features to numerical
3. ✅ Normalize all 22 features (z-score)
4. ✅ Apply PCA from scratch (eigenvalue decomposition)
5. ✅ Apply SVD from scratch (matrix factorization)
6. ✅ Generate variance explained plots
7. ✅ Compare PCA vs SVD (validation)
8. ✅ Reduce to 2D/3D for visualization
9. ✅ Cluster passengers using K-means (optimal k=2)
10. ✅ Save 9 visualizations to `plots/` directory

**Output**: Console summary + 9 PNG files in `plots/` folder

### Individual Module Usage

```python
# Example 1: Load and preprocess
from utils.data_loader import load_and_preprocess
X, y, feature_names, encoding_map, norm_params = load_and_preprocess('data/airline_full.csv')
print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")

# Example 2: Apply PCA
from models.pca_model import PCA
pca = PCA(n_components=3)
X_reduced = pca.fit_transform(X)
variance_ratio = pca.get_variance_explained()
print(f"3 components explain {sum(variance_ratio):.2%} variance")

# Example 3: Cluster in reduced space
from utils.clustering import perform_kmeans_clustering, evaluate_clustering
labels, kmeans = perform_kmeans_clustering(X_reduced, n_clusters=2)
metrics = evaluate_clustering(X_reduced, labels)
print(f"Silhouette Score: {metrics['silhouette']:.4f}")

# Example 4: Visualize
from utils.visualization import plot_2d_clusters
plot_2d_clusters(X_reduced[:, :2], labels, title="Customer Segments")
```

---

## 📈 Results & Insights

### Performance Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Top 3 Components Variance** | 39.43% | 3 features capture ~40% of data patterns |
| **90% Variance Threshold** | 14 components | Need 14 features for comprehensive coverage |
| **Silhouette Score** | 0.3888 | Moderate cluster separation (good for real data) |
| **Davies-Bouldin Index** | 1.0076 | Low score = well-separated clusters |
| **Calinski-Harabasz Score** | 103,969 | High score = distinct, compact clusters |
| **Optimal Clusters** | 2 | Two main passenger segments identified |

### Key Discoveries

🔍 **Dimensionality Reduction Success**
- Reduced 22 features → 3 principal components for visualization
- Retained critical patterns while eliminating noise
- Both PCA and SVD produce identical variance results (validates implementation)

🎯 **Customer Segmentation**
- Identified 2 distinct passenger groups with clear separation
- Clustering metrics indicate meaningful, actionable segments
- Visual analysis confirms patterns align with satisfaction levels

💡 **Feature Importance**
- Service quality features (wifi, comfort, entertainment) dominate PC1
- Flight characteristics (distance, delays, class) contribute to PC2
- Demographic factors show in later components
- Clear business priorities emerge from mathematical analysis

### Visualizations Gallery

All plots automatically saved to `plots/` directory:

| Plot | Insights |
|------|----------|
| **`pca_variance_explained.png`** | Individual and cumulative variance per component |
| **`svd_variance_explained.png`** | SVD variance comparison |
| **`pca_vs_svd_comparison.png`** | Mathematical equivalence validation |
| **`elbow_curve.png`** | Optimal k=2 clusters identified |
| **`silhouette_scores.png`** | Cluster quality across different k values |
| **`pca_2d_k_means_clustering.png`** | Customer segments in 2D space |
| **`pca_3d_k_means_clustering.png`** | 3D cluster visualization |
| **`clustering_vs_true_satisfaction_labels.png`** | Predicted vs actual satisfaction |
| **`feature_importance.png`** | Top contributing features per component |

---

## 🔬 Technical Deep Dive

### PCA Implementation

**Algorithm Steps:**
1. Center data (subtract mean)
2. Compute covariance matrix: `C = (1/n) * X^T * X`
3. Calculate eigenvalues and eigenvectors
4. Sort eigenvectors by eigenvalues (descending)
5. Project data: `X_new = X * eigenvectors`

**Key Functions:**
- `fit()`: Learns principal components from data
- `transform()`: Projects data onto components
- `fit_transform()`: Combined fit and transform
- `get_variance_explained()`: Returns variance ratios

### SVD Implementation

**Algorithm Steps:**
1. Center data (subtract mean)
2. Perform SVD: `X = U * Σ * V^T`
3. Extract right singular vectors (V) as components
4. Calculate variance from singular values: `σ²`
5. Project data using V matrix

**Mathematical Equivalence:**
- SVD's V matrix = PCA's eigenvectors
- Singular values squared = eigenvalues
- Both produce identical dimensionality reduction

### Matrix Operations Utilities

Reusable functions shared across PCA and SVD:
- `compute_covariance_matrix()`: Efficient covariance calculation
- `compute_eigenvalues()`: Eigenvalue decomposition
- `project_data()`: Matrix multiplication for projection
- `calculate_variance_explained()`: Variance ratio computation

### Clustering Evaluation Metrics

**Silhouette Score** (range: -1 to 1)
- Measures how similar points are to their own cluster vs. other clusters
- Higher = better separation
- 0.39 = moderate quality (typical for complex real-world data)

**Davies-Bouldin Index** (range: 0 to ∞)
- Average similarity ratio between clusters
- Lower = better separation
- 1.01 = good clustering quality

**Calinski-Harabasz Score** (range: 0 to ∞)
- Ratio of between-cluster to within-cluster variance
- Higher = better defined clusters
- 103,969 = very strong cluster definition

---

## 🛡️ Robustness & Best Practices

### Overfitting Prevention

Our implementation includes multiple safeguards against overfitting:

**1. Component Selection Based on Variance**
- Retain only components explaining significant variance (90-95% threshold)
- Discard low-variance components capturing noise
- Project uses: 3 components (visualization), 14 (comprehensive analysis)

**2. Natural Regularization**
- Dimensionality reduction from 22 → 3-5 features inherently regularizes
- Prevents learning spurious correlations in high-dimensional space
- Focuses on principal patterns rather than random noise

**3. Cross-Validation Compatible**
- PCA/SVD n_components parameter tunable via CV
- Balance information retention vs. model complexity
- Prevent overfitting (too many) or underfitting (too few)

**4. Elbow Method Guidance**
- Variance plots show optimal component count visually
- "Elbow point" indicates where additional components capture noise
- Data-driven decision making for hyperparameters

**5. Robust Normalization**
- Z-score standardization prevents scale-based bias
- All features contribute fairly to components
- Reduces sensitivity to outliers

### Error Handling

Comprehensive exception handling throughout:
- **Data Loading**: File existence checks, missing value detection
- **Matrix Operations**: Singular matrix checks, numerical stability
- **Visualization**: Directory creation, file write permissions
- **Clustering**: Empty cluster handling, convergence monitoring

### Code Quality

- **Modular Design**: Reusable functions across PCA/SVD
- **Type Hints**: Clear function signatures
- **Documentation**: Docstrings for all public methods
- **Separation of Concerns**: Data/Models/Utils/Visualization layers

---

## 🙏 Acknowledgments

- **Dataset**: Airline Passenger Satisfaction (Kaggle)
- **Inspiration**: Understanding the mathematics behind ML libraries
- **Goal**: Bridge theory and practice in unsupervised learning


---

## 📞 Contact

For questions about implementation details or conceptual explanations, refer to the comprehensive documentation in `LEARNING_GUIDE.md` and code comments.

**Happy Learning! 🚀📊✈️**
