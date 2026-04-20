import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ydata_profiling import ProfileReport
from streamlit.components.v1 import html

st.set_page_config(page_title="EDA + ML App", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better styling
st.markdown("""
<style>
    /* Main styling */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #f0f2f6;
        border-radius: 8px;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #1f77b4;
        font-weight: 600;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        transform: translateY(-2px);
    }
    
    /* Info boxes */
    .stInfo {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        border-radius: 8px;
    }
    
    .stSuccess {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        border-radius: 8px;
    }
    
    .stWarning {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        border-radius: 8px;
    }
    
    .stError {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


def load_dataset(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if uploaded_file.name.lower().endswith(".json"):
        try:
            return pd.read_json(uploaded_file)
        except ValueError:
            uploaded_file.seek(0)
            return pd.read_json(uploaded_file, lines=True)
    raise ValueError("Unsupported file type")


def encode_dataframe(df, existing_encoders=None):
    df_copy = df.copy()
    encoders = {} if existing_encoders is None else existing_encoders.copy()

    for col in df_copy.select_dtypes(include=["object", "category", "bool"]).columns:
        if existing_encoders and col in existing_encoders:
            le = existing_encoders[col]
        else:
            le = LabelEncoder()
            le.fit(df_copy[col].astype(str))
        df_copy[col] = le.transform(df_copy[col].astype(str))
        encoders[col] = le

    return df_copy, encoders


def kmeans_custom(X, n_clusters, max_iter=100, tol=1e-4, random_state=None):
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(random_state)
    if X.shape[0] < n_clusters:
        raise ValueError("Number of clusters must be less than or equal to number of samples.")
    initial_idx = rng.choice(X.shape[0], size=n_clusters, replace=False)
    centroids = X[initial_idx]
    labels = np.zeros(X.shape[0], dtype=int)

    for _ in range(max_iter):
        distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(distances, axis=1)

        new_centroids = np.array(
            [X[new_labels == i].mean(axis=0) if np.any(new_labels == i) else centroids[i] for i in range(n_clusters)]
        )

        if np.array_equal(new_labels, labels) and np.linalg.norm(new_centroids - centroids) < tol:
            break
        labels = new_labels
        centroids = new_centroids

    return labels, centroids


st.title("📊 EDA + Preprocessing + ML App")
st.markdown("---")
st.markdown("**Comprehensive Data Analysis & Machine Learning Pipeline**")

# Add sidebar info
with st.sidebar:
    st.markdown("### ℹ️ About This App")
    st.info("""
    This app provides:
    - **Overview**: Dataset preview & statistics
    - **Preprocessing**: Data cleaning & encoding
    - **Analysis**: Univariate & bivariate analysis
    - **ML**: Supervised & unsupervised learning
    - **Report**: Auto-generated profiling report
    - **Download**: Export processed data
    """)
    
    st.markdown("---")
    st.markdown("### 🎯 Model Selection Guide")
    with st.expander("When to use each model?", expanded=False):
        st.markdown("""
        **Classification (predict categories):**
        - 🟢 **Logistic Regression**: Fast, simple, good baseline
        - 🟢 **KNN**: Works well with small datasets
        - 🟡 **Decision Tree**: Interpretable, prone to overfitting
        - 🟡 **Random Forest**: Powerful, handles complex patterns
        - 🔴 **SVM**: Slow on large data, great for small-medium datasets
        
        **Regression (predict numbers):**
        - 🟢 **Linear**: Fast baseline for simple relationships
        - 🟡 **KNN**: No training needed, slow predictions
        - 🟡 **Decision Tree**: Non-linear patterns, interpretable
        - 🟡 **Random Forest**: Most versatile, usually best choice
        - 🔴 **SVR**: Best for non-linear, may need tuning
        
        **💡 TIP**: Use "Compare All Models" to find best one!
        """)
    
    st.markdown("---")
    st.markdown("### 📊 Metric Interpretation")
    with st.expander("What do the metrics mean?", expanded=False):
        st.markdown("""
        **Classification Metrics:**
        - **Accuracy**: % correct predictions (0-100%)
        - **Precision**: Of predicted positive, how many correct
        - **Recall**: Of actual positive, how many found
        - **F1-Score**: Balance between precision & recall
        
        **Regression Metrics:**
        - **MAE**: Average error in same units as target
        - **RMSE**: Penalizes large errors more
        - **R²**: 0-1 scale, how much variance explained
        
        **Rule of Thumb:**
        - > 0.85: Excellent
        - 0.70-0.85: Good
        - 0.50-0.70: Fair
        - < 0.50: Poor
        """)

# ===============================
# Upload
# ===============================
file = st.file_uploader("Upload CSV or JSON", type=["csv", "json"])

if file is not None:
    if "uploaded_file_name" not in st.session_state or st.session_state.uploaded_file_name != file.name:
        try:
            st.session_state.df = load_dataset(file)
        except Exception as exc:
            st.error(f"Unable to load file: {exc}")
            st.stop()
        st.session_state.uploaded_file_name = file.name
        st.session_state.ml_model = None
        st.session_state.ml_feature_encoders = {}
        st.session_state.ml_target_encoder = None
        st.session_state.last_metrics = {}

    df = st.session_state.df

    tabs = st.tabs(["Overview", "Preprocessing", "Analysis", "Machine Learning", "Report", "Download"])

    with tabs[0]:
        st.header("📌 Dataset Overview")
        
        # Display key metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Rows", f"{df.shape[0]:,}")
        with col2:
            st.metric("📋 Total Columns", f"{df.shape[1]}")
        with col3:
            st.metric("🔢 Numeric", len(df.select_dtypes(include=['number']).columns))
        with col4:
            st.metric("🔤 Categorical", len(df.select_dtypes(include=['object', 'category']).columns))
        
        st.markdown("---")
        
        # Data preview
        st.subheader("📋 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Column info
        st.subheader("📑 Column Information")
        col_info = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.values,
            "Missing": df.isnull().sum().values,
            "Missing %": (df.isnull().sum() / len(df) * 100).round(2).values,
            "Unique": df.nunique().values
        })
        st.dataframe(col_info, use_container_width=True)
        
        st.markdown("---")
        st.subheader("🏥 Data Quality Assessment")
        
        # Calculate quality metrics
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        completeness = (1 - missing_cells/total_cells) * 100 if total_cells > 0 else 100
        duplicate_rows = df.duplicated().sum()
        numeric_cols_count = len(df.select_dtypes(include=['number']).columns)
        categorical_cols_count = len(df.select_dtypes(include=['object', 'category']).columns)
        
        col_quality1, col_quality2, col_quality3, col_quality4 = st.columns(4)
        with col_quality1:
            st.metric("🟢 Completeness", f"{completeness:.1f}%", help="% of non-missing values")
        with col_quality2:
            st.metric("⚠️ Duplicates", f"{duplicate_rows}", help="Number of duplicate rows")
        with col_quality3:
            st.metric("🔢 Numeric", f"{numeric_cols_count}", help="Number of numeric columns")
        with col_quality4:
            st.metric("🔤 Categorical", f"{categorical_cols_count}", help="Number of categorical columns")
        
        # Data quality recommendation
        if completeness >= 95:
            st.success("✅ Excellent data quality - Ready to use")
        elif completeness >= 80:
            st.warning("⚠️ Good data quality - Minor cleaning needed")
        else:
            st.error("❌ Poor data quality - Significant cleaning required")

    with tabs[1]:
        st.header("⚙️ Data Preprocessing")
        st.markdown("---")

        col_prep1, col_prep2, col_prep3 = st.columns(3)
        
        with col_prep1:
            with st.expander("🗑️ Drop Columns", expanded=False):
                drop_cols = st.multiselect("Select columns to drop", df.columns)
                if st.button("Apply Drop", key="drop_columns"):
                    st.session_state.df = df.drop(columns=drop_cols)
                    st.success(f"✅ {len(drop_cols)} column(s) dropped successfully!")
                    st.rerun()

        with col_prep2:
            with st.expander("🔢 Fill Missing Values", expanded=False):
                if st.button("Fill Missing Values", key="fill_missing"):
                    df = st.session_state.df
                    for col in df.columns:
                        if df[col].dtype == "object":
                            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
                        else:
                            df[col] = df[col].fillna(df[col].mean())
                    st.session_state.df = df
                    st.success("✅ Missing values handled successfully!")
                    st.rerun()

        with col_prep3:
            with st.expander("🔤 Encode Categorical", expanded=False):
                if st.button("Encode Categorical Columns", key="encode_categorical"):
                    df = st.session_state.df
                    cat_count = 0
                    for col in df.select_dtypes(include=["object", "category", "bool"]).columns:
                        le = LabelEncoder()
                        df[col] = le.fit_transform(df[col].astype(str))
                        cat_count += 1
                    st.session_state.df = df
                    st.success(f"✅ {cat_count} categorical column(s) encoded successfully!")
                    st.rerun()
        
        st.markdown("---")
        st.subheader("📊 Missing Values Overview")
        
        missing_data = pd.DataFrame({
            "Column": df.columns,
            "Missing Count": df.isnull().sum().values,
            "Missing %": (df.isnull().sum() / len(df) * 100).round(2).values,
        })
        
        missing_data = missing_data[missing_data["Missing Count"] > 0].sort_values("Missing %", ascending=False)
        
        if missing_data.empty:
            st.info("✅ No missing values found in the dataset!")
        else:
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor('#f5f7fa')
            ax.barh(missing_data["Column"], missing_data["Missing %"], color="#ff6b6b")
            ax.set_xlabel("Missing Percentage (%)", fontweight='bold')
            ax.set_title("Missing Values Distribution", fontweight='bold', fontsize=12)
            st.pyplot(fig)

    with tabs[2]:
        st.header("📊 Exploratory Data Analysis")
        
        analysis_type = st.radio("📈 Choose analysis type", ["Univariate", "Bivariate"], horizontal=True)

        if analysis_type == "Univariate":
            st.markdown("---")
            numeric_cols = df.select_dtypes(include=["number"]).columns
            if numeric_cols.empty:
                st.warning("❌ No numeric columns available.")
            else:
                col = st.selectbox("📊 Select column", numeric_cols)
                chart_type = st.radio("Chart type", ["Histogram", "Boxplot", "Distribution"], horizontal=True)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                fig.patch.set_facecolor('#f5f7fa')
                ax.set_facecolor('#ffffff')
                
                if chart_type == "Histogram":
                    sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#667eea", bins=30)
                    ax.set_title(f"Distribution of {col}", fontsize=14, fontweight='bold')
                elif chart_type == "Boxplot":
                    sns.boxplot(y=df[col].dropna(), ax=ax, color="#667eea")
                    ax.set_title(f"Boxplot of {col}", fontsize=14, fontweight='bold')
                else:
                    sns.kdeplot(data=df, x=col, ax=ax, color="#667eea", fill=True)
                    ax.set_title(f"Density Plot of {col}", fontsize=14, fontweight='bold')
                
                st.pyplot(fig)
                
                # Show statistics
                st.subheader("📊 Statistics")
                stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
                with stats_col1:
                    st.metric("Mean", f"{df[col].mean():.2f}")
                with stats_col2:
                    st.metric("Median", f"{df[col].median():.2f}")
                with stats_col3:
                    st.metric("Std Dev", f"{df[col].std():.2f}")
                with stats_col4:
                    st.metric("Missing", f"{df[col].isnull().sum()}")

        else:
            st.markdown("---")
            if "Survived" in df.columns:
                option = st.selectbox(
                    "📊 Select relationship",
                    ["Pclass vs Survived", "Sex vs Survived", "Age vs Survived", "Fare vs Survived"],
                )
                fig, ax = plt.subplots(figsize=(10, 6))
                fig.patch.set_facecolor('#f5f7fa')
                ax.set_facecolor('#ffffff')
                
                if option == "Pclass vs Survived":
                    sns.countplot(x="Pclass", hue="Survived", data=df, ax=ax, palette="Set2")
                elif option == "Sex vs Survived":
                    sns.countplot(x="Sex", hue="Survived", data=df, ax=ax, palette="Set2")
                elif option == "Age vs Survived":
                    sns.boxplot(x="Survived", y="Age", data=df, ax=ax, palette="Set2")
                else:
                    sns.boxplot(x="Survived", y="Fare", data=df, ax=ax, palette="Set2")
                
                ax.set_title(option, fontsize=14, fontweight='bold')
                st.pyplot(fig)
            else:
                st.info("ℹ️ Survived column not found for bivariate examples.")

        st.markdown("---")
        with st.expander("🔥 Correlation Heatmap", expanded=False):
            num_df = df.select_dtypes(include=["number"])
            if not num_df.empty:
                fig, ax = plt.subplots(figsize=(10, 8))
                fig.patch.set_facecolor('#f5f7fa')
                sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm", ax=ax, fmt='.2f', square=True)
                ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight='bold')
                st.pyplot(fig)
            else:
                st.warning("❌ No numeric columns available for the heatmap.")

    with tabs[3]:
        st.header("🤖 Machine Learning")
        st.markdown("---")
        
        task_choice = st.radio(
            "🎯 Choose ML Task",
            ["Supervised Learning", "Unsupervised Learning"],
            horizontal=True
        )

        if task_choice == "Unsupervised Learning":
            st.info("🔹 KMeans Clustering - Groups data into k clusters without labeled target data.")
            st.markdown("---")
            
            numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
            if not numeric_cols:
                st.warning("❌ No numeric columns available for clustering.")
            else:
                cluster_features = st.multiselect(
                    "📊 Select features for clustering",
                    numeric_cols,
                    default=numeric_cols[:2] if len(numeric_cols) >= 2 else numeric_cols,
                )
                
                col_param1, col_param2 = st.columns(2)
                with col_param1:
                    n_clusters = st.slider("Number of clusters (k)", 2, min(10, len(df)), 3)
                with col_param2:
                    max_iter = st.number_input("Maximum iterations", min_value=10, max_value=500, value=100, step=10)
                
                if st.button("🚀 Run KMeans Clustering", key="run_kmeans_main"):
                    with st.spinner("⏳ Running KMeans Clustering..."):
                        X_cluster = df[cluster_features].dropna()
                        if X_cluster.empty:
                            st.warning("❌ Selected features have no valid rows after dropping missing values.")
                        else:
                            X_scaled = StandardScaler().fit_transform(X_cluster)
                            
                            labels, centroids = kmeans_custom(
                                X_scaled,
                                n_clusters=n_clusters,
                                max_iter=max_iter,
                                random_state=42,
                            )
                            
                            cluster_df = X_cluster.copy()
                            cluster_df["cluster"] = labels

                            st.success("✅ KMeans Clustering completed!")
                            st.markdown("---")
                            
                            # Cluster statistics
                            col_cluster1, col_cluster2 = st.columns(2)
                            with col_cluster1:
                                st.subheader("📊 Cluster Assignment")
                                st.dataframe(cluster_df.head(10), use_container_width=True)
                            
                            with col_cluster2:
                                st.subheader("📈 Cluster Distribution")
                                cluster_counts = pd.Series(labels).value_counts().sort_index()
                                st.bar_chart(cluster_counts)

                            st.markdown("---")

                            if len(cluster_features) >= 2:
                                st.subheader("🎨 KMeans Cluster Visualization")
                                fig, ax = plt.subplots(figsize=(10, 6))
                                fig.patch.set_facecolor('#f5f7fa')
                                ax.set_facecolor('#ffffff')
                                
                                sns.scatterplot(
                                    data=cluster_df,
                                    x=cluster_features[0],
                                    y=cluster_features[1],
                                    hue="cluster",
                                    palette="Set2",
                                    s=100,
                                    ax=ax,
                                )
                                ax.set_title(f"{cluster_features[0]} vs {cluster_features[1]}", fontweight='bold', fontsize=12)
                                st.pyplot(fig)
                            else:
                                st.info("ℹ️ Select at least two numeric features for a scatter plot visualization.")

                            if len(cluster_features) > 2:
                                st.markdown("---")
                                st.subheader("🔬 PCA Projection of Clusters")
                                pca_vis = PCA(n_components=2)
                                projected = pca_vis.fit_transform(X_scaled)
                                viz_df = pd.DataFrame(projected, columns=["PC1", "PC2"])
                                viz_df["cluster"] = labels
                                
                                fig, ax = plt.subplots(figsize=(10, 6))
                                fig.patch.set_facecolor('#f5f7fa')
                                ax.set_facecolor('#ffffff')
                                
                                sns.scatterplot(
                                    data=viz_df,
                                    x="PC1",
                                    y="PC2",
                                    hue="cluster",
                                    palette="Set2",
                                    s=100,
                                    ax=ax,
                                )
                                ax.set_title("Cluster Projection using PCA", fontweight='bold', fontsize=12)
                                st.pyplot(fig)
        else:
            target_col = st.selectbox(
                "Select target column",
                df.columns,
                index=list(df.columns).index("Survived") if "Survived" in df.columns else 0,
            )

            X = df.drop(target_col, axis=1)
            y = df[target_col]
            categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
            target_is_categorical = y.dtype == "object" or y.dtype.name == "category" or y.dtype == "bool"

            with st.expander("Model settings", expanded=True):
                auto_encode = st.checkbox("Auto encode categorical data for modeling", value=True)
                is_classification_target = target_is_categorical or (
                    y.nunique() <= 10
                    and y.dtype in ["int64", "int32", "int16", "int8", "uint8"]
                )
                if is_classification_target:
                    model_choice = st.selectbox(
                        "Select model",
                        ["Logistic Regression", "KNN (K-Nearest Neighbors)", "Decision Tree", "Random Forest", "SVM (Support Vector Machine)"],
                    )
                    st.info("Detected task type: Classification")
                else:
                    model_choice = st.selectbox(
                        "Select model",
                        ["Linear Regression", "KNN Regression", "Decision Tree Regressor", "Random Forest Regressor", "SVR (Support Vector Regression)"],
                    )
                    st.info("Detected task type: Regression")

                st.markdown(f"**Selected model:** {model_choice}")
                st.markdown("Use the controls below to set model hyperparameters for the selected model.")

                test_size = st.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
                use_pca = st.checkbox("Use PCA", value=False)
                if use_pca:
                    max_components = max(1, min(10, X.shape[1]))
                    pca_components = st.slider(
                        "PCA components",
                        1,
                        max_components,
                        min(3, max_components),
                    )
                    st.write("PCA is applied after scaling and before the model.")
                else:
                    pca_components = None

                if is_classification_target:
                    if model_choice == "Logistic Regression":
                        lr_C = st.number_input("Regularization (C)", min_value=0.01, max_value=10.0, value=1.0, step=0.1)
                        st.caption("Lower values = stronger regularization")
                    elif model_choice == "KNN (K-Nearest Neighbors)":
                        knn_k = st.slider("Number of neighbors (k)", 3, 20, 5)
                        st.caption("Odd numbers work better for binary classification")
                    elif model_choice == "Decision Tree":
                        dt_max_depth = st.slider("Max depth", 1, 20, 5)
                        dt_min_samples = st.slider("Min samples per leaf", 1, 10, 2)
                    elif model_choice == "Random Forest":
                        rf_estimators = st.slider("Number of trees", 50, 300, 100, step=10)
                        rf_max_depth = st.slider("Max depth per tree", 1, 20, 10)
                    elif model_choice == "SVM (Support Vector Machine)":
                        svm_C = st.number_input("Regularization (C)", min_value=0.01, max_value=10.0, value=1.0, step=0.1)
                        svm_kernel = st.selectbox("Kernel", ["linear", "rbf", "poly"])
                else:
                    if model_choice == "Linear Regression":
                        st.write("Linear Regression uses no hyperparameters.")
                    elif model_choice == "KNN Regression":
                        knn_k = st.slider("Number of neighbors (k)", 3, 20, 5)
                    elif model_choice == "Decision Tree Regressor":
                        dt_max_depth = st.slider("Max depth", 1, 20, 5)
                        dt_min_samples = st.slider("Min samples per leaf", 1, 10, 2)
                    elif model_choice == "Random Forest Regressor":
                        rf_estimators = st.slider("Number of trees", 50, 300, 100, step=10)
                        rf_max_depth = st.slider("Max depth per tree", 1, 20, 10)
                    elif model_choice == "SVR (Support Vector Regression)":
                        svm_C = st.number_input("Regularization (C)", min_value=0.01, max_value=10.0, value=1.0, step=0.1)
                        svm_kernel = st.selectbox("Kernel", ["linear", "rbf", "poly"])

                can_train = True
                if categorical_cols and not auto_encode:
                    st.warning("⚠ There are categorical features in X. Enable auto encoding or encode them first.")
                    can_train = False
                if target_is_categorical and not auto_encode:
                    st.warning("⚠ The target column is categorical. Enable auto encoding to train a model.")
                    can_train = False

                if can_train:
                    X_model = X.copy()
                    y_model = y.copy()
                    feature_encoders = {}
                    target_encoder = None
                    is_classification_target = target_is_categorical or (
                        y_model.nunique() <= 10
                        and y_model.dtype in ["int64", "int32", "int16", "int8", "uint8"]
                    )

                    if auto_encode:
                        X_model, feature_encoders = encode_dataframe(X_model)
                        if target_is_categorical:
                            y_model_df, target_encoders = encode_dataframe(
                                pd.DataFrame({target_col: y_model})
                            )
                            y_model = y_model_df[target_col]
                            target_encoder = target_encoders[target_col]

                    if st.button("Train Model", key="train_model"):
                        if y_model.isna().any():
                            non_null_idx = y_model.dropna().index
                            X_model = X_model.loc[non_null_idx]
                            y_model = y_model.loc[non_null_idx]

                        # Check if there's enough data
                        if len(y_model) < 2:
                            st.error("Not enough samples in the target column. Need at least 2 samples.")
                            st.stop()

                        X_train, X_test, y_train, y_test = train_test_split(
                            X_model, y_model, test_size=test_size, random_state=42
                        )

                        # For classification, ensure we have at least 2 classes in training data
                        if is_classification_target:
                            if y_train.nunique() < 2:
                                st.error(
                                    f"⚠ Classification requires at least 2 classes in training data. "
                                    f"Target column '{target_col}' has only {y_train.nunique()} class(es). "
                                    f"Try selecting a different target column or adjusting the test split size."
                                )
                                st.stop()

                        if is_classification_target:
                            if model_choice == "Logistic Regression":
                                base_model = LogisticRegression(C=lr_C, max_iter=1000, random_state=42)
                            elif model_choice == "KNN (K-Nearest Neighbors)":
                                base_model = KNeighborsClassifier(n_neighbors=knn_k)
                            elif model_choice == "Decision Tree":
                                base_model = DecisionTreeClassifier(max_depth=dt_max_depth, min_samples_leaf=dt_min_samples, random_state=42)
                            elif model_choice == "Random Forest":
                                base_model = RandomForestClassifier(
                                    n_estimators=rf_estimators,
                                    max_depth=rf_max_depth,
                                    random_state=42,
                                )
                            elif model_choice == "SVM (Support Vector Machine)":
                                base_model = SVC(C=svm_C, kernel=svm_kernel, probability=True, random_state=42)
                        else:
                            if model_choice == "Linear Regression":
                                base_model = LinearRegression()
                            elif model_choice == "KNN Regression":
                                base_model = KNeighborsRegressor(n_neighbors=knn_k)
                            elif model_choice == "Decision Tree Regressor":
                                base_model = DecisionTreeRegressor(max_depth=dt_max_depth, min_samples_leaf=dt_min_samples, random_state=42)
                            elif model_choice == "Random Forest Regressor":
                                base_model = RandomForestRegressor(
                                    n_estimators=rf_estimators,
                                    max_depth=rf_max_depth,
                                    random_state=42,
                                )
                            elif model_choice == "SVR (Support Vector Regression)":
                                base_model = SVR(C=svm_C, kernel=svm_kernel)

                        steps = [("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]
                        if use_pca:
                            steps.append(("pca", PCA(n_components=pca_components)))
                        steps.append(("model", base_model))

                        model = Pipeline(steps)
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)

                        st.session_state.ml_model = model
                        st.session_state.ml_features = list(X.columns)
                        st.session_state.ml_feature_encoders = feature_encoders
                        st.session_state.ml_target = target_col
                        st.session_state.ml_target_encoder = target_encoder
                        st.session_state.ml_is_classification = is_classification_target
                        st.session_state.ml_is_regression = not st.session_state.ml_is_classification
                        st.session_state.last_metrics = {
                            "y_test": y_test,
                            "y_pred": y_pred,
                            "use_pca": use_pca,
                        }
                        st.success("✅ Model trained successfully!")
                    
                    # Add Compare All Models Option
                    if st.button("🏆 Compare All Models (Auto-Select Best)", key="compare_all_models"):
                        with st.spinner("⏳ Training and comparing all models... This may take a moment"):
                            if y_model.isna().any():
                                non_null_idx = y_model.dropna().index
                                X_model_comp = X_model.loc[non_null_idx]
                                y_model_comp = y_model.loc[non_null_idx]
                            else:
                                X_model_comp = X_model.copy()
                                y_model_comp = y_model.copy()
                            
                            X_train, X_test, y_train, y_test = train_test_split(
                                X_model_comp, y_model_comp, test_size=test_size, random_state=42
                            )
                            
                            models_to_test = {}
                            if is_classification_target:
                                models_to_test = {
                                    "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
                                    "KNN": KNeighborsClassifier(n_neighbors=5),
                                    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
                                    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
                                    "SVM": SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
                                }
                            else:
                                models_to_test = {
                                    "Linear Regression": LinearRegression(),
                                    "KNN": KNeighborsRegressor(n_neighbors=5),
                                    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
                                    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
                                    "SVR": SVR(C=1.0, kernel="rbf"),
                                }
                            
                            results = {}
                            for model_name, model_obj in models_to_test.items():
                                steps = [("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]
                                if use_pca:
                                    steps.append(("pca", PCA(n_components=pca_components)))
                                steps.append(("model", model_obj))
                                
                                pipeline = Pipeline(steps)
                                pipeline.fit(X_train, y_train)
                                y_pred = pipeline.predict(X_test)
                                
                                if is_classification_target:
                                    acc = accuracy_score(y_test, y_pred)
                                    results[model_name] = {"Accuracy": acc}
                                else:
                                    mae = mean_absolute_error(y_test, y_pred)
                                    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
                                    r2 = r2_score(y_test, y_pred)
                                    results[model_name] = {"MAE": mae, "RMSE": rmse, "R²": r2}
                            
                            st.markdown("---")
                            st.subheader("📊 Model Comparison Results")
                            
                            # Display results as a table
                            results_df = pd.DataFrame(results).T
                            st.dataframe(results_df.style.highlight_max(axis=0, color='gold'), use_container_width=True)
                            
                            # Find and display best model
                            if is_classification_target:
                                best_model = max(results.items(), key=lambda x: x[1]["Accuracy"])
                                st.success(f"🏆 **Best Model: {best_model[0]}** with Accuracy: {best_model[1]['Accuracy']:.4f}")
                            else:
                                best_model = max(results.items(), key=lambda x: x[1]["R²"])
                                st.success(f"🏆 **Best Model: {best_model[0]}** with R²: {best_model[1]['R²']:.4f}")
                            
                            # Visualization of results
                            fig, ax = plt.subplots(figsize=(10, 6))
                            fig.patch.set_facecolor('#f5f7fa')
                            ax.set_facecolor('#ffffff')
                            
                            if is_classification_target:
                                metric_col = "Accuracy"
                            else:
                                metric_col = "R²"
                            
                            metric_values = [results[model][metric_col] for model in results.keys()]
                            colors = ["gold" if model == best_model[0] else "#667eea" for model in results.keys()]
                            ax.barh(list(results.keys()), metric_values, color=colors)
                            ax.set_xlabel(metric_col, fontweight='bold')
                            ax.set_title(f"Model Comparison - {metric_col}", fontweight='bold', fontsize=12)
                            st.pyplot(fig)
                            
                            st.markdown("---")
                            st.subheader("📖 How to Interpret Results:")
                            if is_classification_target:
                                st.info("""
                                **Accuracy**: Percentage of correct predictions
                                - > 0.90 = Excellent
                                - 0.70-0.90 = Good
                                - 0.50-0.70 = Fair
                                - < 0.50 = Poor (consider different model/features)
                                """)
                            else:
                                st.info("""
                                **R² Score**: How well model fits data (0 to 1)
                                - R² > 0.80 = Excellent fit
                                - R² 0.60-0.80 = Good fit
                                - R² 0.40-0.60 = Moderate fit
                                - R² < 0.40 = Poor fit
                                
                                **Lower MAE/RMSE is better** - they measure prediction error
                                """)
                            
                            # Recommendation
                            st.markdown("---")
                            st.subheader("💡 Recommendation:")
                            if is_classification_target:
                                best_acc = best_model[1]["Accuracy"]
                                if best_acc > 0.80:
                                    st.success(f"✅ {best_model[0]} is ready for production with {best_acc:.1%} accuracy!")
                                elif best_acc > 0.70:
                                    st.warning(f"⚠️ {best_model[0]} is decent ({best_acc:.1%}), but consider tuning hyperparameters")
                                else:
                                    st.error(f"❌ All models underperforming. Try different features or more data")
                            else:
                                best_r2 = best_model[1]["R²"]
                                if best_r2 > 0.80:
                                    st.success(f"✅ {best_model[0]} is excellent with R² = {best_r2:.4f}!")
                                elif best_r2 > 0.60:
                                    st.warning(f"⚠️ {best_model[0]} is decent with R² = {best_r2:.4f}, room for improvement")
                                else:
                                    st.error(f"❌ Model performance is poor. Consider feature engineering")

        if st.session_state.get("ml_model") is not None:
            st.markdown("---")
            with st.expander("📊 Evaluation Metrics", expanded=True):
                y_test = st.session_state.last_metrics["y_test"]
                y_pred = st.session_state.last_metrics["y_pred"]
                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                rmse = math.sqrt(mse)
                r2 = r2_score(y_test, y_pred)

                if st.session_state.ml_is_classification:
                    acc = accuracy_score(y_test, y_pred)
                    report = classification_report(y_test, y_pred, output_dict=True)
                    cm = confusion_matrix(y_test, y_pred)
                    
                    # Metrics in columns
                    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                    with metric_col1:
                        st.metric("✅ Accuracy", f"{acc:.4f}", delta="Higher is better", delta_color="normal")
                    with metric_col2:
                        st.metric("📉 MAE", f"{mae:.4f}", delta="Lower is better", delta_color="inverse")
                    with metric_col3:
                        st.metric("📉 RMSE", f"{rmse:.4f}", delta="Lower is better", delta_color="inverse")
                    with metric_col4:
                        st.metric("📈 R² Score", f"{r2:.4f}", delta="Higher is better", delta_color="normal")
                    
                    st.markdown("---")
                    
                    col_chart1, col_chart2 = st.columns(2)
                    
                    with col_chart1:
                        st.subheader("Confusion Matrix")
                        fig, ax = plt.subplots(figsize=(8, 6))
                        fig.patch.set_facecolor('#f5f7fa')
                        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=True)
                        ax.set_xlabel("Predicted", fontweight='bold')
                        ax.set_ylabel("Actual", fontweight='bold')
                        st.pyplot(fig)
                    
                    with col_chart2:
                        st.subheader("Classification Report")
                        report_df = pd.DataFrame(report).T
                        st.dataframe(report_df, use_container_width=True)
                else:
                    # Regression metrics
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    with metric_col1:
                        st.metric("📉 MAE", f"{mae:.4f}", help="Mean Absolute Error - average prediction error")
                    with metric_col2:
                        st.metric("📉 RMSE", f"{rmse:.4f}", help="Root Mean Squared Error - penalizes larger errors")
                    with metric_col3:
                        st.metric("📈 R² Score", f"{r2:.4f}", help="R-squared - proportion of variance explained (0-1)")
                    
                    st.markdown("---")
                    
                    # Model performance interpretation
                    if r2 < 0.3:
                        st.warning("⚠️ **Low R² Score**: Model has poor predictive power. Consider:")
                        st.write("• Selecting different features")
                        st.write("• Using a more complex model (Random Forest, Gradient Boosting)")
                        st.write("• Feature engineering or transformation")
                        st.write("• Collecting more data")
                    elif r2 < 0.7:
                        st.info("ℹ️ **Moderate R² Score**: Model shows decent predictive ability. May need refinement.")
                    else:
                        st.success("✅ **Good R² Score**: Model demonstrates strong predictive ability!")
                    
                    st.markdown("---")
                    
                    # Actual vs Predicted plot
                    st.subheader("📈 Actual vs Predicted")
                    fig, ax = plt.subplots(figsize=(10, 6))
                    fig.patch.set_facecolor('#f5f7fa')
                    ax.set_facecolor('#ffffff')
                    ax.scatter(y_test, y_pred, alpha=0.6, color="#667eea", s=50)
                    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                            color="red", lw=2, label="Perfect Prediction")
                    ax.set_xlabel("Actual Values", fontweight='bold')
                    ax.set_ylabel("Predicted Values", fontweight='bold')
                    ax.set_title("Actual vs Predicted - Regression Performance", fontweight='bold', fontsize=12)
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)

                # PCA visualization if used
                if st.session_state.last_metrics.get("use_pca"):
                    st.markdown("---")
                    pca_step = st.session_state.ml_model.named_steps.get("pca")
                    if pca_step is not None:
                        st.subheader("🔬 PCA Details")
                        
                        # Explained variance
                        fig, ax = plt.subplots(figsize=(10, 5))
                        fig.patch.set_facecolor('#f5f7fa')
                        ax.set_facecolor('#ffffff')
                        ax.bar(range(len(pca_step.explained_variance_ratio_)), 
                               pca_step.explained_variance_ratio_, color="#667eea", alpha=0.7)
                        ax.set_xlabel("Principal Component", fontweight='bold')
                        ax.set_ylabel("Explained Variance Ratio", fontweight='bold')
                        ax.set_title("PCA Explained Variance", fontweight='bold')
                        st.pyplot(fig)
                        
                        # Show statistics
                        col_pca1, col_pca2 = st.columns(2)
                        with col_pca1:
                            st.metric("Components", len(pca_step.explained_variance_ratio_))
                        with col_pca2:
                            st.metric("Total Variance", f"{sum(pca_step.explained_variance_ratio_):.2%}")
                    else:
                        st.write("PCA was not applied.")
                
                # Feature Importance for tree-based models
                st.markdown("---")
                model_obj = st.session_state.ml_model.named_steps.get("model")
                if hasattr(model_obj, 'feature_importances_'):
                    st.subheader("🎯 Feature Importance")
                    st.info("Shows which features most influence the model's predictions")
                    
                    feature_importance = pd.DataFrame({
                        "Feature": st.session_state.ml_features,
                        "Importance": model_obj.feature_importances_
                    }).sort_values("Importance", ascending=False)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    fig.patch.set_facecolor('#f5f7fa')
                    ax.set_facecolor('#ffffff')
                    ax.barh(feature_importance["Feature"], feature_importance["Importance"], color="#667eea")
                    ax.set_xlabel("Importance Score", fontweight='bold')
                    ax.set_title("Feature Importance", fontweight='bold', fontsize=12)
                    st.pyplot(fig)
                    
                    st.dataframe(feature_importance, use_container_width=True)

            with st.expander("🔮 Make Predictions", expanded=False):
                st.write("Enter values below to make predictions using the trained model:")
                st.markdown("---")
                
                # Create columns for input fields
                input_cols = st.columns(2)
                col_idx = 0
                prediction_values = []
                
                for col in st.session_state.ml_features:
                    with input_cols[col_idx % 2]:
                        if col in st.session_state.ml_feature_encoders:
                            options = df[col].astype(str).unique().tolist()
                            value = st.selectbox(f"🔤 {col}", options, key=f"pred_{col}")
                            encoded_value = st.session_state.ml_feature_encoders[col].transform([str(value)])[0]
                            prediction_values.append(encoded_value)
                        elif pd.api.types.is_numeric_dtype(df[col]):
                            value = st.number_input(
                                f"🔢 {col}",
                                float(df[col].min()),
                                float(df[col].max()),
                                float(df[col].mean()),
                                key=f"pred_{col}",
                            )
                            prediction_values.append(value)
                        else:
                            st.warning(f"⚠️ Skipping unsupported feature: {col}")
                    col_idx += 1

                st.markdown("---")
                
                col_pred1, col_pred2, col_pred3 = st.columns([1, 1, 1])
                with col_pred2:
                    if st.button("🎯 Make Prediction", key="predict_model"):
                        pred = st.session_state.ml_model.predict([prediction_values])[0]
                        if st.session_state.ml_is_classification and st.session_state.ml_target_encoder is not None:
                            pred_label = st.session_state.ml_target_encoder.inverse_transform([int(pred)])[0]
                            st.success(f"✅ **Predicted {st.session_state.ml_target}**: {pred_label}")
                        elif st.session_state.ml_is_classification:
                            st.success(f"✅ **Predicted {st.session_state.ml_target}**: {int(pred)}")
                        else:
                            st.success(f"✅ **Predicted {st.session_state.ml_target}**: {pred:.2f}")

    with tabs[4]:
        st.header("📄 Auto-Generated Report")
        st.markdown("---")
        st.info("📊 This generates a comprehensive profiling report of your dataset.")
        
        if st.button("🔄 Generate Report", key="generate_report"):
            with st.spinner("⏳ Generating report... This may take a moment"):
                profile = ProfileReport(df, explorative=True)
                html(profile.to_html(), height=1000, scrolling=True)

    with tabs[5]:
        st.header("⬇️ Download Results")
        st.markdown("---")
        
        col_down1, col_down2 = st.columns(2)
        
        with col_down1:
            st.subheader("📥 Processed Data")
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📊 Download as CSV",
                data=csv,
                file_name="cleaned_data.csv",
                mime="text/csv"
            )
        
        with col_down2:
            st.subheader("📋 Data Summary")
            st.info(f"""
            - **Rows**: {df.shape[0]:,}
            - **Columns**: {df.shape[1]}
            - **File Size**: ~{len(csv) / 1024:.1f} KB
            """)
        
        st.markdown("---")
        st.write("💡 Upload a new file or rerun the app to refresh data.")