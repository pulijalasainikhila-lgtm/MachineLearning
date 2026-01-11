import sys
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class MLEngine:
    def __init__(self, file_path, config):
        self.file_path = file_path
        self.config = config
        self.df = None
        self.X = None
        self.y = None
        self.X_pca = None
        self.pca = None
        self.n_components = None
        self.pca_info = None
        self.results = {}
        
    def load_data(self):
        """Load CSV dataset"""
        try:
            self.df = pd.read_csv(self.file_path)
            if len(self.df) == 0:
                raise ValueError("Dataset is empty")
            if len(self.df.columns) < 2:
                raise ValueError("Dataset must have at least 2 columns (features + target)")
            return True
        except Exception as e:
            print(json.dumps({"error": f"Failed to load data: {str(e)}"}))
            return False
    
    def preprocess_data(self):
        """Preprocess the dataset"""
        try:
            # Assume last column is target
            self.X = self.df.iloc[:, :-1].copy()
            self.y = self.df.iloc[:, -1].copy()
            
            # Handle categorical features
            for col in self.X.columns:
                if self.X[col].dtype == 'object':
                    le = LabelEncoder()
                    self.X[col] = le.fit_transform(self.X[col].astype(str))
            
            # Encode target if categorical
            if self.y.dtype == 'object':
                le = LabelEncoder()
                self.y = le.fit_transform(self.y.astype(str))
            
            # Handle missing values - fill with mean for numeric columns
            for col in self.X.columns:
                if self.X[col].dtype in ['float64', 'int64']:
                    self.X[col] = self.X[col].fillna(self.X[col].mean())
                else:
                    self.X[col] = self.X[col].fillna(0)
            
            # Scale features
            scaler = StandardScaler()
            self.X = pd.DataFrame(scaler.fit_transform(self.X), columns=self.X.columns)
            
            return True
        except Exception as e:
            print(json.dumps({"error": f"Preprocessing failed: {str(e)}"}))
            return False
    
    def apply_pca(self, variance_threshold=0.95):
        """Apply PCA for dimensionality reduction"""
        try:
            n_features = self.X.shape[1]
            
            # If features are already few, skip PCA
            if n_features <= 3:
                self.X_pca = self.X.copy()
                self.n_components = n_features
                return True
            
            # Apply PCA
            self.pca = PCA(n_components=variance_threshold, random_state=42)
            X_pca_array = self.pca.fit_transform(self.X)
            
            self.n_components = X_pca_array.shape[1]
            
            # Create DataFrame with PCA components
            pca_columns = [f'PC{i+1}' for i in range(self.n_components)]
            self.X_pca = pd.DataFrame(X_pca_array, columns=pca_columns, index=self.X.index)
            
            # Store PCA info for later inclusion in results
            self.pca_info = {
                "original_features": n_features,
                "pca_components": self.n_components,
                "variance_explained": float(sum(self.pca.explained_variance_ratio_))
            }
            
            return True
        except Exception as e:
            print(json.dumps({"error": f"PCA failed: {str(e)}"}))
            return False
    
    def add_noise_rows(self, X, y, noise_config):
        """Add noisy rows to the dataset"""
        try:
            num_noise_rows = noise_config.get('num_rows', 0)
            noise_type = noise_config.get('type', 'gaussian')
            noise_level = noise_config.get('level', 0.5)
            
            if num_noise_rows == 0:
                return X, y
            
            # Ensure we don't add more rows than original data
            num_noise_rows = min(num_noise_rows, len(X))
            
            # Randomly select rows to duplicate and add noise to
            noise_indices = np.random.choice(len(X), size=num_noise_rows, replace=True)
            X_noise = X.iloc[noise_indices].copy()
            y_noise = y.iloc[noise_indices].copy()
            
            # Add noise based on type
            X_noise_array = X_noise.values
            
            if noise_type == 'gaussian':
                # Add Gaussian noise
                noise = np.random.normal(0, noise_level, X_noise_array.shape)
                X_noise_array = X_noise_array + noise
                
            elif noise_type == 'uniform':
                # Add uniform noise
                noise = np.random.uniform(-noise_level, noise_level, X_noise_array.shape)
                X_noise_array = X_noise_array + noise
                
            elif noise_type == 'salt_pepper':
                # Add salt and pepper noise
                mask = np.random.random(X_noise_array.shape) < noise_level
                X_min = np.min(X_noise_array)
                X_max = np.max(X_noise_array)
                replacement_values = np.random.choice([X_min, X_max], size=mask.sum())
                X_noise_array[mask] = replacement_values
            
            # Convert back to DataFrame
            X_noise = pd.DataFrame(X_noise_array, columns=X_noise.columns)
            
            # Concatenate original and noisy data
            X_combined = pd.concat([X, X_noise], ignore_index=True)
            y_combined = pd.concat([y, y_noise], ignore_index=True)
            
            # Shuffle the combined dataset
            shuffle_indices = np.random.permutation(len(X_combined))
            X_combined = X_combined.iloc[shuffle_indices].reset_index(drop=True)
            y_combined = y_combined.iloc[shuffle_indices].reset_index(drop=True)
            
            return X_combined, y_combined
            
        except Exception as e:
            print(json.dumps({"error": f"Noise row addition failed: {str(e)}"}))
            return X, y
    
    def parse_subset(self, subset_str, total_size):
        """Parse subset string like '0-500' into indices"""
        if subset_str == 'all' or not subset_str:
            return list(range(total_size))
        
        try:
            start, end = map(int, subset_str.split('-'))
            start = max(0, start)
            end = min(end, total_size)
            if start >= end:
                return list(range(total_size))
            return list(range(start, end))
        except:
            return list(range(total_size))
    
    def train_model(self, algo_name, X_train, y_train, X_test, y_test):
        """Train a specific algorithm"""
        try:
            models = {
                'knn': KNeighborsClassifier(n_neighbors=min(5, len(X_train))),
                'svm': SVC(kernel='rbf', random_state=42),
                'dt': DecisionTreeClassifier(random_state=42),
                'ensemble': RandomForestClassifier(n_estimators=100, random_state=42)
            }
            
            model = models[algo_name]
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            
            # Metrics
            metrics = {
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
                'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
                'f1_score': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
            }
            
            return metrics
        except Exception as e:
            print(json.dumps({"error": f"Training {algo_name} failed: {str(e)}"}))
            return None
    
    def run_training(self):
        """Main training pipeline"""
        if not self.load_data():
            return
        
        if not self.preprocess_data():
            return
        
        # Apply PCA for dimensionality reduction
        if not self.apply_pca():
            return
        
        # Prepare clean dataset (with PCA applied)
        X_clean = self.X_pca.copy()
        y_clean = self.y.copy()
        
        # Prepare noisy dataset (add noise rows if configured)
        X_noisy = X_clean.copy()
        y_noisy = y_clean.copy()
        
        if self.config.get('noise'):
            X_noisy, y_noisy = self.add_noise_rows(X_clean, y_clean, self.config['noise'])
        
        # Train each selected algorithm
        for algo_name, algo_config in self.config['algorithms'].items():
            try:
                # Get subset indices for clean data
                subset_indices = self.parse_subset(algo_config.get('subset', 'all'), len(X_clean))
                
                if len(subset_indices) < 10:
                    print(json.dumps({"error": f"Subset for {algo_name} too small (minimum 10 samples)"}))
                    continue
                
                # Get data subset for clean data
                X_subset_clean = X_clean.iloc[subset_indices]
                y_subset_clean = y_clean.iloc[subset_indices]
                
                # For noisy data, use corresponding subset if no noise rows added, else use all
                if len(X_noisy) == len(X_clean):
                    X_subset_noisy = X_noisy.iloc[subset_indices]
                    y_subset_noisy = y_noisy.iloc[subset_indices]
                else:
                    # If noise rows were added, use all noisy data
                    X_subset_noisy = X_noisy
                    y_subset_noisy = y_noisy
                
                # Check if we have enough samples
                if len(X_subset_clean) < 10:
                    print(json.dumps({"error": f"Not enough samples for {algo_name} after subsetting"}))
                    continue
                
                # Split clean data
                test_size = min(0.2, max(0.1, 5/len(X_subset_clean)))
                
                X_train_clean, X_test_clean, y_train_clean, y_test_clean = train_test_split(
                    X_subset_clean, y_subset_clean, test_size=test_size, random_state=42, stratify=y_subset_clean
                )
                
                # Split noisy data
                if len(X_subset_noisy) >= 10:
                    test_size_noisy = min(0.2, max(0.1, 5/len(X_subset_noisy)))
                    X_train_noisy, X_test_noisy, y_train_noisy, y_test_noisy = train_test_split(
                        X_subset_noisy, y_subset_noisy, test_size=test_size_noisy, random_state=42, stratify=y_subset_noisy
                    )
                else:
                    X_train_noisy, X_test_noisy = X_subset_noisy, X_subset_noisy
                    y_train_noisy, y_test_noisy = y_subset_noisy, y_subset_noisy
                
                # Train on clean data
                metrics_clean = self.train_model(algo_name, X_train_clean, y_train_clean, X_test_clean, y_test_clean)
                if metrics_clean is None:
                    continue
                
                # Train on noisy data
                metrics_noisy = self.train_model(algo_name, X_train_noisy, y_train_noisy, X_test_noisy, y_test_noisy)
                if metrics_noisy is None:
                    continue
                
                self.results[algo_name] = {
                    'clean': metrics_clean,
                    'noisy': metrics_noisy,
                    'subset_size': len(subset_indices),
                    'noisy_total_size': len(X_subset_noisy)
                }
            except Exception as e:
                print(json.dumps({"error": f"Failed to process {algo_name}: {str(e)}"}))
                continue
        
        if not self.results:
            print(json.dumps({"error": "No models were successfully trained"}))
            return
        
        # Determine best model
        best_model = max(self.results.items(), 
                        key=lambda x: x[1]['clean']['accuracy'])[0]
        
        output = {
            'success': True,
            'models': {k: v['clean'] for k, v in self.results.items()},
            'models_noisy': {k: v['noisy'] for k, v in self.results.items()},
            'best_model': best_model,
            'dataset_info': {
                'total_samples': len(self.df),
                'original_features': len(self.X.columns),
                'pca_components': self.n_components,
                'classes': len(np.unique(self.y)),
                'noise_rows_added': len(X_noisy) - len(X_clean) if self.config.get('noise') else 0
            }
        }
        
        # Add PCA info if available
        if self.pca_info:
            output['pca_info'] = self.pca_info
        
        print(json.dumps(output))

if __name__ == '__main__':
    try:
        if len(sys.argv) < 3:
            print(json.dumps({"error": "Missing arguments"}))
            sys.exit(1)
        
        file_path = sys.argv[1]
        config = json.loads(sys.argv[2])
        
        engine = MLEngine(file_path, config)
        engine.run_training()
    except Exception as e:
        print(json.dumps({"error": f"Fatal error: {str(e)}"}))
        sys.exit(1)