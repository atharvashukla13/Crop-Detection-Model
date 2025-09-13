import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class RobustCropPredictionModel:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.label_encoder = LabelEncoder()
        self.feature_columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        self.robust_results = {}
        
    def load_and_preprocess_data(self, file_path):
        """Load and preprocess the dataset"""
        print("Loading dataset...")
        self.df = pd.read_csv(file_path)
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Features: {self.feature_columns}")
        print(f"Target variable: label")
        print(f"Number of unique crops: {self.df['label'].nunique()}")
        
        # Check for missing values
        print(f"\nMissing values:\n{self.df.isnull().sum()}")
        
        # Encode labels
        self.df['label_encoded'] = self.label_encoder.fit_transform(self.df['label'])
        
        # Prepare features and target
        self.X = self.df[self.feature_columns]
        self.y = self.df['label_encoded']
        
        print(f"\nFeature matrix shape: {self.X.shape}")
        print(f"Target vector shape: {self.y.shape}")
        
        return self.X, self.y
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Testing set shape: {self.X_test.shape}")
    
    def train_with_multiple_random_states(self, model_class, model_name, n_iterations=10, **model_params):
        """Train model with multiple random states and average results"""
        print(f"\nTraining {model_name} with {n_iterations} different random states...")
        
        all_scores = []
        all_models = []
        all_predictions = []
        
        for i in range(n_iterations):
            # Use different random state for each iteration
            random_state = 42 + i * 10  # Vary random state
            
            # Create model with current random state
            if model_name == 'XGBoost':
                model = model_class(random_state=random_state, eval_metric='mlogloss', **model_params)
            elif model_name == 'LightGBM':
                model = model_class(random_state=random_state, verbose=-1, **model_params)
            else:
                model = model_class(random_state=random_state, **model_params)
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            
            # Calculate accuracy
            accuracy = accuracy_score(self.y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='accuracy')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            all_scores.append({
                'accuracy': accuracy,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'random_state': random_state
            })
            all_models.append(model)
            all_predictions.append(y_pred)
            
            print(f"  Iteration {i+1}: Accuracy={accuracy:.4f}, CV={cv_mean:.4f}±{cv_std:.4f}, RS={random_state}")
        
        # Calculate statistics
        accuracies = [score['accuracy'] for score in all_scores]
        cv_means = [score['cv_mean'] for score in all_scores]
        cv_stds = [score['cv_std'] for score in all_scores]
        
        stats = {
            'model_name': model_name,
            'models': all_models,
            'predictions': all_predictions,
            'accuracies': accuracies,
            'cv_means': cv_means,
            'cv_stds': cv_stds,
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_cv': np.mean(cv_means),
            'std_cv': np.std(cv_stds),
            'min_accuracy': np.min(accuracies),
            'max_accuracy': np.max(accuracies),
            'all_scores': all_scores
        }
        
        print(f"  {model_name} Summary:")
        print(f"    Mean Accuracy: {stats['mean_accuracy']:.4f} ± {stats['std_accuracy']:.4f}")
        print(f"    Mean CV Score: {stats['mean_cv']:.4f} ± {stats['std_cv']:.4f}")
        print(f"    Accuracy Range: {stats['min_accuracy']:.4f} - {stats['max_accuracy']:.4f}")
        
        return stats
    
    def train_robust_models(self, n_iterations=10):
        """Train all models with multiple random states"""
        print(f"\nTraining models with {n_iterations} different random states each...")
        print("=" * 70)
        
        # Define models with their parameters
        model_configs = {
            'Decision Tree': {
                'class': DecisionTreeClassifier,
                'params': {'max_depth': 10, 'min_samples_split': 5, 'min_samples_leaf': 2}
            },
            'Random Forest': {
                'class': RandomForestClassifier,
                'params': {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 5, 'min_samples_leaf': 1, 'n_jobs': -1}
            },
            'Extra Trees': {
                'class': ExtraTreesClassifier,
                'params': {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 5, 'min_samples_leaf': 1, 'n_jobs': -1}
            },
            'Gradient Boosting': {
                'class': GradientBoostingClassifier,
                'params': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1}
            },
            'XGBoost': {
                'class': xgb.XGBClassifier,
                'params': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1}
            },
            'LightGBM': {
                'class': lgb.LGBMClassifier,
                'params': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1}
            }
        }
        
        for model_name, config in model_configs.items():
            stats = self.train_with_multiple_random_states(
                config['class'], model_name, n_iterations, **config['params']
            )
            self.robust_results[model_name] = stats
    
    def select_best_robust_model(self):
        """Select the best model based on mean performance and stability"""
        print(f"\n" + "=" * 70)
        print("ROBUST MODEL SELECTION")
        print("=" * 70)
        
        # Calculate composite score (mean accuracy - std_accuracy for stability)
        model_scores = {}
        
        for model_name, stats in self.robust_results.items():
            # Composite score: mean accuracy - penalty for high variance
            stability_penalty = stats['std_accuracy'] * 0.5  # Penalize high variance
            composite_score = stats['mean_accuracy'] - stability_penalty
            
            model_scores[model_name] = {
                'composite_score': composite_score,
                'mean_accuracy': stats['mean_accuracy'],
                'std_accuracy': stats['std_accuracy'],
                'mean_cv': stats['mean_cv'],
                'std_cv': stats['std_cv']
            }
        
        # Sort by composite score
        sorted_models = sorted(model_scores.items(), key=lambda x: x[1]['composite_score'], reverse=True)
        
        print("Model Rankings (Composite Score = Mean Accuracy - Stability Penalty):")
        print("-" * 70)
        for i, (model_name, scores) in enumerate(sorted_models, 1):
            print(f"{i}. {model_name}:")
            print(f"   Composite Score: {scores['composite_score']:.4f}")
            print(f"   Mean Accuracy: {scores['mean_accuracy']:.4f} ± {scores['std_accuracy']:.4f}")
            print(f"   Mean CV: {scores['mean_cv']:.4f} ± {scores['std_cv']:.4f}")
            print()
        
        # Select best model
        best_model_name = sorted_models[0][0]
        best_stats = self.robust_results[best_model_name]
        
        # Use the model with median performance (most representative)
        median_idx = len(best_stats['models']) // 2
        self.best_model = best_stats['models'][median_idx]
        self.best_model_name = best_model_name
        
        print(f"Best Model: {best_model_name}")
        print(f"Selected model index: {median_idx} (median performance)")
        print(f"Best Model Accuracy: {best_stats['accuracies'][median_idx]:.4f}")
        
        return best_model_name, best_stats
    
    def compare_with_original(self, original_model_path, original_encoder_path):
        """Compare robust model with original single-state model"""
        print(f"\n" + "=" * 70)
        print("COMPARISON WITH ORIGINAL MODEL")
        print("=" * 70)
        
        # Load original model
        try:
            original_model = joblib.load(original_model_path)
            original_encoder = joblib.load(original_encoder_path)
            
            # Test original model
            original_pred = original_model.predict(self.X_test)
            original_acc = accuracy_score(self.y_test, original_pred)
            
            # Test robust model
            robust_pred = self.best_model.predict(self.X_test)
            robust_acc = accuracy_score(self.y_test, robust_pred)
            
            print(f"Original Model ({original_model_path}):")
            print(f"  Accuracy: {original_acc:.4f}")
            
            print(f"\nRobust Model ({self.best_model_name}):")
            print(f"  Mean Accuracy: {self.robust_results[self.best_model_name]['mean_accuracy']:.4f}")
            print(f"  Std Accuracy: {self.robust_results[self.best_model_name]['std_accuracy']:.4f}")
            print(f"  Selected Model Accuracy: {robust_acc:.4f}")
            
            # Calculate improvement
            improvement = robust_acc - original_acc
            print(f"\nImprovement: {improvement:.4f} ({improvement*100:.2f}%)")
            
            if improvement > 0:
                print("✅ Robust model performs better!")
            elif abs(improvement) < 0.001:
                print("≈ Similar performance")
            else:
                print("⚠️  Original model performs slightly better")
            
            return {
                'original_accuracy': original_acc,
                'robust_accuracy': robust_acc,
                'robust_mean': self.robust_results[self.best_model_name]['mean_accuracy'],
                'robust_std': self.robust_results[self.best_model_name]['std_accuracy'],
                'improvement': improvement
            }
            
        except FileNotFoundError:
            print("Original model files not found. Skipping comparison.")
            return None
    
    def create_comparison_visualization(self):
        """Create visualization comparing all models"""
        print(f"\nCreating comparison visualization...")
        
        # Prepare data for plotting
        model_names = list(self.robust_results.keys())
        mean_accuracies = [self.robust_results[name]['mean_accuracy'] for name in model_names]
        std_accuracies = [self.robust_results[name]['std_accuracy'] for name in model_names]
        mean_cv = [self.robust_results[name]['mean_cv'] for name in model_names]
        std_cv = [self.robust_results[name]['std_cv'] for name in model_names]
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Mean Accuracy Comparison
        axes[0, 0].bar(model_names, mean_accuracies, yerr=std_accuracies, capsize=5, alpha=0.7)
        axes[0, 0].set_ylabel('Mean Accuracy')
        axes[0, 0].set_title('Model Accuracy Comparison (with std)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for i, (mean, std) in enumerate(zip(mean_accuracies, std_accuracies)):
            axes[0, 0].text(i, mean + std + 0.001, f'{mean:.4f}', ha='center', va='bottom')
        
        # 2. CV Score Comparison
        axes[0, 1].bar(model_names, mean_cv, yerr=std_cv, capsize=5, alpha=0.7, color='orange')
        axes[0, 1].set_ylabel('Mean CV Score')
        axes[0, 1].set_title('Cross-Validation Score Comparison')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Stability Analysis (Lower std is better)
        axes[1, 0].bar(model_names, std_accuracies, alpha=0.7, color='red')
        axes[1, 0].set_ylabel('Accuracy Standard Deviation')
        axes[1, 0].set_title('Model Stability (Lower is Better)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Accuracy Range
        min_accs = [self.robust_results[name]['min_accuracy'] for name in model_names]
        max_accs = [self.robust_results[name]['max_accuracy'] for name in model_names]
        
        x_pos = np.arange(len(model_names))
        axes[1, 1].bar(x_pos, max_accs, alpha=0.3, color='green', label='Max Accuracy')
        axes[1, 1].bar(x_pos, min_accs, alpha=0.7, color='red', label='Min Accuracy')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Accuracy Range (Min-Max)')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(model_names, rotation=45)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('robust_model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_robust_model(self, model_name):
        """Save the best robust model"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model
        model_filename = f'robust_crop_model_{timestamp}.pkl'
        joblib.dump(self.best_model, model_filename)
        
        # Save label encoder
        encoder_filename = f'robust_label_encoder_{timestamp}.pkl'
        joblib.dump(self.label_encoder, encoder_filename)
        
        # Save all results
        results_filename = f'robust_training_results_{timestamp}.pkl'
        joblib.dump(self.robust_results, results_filename)
        
        print(f"\nRobust model saved as: {model_filename}")
        print(f"Label encoder saved as: {encoder_filename}")
        print(f"Training results saved as: {results_filename}")
        
        return model_filename, encoder_filename, results_filename
    
    def run_robust_training(self, file_path, n_iterations=10, original_model_path=None, original_encoder_path=None):
        """Run the complete robust training pipeline"""
        print("ROBUST CROP PREDICTION MODEL TRAINING")
        print("=" * 70)
        print(f"Training with {n_iterations} different random states per model")
        print("=" * 70)
        
        # Load and preprocess data
        self.load_and_preprocess_data(file_path)
        
        # Split data
        self.split_data()
        
        # Train robust models
        self.train_robust_models(n_iterations)
        
        # Select best model
        best_name, best_stats = self.select_best_robust_model()
        
        # Compare with original if available
        comparison = None
        if original_model_path and original_encoder_path:
            comparison = self.compare_with_original(original_model_path, original_encoder_path)
        
        # Create visualization
        self.create_comparison_visualization()
        
        # Save model
        model_file, encoder_file, results_file = self.save_robust_model(best_name)
        
        # Print final summary
        print(f"\n" + "=" * 70)
        print("ROBUST TRAINING SUMMARY")
        print("=" * 70)
        print(f"Best Model: {best_name}")
        print(f"Mean Accuracy: {best_stats['mean_accuracy']:.4f} ± {best_stats['std_accuracy']:.4f}")
        print(f"Mean CV Score: {best_stats['mean_cv']:.4f} ± {best_stats['std_cv']:.4f}")
        print(f"Accuracy Range: {best_stats['min_accuracy']:.4f} - {best_stats['max_accuracy']:.4f}")
        print(f"Model File: {model_file}")
        print(f"Encoder File: {encoder_file}")
        print(f"Results File: {results_file}")
        
        if comparison:
            print(f"\nComparison with Original:")
            print(f"Original Accuracy: {comparison['original_accuracy']:.4f}")
            print(f"Robust Accuracy: {comparison['robust_accuracy']:.4f}")
            print(f"Improvement: {comparison['improvement']:.4f}")
        
        return self.best_model, self.label_encoder, best_stats

if __name__ == "__main__":
    # Create and run the robust training pipeline
    trainer = RobustCropPredictionModel()
    
    # Try to find original model files
    import os
    model_files = [f for f in os.listdir('.') if f.startswith('best_crop_model_') and f.endswith('.pkl')]
    encoder_files = [f for f in os.listdir('.') if f.startswith('label_encoder_') and f.endswith('.pkl')]
    
    original_model_path = max(model_files, key=os.path.getctime) if model_files else None
    original_encoder_path = max(encoder_files, key=os.path.getctime) if encoder_files else None
    
    if original_model_path and original_encoder_path:
        print(f"Found original model: {original_model_path}")
        print(f"Found original encoder: {original_encoder_path}")
    
    # Run robust training with 10 iterations per model
    best_model, label_encoder, best_stats = trainer.run_robust_training(
        'SIHDataset_Crop_recommend.csv', 
        n_iterations=10,
        original_model_path=original_model_path,
        original_encoder_path=original_encoder_path
    )
    
    print(f"\nRobust training completed successfully!")
    print(f"Best model achieved {best_stats['mean_accuracy']:.4f} mean accuracy with {best_stats['std_accuracy']:.4f} standard deviation")
