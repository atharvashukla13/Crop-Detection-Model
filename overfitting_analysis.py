import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, validation_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

class OverfittingAnalyzer:
    def __init__(self):
        self.feature_columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        self.label_encoder = LabelEncoder()
        
    def load_data(self, file_path):
        """Load and preprocess the dataset"""
        print("Loading dataset for overfitting analysis...")
        self.df = pd.read_csv(file_path)
        
        # Encode labels
        self.df['label_encoded'] = self.label_encoder.fit_transform(self.df['label'])
        
        # Prepare features and target
        self.X = self.df[self.feature_columns]
        self.y = self.df['label_encoded']
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Number of classes: {len(self.label_encoder.classes_)}")
        print(f"Classes: {list(self.label_encoder.classes_)}")
        
        return self.X, self.y
    
    def analyze_class_distribution(self):
        """Analyze the distribution of classes"""
        print("\n" + "="*60)
        print("CLASS DISTRIBUTION ANALYSIS")
        print("="*60)
        
        class_counts = self.df['label'].value_counts()
        print("Class distribution:")
        print(class_counts)
        
        print(f"\nClass balance statistics:")
        print(f"Mean samples per class: {class_counts.mean():.2f}")
        print(f"Std samples per class: {class_counts.std():.2f}")
        print(f"Min samples per class: {class_counts.min()}")
        print(f"Max samples per class: {class_counts.max()}")
        print(f"Balance ratio (min/max): {class_counts.min()/class_counts.max():.3f}")
        
        # Plot class distribution
        plt.figure(figsize=(12, 6))
        class_counts.plot(kind='bar')
        plt.title('Class Distribution in Dataset')
        plt.xlabel('Crop Type')
        plt.ylabel('Number of Samples')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return class_counts
    
    def train_validation_test_split(self):
        """Create train, validation, and test splits"""
        # First split: 80% train+val, 20% test
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # Second split: 80% train, 20% validation
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
        )
        
        print(f"\nData splits:")
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Validation set: {self.X_val.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def analyze_learning_curves(self, model, model_name="Random Forest"):
        """Analyze learning curves to detect overfitting"""
        print(f"\n" + "="*60)
        print(f"LEARNING CURVES ANALYSIS - {model_name}")
        print("="*60)
        
        # Calculate learning curves
        train_sizes = np.linspace(0.1, 1.0, 10)
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, self.X_train, self.y_train, 
            train_sizes=train_sizes, cv=5, scoring='accuracy', n_jobs=-1
        )
        
        # Calculate means and standard deviations
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot learning curves
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.plot(train_sizes_abs, train_mean, 'o-', label='Training Score', color='blue')
        plt.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        plt.plot(train_sizes_abs, val_mean, 'o-', label='Validation Score', color='red')
        plt.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy Score')
        plt.title(f'Learning Curves - {model_name}')
        plt.legend()
        plt.grid(True)
        
        # Gap analysis
        plt.subplot(2, 2, 2)
        gap = train_mean - val_mean
        plt.plot(train_sizes_abs, gap, 'o-', color='green', linewidth=2)
        plt.xlabel('Training Set Size')
        plt.ylabel('Training - Validation Gap')
        plt.title('Overfitting Gap Analysis')
        plt.grid(True)
        
        # Final scores comparison
        plt.subplot(2, 2, 3)
        final_train = train_mean[-1]
        final_val = val_mean[-1]
        gap_final = final_train - final_val
        
        bars = plt.bar(['Training', 'Validation'], [final_train, final_val], 
                      color=['blue', 'red'], alpha=0.7)
        plt.ylabel('Accuracy Score')
        plt.title(f'Final Scores (Gap: {gap_final:.4f})')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, score in zip(bars, [final_train, final_val]):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.4f}', ha='center', va='bottom')
        
        # Overfitting indicators
        plt.subplot(2, 2, 4)
        indicators = []
        if gap_final > 0.05:
            indicators.append('High Gap (>0.05)')
        if final_train > 0.99:
            indicators.append('Perfect Training Score')
        if val_mean[-1] < train_mean[-1] - 0.02:
            indicators.append('Validation Lower')
        
        if indicators:
            plt.text(0.1, 0.5, 'OVERFITTING INDICATORS:', fontsize=12, fontweight='bold', color='red')
            for i, indicator in enumerate(indicators):
                plt.text(0.1, 0.4 - i*0.1, f'• {indicator}', fontsize=10, color='red')
        else:
            plt.text(0.1, 0.5, 'No significant overfitting detected', fontsize=12, color='green')
        
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'learning_curves_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print analysis
        print(f"Final Training Score: {final_train:.4f}")
        print(f"Final Validation Score: {final_val:.4f}")
        print(f"Gap (Training - Validation): {gap_final:.4f}")
        
        if gap_final > 0.05:
            print("⚠️  WARNING: Large gap detected - possible overfitting!")
        elif gap_final > 0.02:
            print("⚠️  CAUTION: Moderate gap detected - monitor for overfitting")
        else:
            print("✅ Good: Small gap - model generalizes well")
        
        return gap_final, final_train, final_val
    
    def analyze_validation_curves(self, model, model_name="Random Forest"):
        """Analyze validation curves for hyperparameter sensitivity"""
        print(f"\n" + "="*60)
        print(f"VALIDATION CURVES ANALYSIS - {model_name}")
        print("="*60)
        
        # Test different hyperparameters
        param_ranges = {
            'n_estimators': [10, 50, 100, 200, 300, 500],
            'max_depth': [3, 5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10, 20, 50],
            'min_samples_leaf': [1, 2, 5, 10, 20]
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, (param_name, param_range) in enumerate(param_ranges.items()):
            train_scores, val_scores = validation_curve(
                model, self.X_train, self.y_train, 
                param_name=param_name, param_range=param_range,
                cv=5, scoring='accuracy', n_jobs=-1
            )
            
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            axes[i].plot(param_range, train_mean, 'o-', label='Training Score', color='blue')
            axes[i].fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
            axes[i].plot(param_range, val_mean, 'o-', label='Validation Score', color='red')
            axes[i].fill_between(param_range, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
            
            axes[i].set_xlabel(param_name)
            axes[i].set_ylabel('Accuracy Score')
            axes[i].set_title(f'Validation Curve - {param_name}')
            axes[i].legend()
            axes[i].grid(True)
        
        plt.tight_layout()
        plt.savefig(f'validation_curves_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def cross_validation_analysis(self, model, model_name="Random Forest"):
        """Perform detailed cross-validation analysis"""
        print(f"\n" + "="*60)
        print(f"CROSS-VALIDATION ANALYSIS - {model_name}")
        print("="*60)
        
        # Different CV strategies
        cv_strategies = {
            '5-Fold': 5,
            '10-Fold': 10,
            'Stratified 5-Fold': StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            'Stratified 10-Fold': StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        }
        
        cv_results = {}
        
        for strategy_name, cv in cv_strategies.items():
            scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring='accuracy')
            cv_results[strategy_name] = scores
            
            print(f"{strategy_name}:")
            print(f"  Mean: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
            print(f"  Min: {scores.min():.4f}")
            print(f"  Max: {scores.max():.4f}")
            print(f"  Range: {scores.max() - scores.min():.4f}")
        
        # Plot CV results
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        cv_names = list(cv_results.keys())
        cv_means = [cv_results[name].mean() for name in cv_names]
        cv_stds = [cv_results[name].std() for name in cv_names]
        
        bars = plt.bar(cv_names, cv_means, yerr=cv_stds, capsize=5, alpha=0.7)
        plt.ylabel('CV Score')
        plt.title('Cross-Validation Scores')
        plt.xticks(rotation=45)
        
        # Add value labels
        for bar, mean, std in zip(bars, cv_means, cv_stds):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.001, 
                    f'{mean:.4f}', ha='center', va='bottom')
        
        # Box plot of CV scores
        plt.subplot(2, 2, 2)
        plt.boxplot([cv_results[name] for name in cv_names], labels=cv_names)
        plt.ylabel('CV Score')
        plt.title('CV Score Distribution')
        plt.xticks(rotation=45)
        
        # Score stability analysis
        plt.subplot(2, 2, 3)
        score_ranges = [cv_results[name].max() - cv_results[name].min() for name in cv_names]
        plt.bar(cv_names, score_ranges, alpha=0.7, color='orange')
        plt.ylabel('Score Range (Max - Min)')
        plt.title('Score Stability (Lower is Better)')
        plt.xticks(rotation=45)
        
        # Overfitting indicators
        plt.subplot(2, 2, 4)
        indicators = []
        for name, scores in cv_results.items():
            if scores.std() > 0.02:
                indicators.append(f'{name}: High variance')
            if scores.max() - scores.min() > 0.05:
                indicators.append(f'{name}: Large range')
        
        if indicators:
            plt.text(0.1, 0.5, 'POTENTIAL ISSUES:', fontsize=12, fontweight='bold', color='red')
            for i, indicator in enumerate(indicators):
                plt.text(0.1, 0.4 - i*0.1, f'• {indicator}', fontsize=10, color='red')
        else:
            plt.text(0.1, 0.5, 'CV scores look stable', fontsize=12, color='green')
        
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'cv_analysis_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cv_results
    
    def test_set_evaluation(self, model, model_name="Random Forest"):
        """Evaluate on test set and compare with training performance"""
        print(f"\n" + "="*60)
        print(f"TEST SET EVALUATION - {model_name}")
        print("="*60)
        
        # Train on full training set
        model.fit(self.X_train, self.y_train)
        
        # Predictions
        train_pred = model.predict(self.X_train)
        val_pred = model.predict(self.X_val)
        test_pred = model.predict(self.X_test)
        
        # Accuracies
        train_acc = accuracy_score(self.y_train, train_pred)
        val_acc = accuracy_score(self.y_val, val_pred)
        test_acc = accuracy_score(self.y_test, test_pred)
        
        print(f"Training Accuracy: {train_acc:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")
        
        # Gaps
        train_val_gap = train_acc - val_acc
        train_test_gap = train_acc - test_acc
        val_test_gap = val_acc - test_acc
        
        print(f"\nGaps:")
        print(f"Training - Validation: {train_val_gap:.4f}")
        print(f"Training - Test: {train_test_gap:.4f}")
        print(f"Validation - Test: {val_test_gap:.4f}")
        
        # Overfitting assessment
        print(f"\nOverfitting Assessment:")
        if train_test_gap > 0.05:
            print("🚨 SEVERE OVERFITTING: Large gap between training and test performance")
        elif train_test_gap > 0.02:
            print("⚠️  MODERATE OVERFITTING: Noticeable gap between training and test performance")
        elif train_test_gap > 0.01:
            print("⚠️  MILD OVERFITTING: Small gap detected")
        else:
            print("✅ GOOD GENERALIZATION: Model performs consistently across splits")
        
        # Plot comparison
        plt.figure(figsize=(10, 6))
        splits = ['Training', 'Validation', 'Test']
        accuracies = [train_acc, val_acc, test_acc]
        colors = ['blue', 'orange', 'green']
        
        bars = plt.bar(splits, accuracies, color=colors, alpha=0.7)
        plt.ylabel('Accuracy')
        plt.title(f'Model Performance Across Data Splits - {model_name}')
        plt.ylim(0, 1)
        
        # Add value labels
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.4f}', ha='center', va='bottom')
        
        # Add gap annotations
        plt.annotate(f'Gap: {train_val_gap:.4f}', 
                    xy=(0.5, (train_acc + val_acc)/2), 
                    xytext=(0.5, (train_acc + val_acc)/2 + 0.05),
                    arrowprops=dict(arrowstyle='<->', color='red'),
                    ha='center', color='red', fontweight='bold')
        
        plt.annotate(f'Gap: {val_test_gap:.4f}', 
                    xy=(1.5, (val_acc + test_acc)/2), 
                    xytext=(1.5, (val_acc + test_acc)/2 + 0.05),
                    arrowprops=dict(arrowstyle='<->', color='red'),
                    ha='center', color='red', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'test_evaluation_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return train_acc, val_acc, test_acc
    
    def analyze_feature_importance_stability(self, model, model_name="Random Forest"):
        """Analyze stability of feature importance across different samples"""
        print(f"\n" + "="*60)
        print(f"FEATURE IMPORTANCE STABILITY - {model_name}")
        print("="*60)
        
        # Bootstrap feature importance
        n_bootstrap = 100
        feature_importance_samples = []
        
        for i in range(n_bootstrap):
            # Bootstrap sample
            indices = np.random.choice(len(self.X_train), size=len(self.X_train), replace=True)
            X_bootstrap = self.X_train.iloc[indices]
            y_bootstrap = self.y_train.iloc[indices]
            
            # Train model and get feature importance
            model_copy = RandomForestClassifier(n_estimators=100, random_state=i)
            model_copy.fit(X_bootstrap, y_bootstrap)
            feature_importance_samples.append(model_copy.feature_importances_)
        
        # Calculate statistics
        feature_importance_samples = np.array(feature_importance_samples)
        mean_importance = np.mean(feature_importance_samples, axis=0)
        std_importance = np.std(feature_importance_samples, axis=0)
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'mean_importance': mean_importance,
            'std_importance': std_importance,
            'cv_importance': std_importance / mean_importance  # Coefficient of variation
        }).sort_values('mean_importance', ascending=False)
        
        print("Feature Importance Stability:")
        print(importance_df)
        
        # Plot
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.bar(importance_df['feature'], importance_df['mean_importance'], 
                yerr=importance_df['std_importance'], capsize=5, alpha=0.7)
        plt.ylabel('Mean Importance')
        plt.title('Feature Importance with Error Bars')
        plt.xticks(rotation=45)
        
        plt.subplot(2, 2, 2)
        plt.bar(importance_df['feature'], importance_df['cv_importance'], alpha=0.7, color='orange')
        plt.ylabel('Coefficient of Variation')
        plt.title('Feature Importance Stability (Lower is Better)')
        plt.xticks(rotation=45)
        
        # Box plot of importance distributions
        plt.subplot(2, 1, 2)
        importance_data = [feature_importance_samples[:, i] for i in range(len(self.feature_columns))]
        plt.boxplot(importance_data, labels=self.feature_columns)
        plt.ylabel('Feature Importance')
        plt.title('Distribution of Feature Importance Across Bootstrap Samples')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'feature_stability_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df
    
    def run_complete_analysis(self, file_path):
        """Run complete overfitting analysis"""
        print("OVERFITTING ANALYSIS FOR CROP PREDICTION MODEL")
        print("="*60)
        
        # Load data
        self.load_data(file_path)
        
        # Analyze class distribution
        class_counts = self.analyze_class_distribution()
        
        # Create data splits
        self.train_validation_test_split()
        
        # Initialize model (use the same parameters as the best model)
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        )
        
        # Run all analyses
        gap, train_score, val_score = self.analyze_learning_curves(model)
        self.analyze_validation_curves(model)
        cv_results = self.cross_validation_analysis(model)
        train_acc, val_acc, test_acc = self.test_set_evaluation(model)
        importance_df = self.analyze_feature_importance_stability(model)
        
        # Final assessment
        print("\n" + "="*60)
        print("FINAL OVERFITTING ASSESSMENT")
        print("="*60)
        
        overfitting_score = 0
        issues = []
        
        # Check various indicators
        if gap > 0.05:
            overfitting_score += 3
            issues.append("Large training-validation gap")
        elif gap > 0.02:
            overfitting_score += 1
            issues.append("Moderate training-validation gap")
        
        if train_acc - test_acc > 0.05:
            overfitting_score += 3
            issues.append("Large training-test gap")
        elif train_acc - test_acc > 0.02:
            overfitting_score += 1
            issues.append("Moderate training-test gap")
        
        if any(cv_results[name].std() > 0.02 for name in cv_results):
            overfitting_score += 1
            issues.append("High CV variance")
        
        if class_counts.min() / class_counts.max() < 0.5:
            overfitting_score += 1
            issues.append("Class imbalance")
        
        # Final verdict
        print(f"Overfitting Risk Score: {overfitting_score}/8")
        
        if overfitting_score >= 5:
            print("🚨 HIGH RISK: Model likely overfitted")
            print("Recommendations:")
            print("- Increase regularization (max_depth, min_samples_split)")
            print("- Reduce model complexity")
            print("- Collect more data")
            print("- Use ensemble methods with different random seeds")
        elif overfitting_score >= 3:
            print("⚠️  MODERATE RISK: Some overfitting detected")
            print("Recommendations:")
            print("- Monitor performance on new data")
            print("- Consider slight regularization")
        else:
            print("✅ LOW RISK: Model appears to generalize well")
        
        if issues:
            print(f"\nDetected Issues:")
            for issue in issues:
                print(f"- {issue}")
        
        return {
            'overfitting_score': overfitting_score,
            'issues': issues,
            'gap': gap,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'test_acc': test_acc,
            'class_balance': class_counts.min() / class_counts.max()
        }

if __name__ == "__main__":
    analyzer = OverfittingAnalyzer()
    results = analyzer.run_complete_analysis('SIHDataset_Crop_recommend.csv')
