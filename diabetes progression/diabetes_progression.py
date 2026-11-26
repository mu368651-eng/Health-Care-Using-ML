"""
Diabetes Progression Prediction Model Training
Complete pipeline: data loading, preprocessing, training, evaluation, and model saving.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath='diabetes_progression.csv'):
    """Load diabetes progression dataset"""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"Progression distribution:\n{df['progression'].value_counts()}")
    print(f"Complication rate: {df['complication'].mean():.2%}")
    return df

def preprocess_data(df, target='progression'):
    """Preprocess data: encode categorical variables, handle missing values"""
    df = df.copy()
    
    # Define target
    if target == 'progression':
        y = df['progression']
        # Drop progression-related columns
        X = df.drop(['progression', 'complication', 'hba1c_followup', 'hba1c_change'], axis=1)
    else:
        y = df['complication']
        X = df.drop(['progression', 'complication', 'hba1c_followup', 'hba1c_change'], axis=1)
    
    # Identify column types
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"Categorical features: {categorical_cols}")
    print(f"Numerical features: {numerical_cols}")
    
    # Create preprocessor
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # Fit and transform
    X_processed = preprocessor.fit_transform(X)
    feature_names = numerical_cols + categorical_cols
    
    # Encode target
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)
    
    return X_processed, y_encoded, preprocessor, le_target, feature_names, X.columns.tolist()

def train_models(X_train, y_train, X_test, y_test):
    """Train multiple models and select the best one"""
    
    models = {
        'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Hist Gradient Boosting': HistGradientBoostingClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    param_grids = {
        'Random Forest': {
            'classifier__n_estimators': [100, 200, 300],
            'classifier__max_depth': [10, 20, None],
            'classifier__min_samples_split': [2, 5, 10]
        },
        'Gradient Boosting': {
            'classifier__n_estimators': [100, 200],
            'classifier__learning_rate': [0.05, 0.1, 0.2],
            'classifier__max_depth': [3, 5, 7]
        },
        'Hist Gradient Boosting': {
            'classifier__max_iter': [100, 200],
            'classifier__learning_rate': [0.05, 0.1],
            'classifier__max_depth': [3, 5, None]
        },
        'Logistic Regression': {
            'classifier__C': [0.1, 1, 10, 100],
            'classifier__solver': ['lbfgs', 'liblinear']
        },
        'SVM': {
            'classifier__C': [0.1, 1, 10],
            'classifier__kernel': ['rbf', 'linear']
        }
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    results = {}
    
    print("\n" + "="*60)
    print("MODEL TRAINING AND HYPERPARAMETER TUNING")
    print("="*60)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        pipe = Pipeline([
            ('classifier', model)
        ])
        
        param_grid = param_grids[name]
        
        grid_search = GridSearchCV(pipe, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0)
        grid_search.fit(X_train, y_train)
        
        y_pred = grid_search.predict(X_test)
        y_pred_proba = grid_search.predict_proba(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='macro')
        recall = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        
        # Multi-class AUC
        try:
            auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')
        except:
            auc = 0
        
        results[name] = {
            'model': grid_search.best_estimator_,
            'best_params': grid_search.best_params_,
            'cv_score': grid_search.best_score_,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc
        }
        
        print(f"  Best params: {grid_search.best_params_}")
        print(f"  CV F1 (macro): {grid_search.best_score_:.4f}")
        print(f"  Test Accuracy: {accuracy:.4f}")
        print(f"  Test Precision (macro): {precision:.4f}")
        print(f"  Test Recall (macro): {recall:.4f}")
        print(f"  Test F1 (macro): {f1:.4f}")
        print(f"  Test AUC (macro): {auc:.4f}")
        
        if f1 > best_score:
            best_score = f1
            best_model = grid_search.best_estimator_
            best_name = name
    
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_name} (F1 = {best_score:.4f})")
    print(f"{'='*60}")
    
    return best_model, best_name, results

def evaluate_model(model, X_test, y_test, target_encoder, target_name='progression'):
    """Comprehensive model evaluation"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    print("\n" + "="*60)
    print(f"DETAILED MODEL EVALUATION - {target_name.upper()}")
    print("="*60)
    
    # Classification report
    print("\nClassification Report:")
    class_names = [str(c) for c in target_encoder.classes_]
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision (macro)': precision_score(y_test, y_pred, average='macro'),
        'Recall (macro)': recall_score(y_test, y_pred, average='macro'),
        'F1 Score (macro)': f1_score(y_test, y_pred, average='macro'),
    }
    
    try:
        metrics['AUC-ROC (macro)'] = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')
    except:
        metrics['AUC-ROC (macro)'] = 'N/A'
    
    print("\nKey Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")
    
    return metrics, cm

def plot_results(y_test, y_pred_proba, model_name, target_encoder, X_test, model, target_name='progression'):
    """Generate evaluation plots"""
    n_classes = len(target_encoder.classes_)
    class_names = [str(c) for c in target_encoder.classes_]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ROC Curves (one vs rest)
    from sklearn.metrics import roc_curve, auc
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test == i, y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        axes[0, 0].plot(fpr, tpr, label=f'{class_names[i]} (AUC = {roc_auc:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], 'k--')
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title(f'ROC Curves - {model_name}')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                xticklabels=class_names, yticklabels=class_names)
    axes[0, 1].set_xlabel('Predicted')
    axes[0, 1].set_ylabel('Actual')
    axes[0, 1].set_title('Confusion Matrix')
    
    # Prediction Distribution by Class
    for i in range(n_classes):
        axes[1, 0].hist(y_pred_proba[y_test==i, i], bins=20, alpha=0.5, 
                        label=f'Class {class_names[i]}', density=True)
    axes[1, 0].set_xlabel('Predicted Probability (for true class)')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].set_title('Prediction Confidence by True Class')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Feature Importance (if available)
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        importances = model.named_steps['classifier'].feature_importances_
    elif hasattr(model.named_steps['classifier'], 'coef_'):
        importances = np.abs(model.named_steps['classifier'].coef_).mean(axis=0)
    else:
        importances = None
    
    if importances is not None:
        # Get feature names from preprocessor
        feature_names = [f'feat_{i}' for i in range(len(importances))]
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        top_features = feature_importance.head(15)
        axes[1, 1].barh(range(len(top_features)), top_features['importance'][::-1])
        axes[1, 1].set_yticks(range(len(top_features)))
        axes[1, 1].set_yticklabels(top_features['feature'][::-1])
        axes[1, 1].set_xlabel('Importance')
        axes[1, 1].set_title('Top 15 Feature Importances')
        axes[1, 1].grid(True, alpha=0.3, axis='x')
    else:
        axes[1, 1].text(0.5, 0.5, 'Feature importance\nnot available for\nthis model type', 
                        ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Feature Importances')
    
    plt.tight_layout()
    plt.savefig(f'evaluation_plots_{target_name}.png', dpi=150, bbox_inches='tight')
    print(f"\nEvaluation plots saved to 'evaluation_plots_{target_name}.png'")
    plt.close()

def save_model(model, preprocessor, target_encoder, feature_names, target_name):
    """Save model and preprocessing objects"""
    model_data = {
        'model': model,
        'preprocessor': preprocessor,
        'target_encoder': target_encoder,
        'feature_names': feature_names
    }
    joblib.dump(model_data, f'diabetes_{target_name}_model.pkl')
    print(f"\nModel saved to 'diabetes_{target_name}_model.pkl'")

def main(target='progression'):
    print("="*60)
    print(f"DIABETES PROGRESSION PREDICTION - MODEL TRAINING")
    print(f"Target: {target}")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Preprocess
    print(f"\nPreprocessing data for {target} prediction...")
    X, y, preprocessor, target_encoder, feature_names, original_features = preprocess_data(df, target)
    print(f"Target classes: {target_encoder.classes_}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    
    # Train models
    best_model, best_name, results = train_models(X_train, y_train, X_test, y_test)
    
    # Evaluate best model
    print(f"\nEvaluating best model: {best_name}")
    metrics, cm = evaluate_model(best_model, X_test, y_test, target_encoder, target)
    
    # Generate plots
    y_pred_proba = best_model.predict_proba(X_test)
    plot_results(y_test, y_pred_proba, best_name, target_encoder, X_test, best_model, target)
    
    # Save model
    save_model(best_model, preprocessor, target_encoder, original_features, target)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nFiles created:")
    print(f"  - diabetes_{target}_model.pkl (trained model + preprocessors)")
    print(f"  - evaluation_plots_{target}.png (visualization)")

if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else 'progression'
    main(target)