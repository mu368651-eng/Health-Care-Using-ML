"""
Kidney Disease Prediction Model Training
Complete pipeline: data loading, preprocessing, training, evaluation, and model saving.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath='kidney_disease.csv'):
    """Load and preprocess kidney disease dataset"""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"Class distribution:\n{df['class'].value_counts()}")
    return df

def preprocess_data(df):
    """Preprocess data: encode categorical variables, handle missing values"""
    df = df.copy()
    
    # Encode target variable
    le_target = LabelEncoder()
    df['class_encoded'] = le_target.fit_transform(df['class'])
    
    # Identify categorical columns (excluding target)
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != 'class']
    
    # Encode categorical features
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Separate features and target
    X = df.drop(['class', 'class_encoded'], axis=1)
    y = df['class_encoded']
    
    feature_names = X.columns.tolist()
    
    return X, y, label_encoders, le_target, feature_names

def train_models(X_train, y_train, X_test, y_test):
    """Train multiple models and select the best one"""
    
    models = {
        'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    param_grids = {
        'Random Forest': {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        },
        'Gradient Boosting': {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5]
        },
        'Logistic Regression': {
            'C': [0.1, 1, 10],
            'solver': ['lbfgs', 'liblinear']
        },
        'SVM': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear']
        }
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    results = {}
    
    print("\n" + "="*60)
    print("MODEL TRAINING AND HYPERPARAMETER TUNING")
    print("="*60)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Use pipeline with scaler for models that need it
        if name in ['Logistic Regression', 'SVM']:
            pipe = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            param_grid = {f'model__{k}': v for k, v in param_grids[name].items()}
        else:
            pipe = model
            param_grid = param_grids[name]
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=0)
        grid_search.fit(X_train, y_train)
        
        # Evaluate on test set
        y_pred = grid_search.predict(X_test)
        y_pred_proba = grid_search.predict_proba(X_test)[:, 1] if hasattr(grid_search, 'predict_proba') else None
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
        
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
        print(f"  CV F1 Score: {grid_search.best_score_:.4f}")
        print(f"  Test Accuracy: {accuracy:.4f}")
        print(f"  Test Precision: {precision:.4f}")
        print(f"  Test Recall: {recall:.4f}")
        print(f"  Test F1: {f1:.4f}")
        print(f"  Test AUC: {auc:.4f}")
        
        if f1 > best_score:
            best_score = f1
            best_model = grid_search.best_estimator_
            best_name = name
    
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_name} (F1 = {best_score:.4f})")
    print(f"{'='*60}")
    
    return best_model, best_name, results

def evaluate_model(model, X_test, y_test, feature_names, label_encoder):
    """Comprehensive model evaluation"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    print("\n" + "="*60)
    print("DETAILED MODEL EVALUATION")
    print("="*60)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'AUC-ROC': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 'N/A'
    }
    
    print("\nKey Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")
    
    # Feature importance (for tree-based models)
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'named_steps') and hasattr(model.named_steps.get('model'), 'feature_importances_'):
        importances = model.named_steps['model'].feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        importances = None
    
    if importances is not None:
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Feature Importances:")
        print(feature_importance.head(10).to_string(index=False))
    
    return metrics, feature_importance if importances is not None else None

def plot_results(y_test, y_pred_proba, feature_importance, model_name, model, X_test):
    """Generate evaluation plots"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ROC Curve
    if y_pred_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        axes[0, 0].plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
        axes[0, 0].plot([0, 1], [0, 1], 'k--')
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curve')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Feature Importance
    if feature_importance is not None:
        top_features = feature_importance.head(10)
        axes[0, 1].barh(range(len(top_features)), top_features['importance'][::-1])
        axes[0, 1].set_yticks(range(len(top_features)))
        axes[0, 1].set_yticklabels(top_features['feature'][::-1])
        axes[0, 1].set_xlabel('Importance')
        axes[0, 1].set_title('Top 10 Feature Importances')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
    else:
        axes[0, 1].text(0.5, 0.5, 'Feature importance\nnot available for\nthis model type', 
                        ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Feature Importances')
    
    # Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
                xticklabels=['No CKD', 'CKD'], yticklabels=['No CKD', 'CKD'])
    axes[1, 0].set_xlabel('Predicted')
    axes[1, 0].set_ylabel('Actual')
    axes[1, 0].set_title('Confusion Matrix')
    
    # Prediction Distribution
    if y_pred_proba is not None:
        axes[1, 1].hist(y_pred_proba[y_test==0], bins=20, alpha=0.5, label='No CKD', density=True)
        axes[1, 1].hist(y_pred_proba[y_test==1], bins=20, alpha=0.5, label='CKD', density=True)
        axes[1, 1].set_xlabel('Predicted Probability')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Prediction Distribution by Class')
        axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evaluation_plots.png', dpi=150, bbox_inches='tight')
    print("\nEvaluation plots saved to 'evaluation_plots.png'")
    plt.close()

def save_model(model, label_encoders, target_encoder, feature_names, scaler=None):
    """Save model and preprocessing objects"""
    model_data = {
        'model': model,
        'label_encoders': label_encoders,
        'target_encoder': target_encoder,
        'feature_names': feature_names,
        'scaler': scaler
    }
    joblib.dump(model_data, 'kidney_disease_model.pkl')
    print("\nModel saved to 'kidney_disease_model.pkl'")

def main():
    print("="*60)
    print("KIDNEY DISEASE PREDICTION - MODEL TRAINING PIPELINE")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Preprocess
    print("\nPreprocessing data...")
    X, y, label_encoders, target_encoder, feature_names = preprocess_data(df)
    print(f"Features: {feature_names}")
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
    metrics, feature_importance = evaluate_model(best_model, X_test, y_test, feature_names, target_encoder)
    
    # Generate plots
    y_pred_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
    plot_results(y_test, y_pred_proba, feature_importance, best_name, best_model, X_test)
    
    # Save model
    # Check if model uses a scaler in pipeline
    scaler = None
    if hasattr(best_model, 'named_steps') and 'scaler' in best_model.named_steps:
        scaler = best_model.named_steps['scaler']
    
    save_model(best_model, label_encoders, target_encoder, feature_names, scaler)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nFiles created:")
    print("  - kidney_disease_model.pkl (trained model + preprocessors)")
    print("  - evaluation_plots.png (visualization)")

if __name__ == "__main__":
    main()