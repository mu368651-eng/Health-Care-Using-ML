"""
Heart Disease Prediction - Deep Learning with PyTorch
Complete pipeline: data loading, preprocessing, training, evaluation, and model saving.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2


class HeartDiseaseNet(nn.Module):
    """Neural network for heart disease classification"""
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], dropout=0.3):
        super(HeartDiseaseNet, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def load_data(filepath=None):
    if filepath:
        df = pd.read_csv(filepath)
    else:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
        columns = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
        ]
        df = pd.read_csv(url, names=columns, na_values='?')
    return df


def preprocess_data(df):
    df = df.copy()
    df['target'] = (df['target'] > 0).astype(int)

    categorical_cols = ['cp', 'restecg', 'slope', 'thal']
    numerical_cols = ['age', 'trestbps', 'chol', 'fbs', 'thalach', 'exang', 'oldpeak', 'ca', 'sex']

    for col in categorical_cols:
        if col in df.columns:
            df[col] = pd.Categorical(df[col])

    return df, numerical_cols, categorical_cols


def create_preprocessor(numerical_cols, categorical_cols):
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

    return preprocessor


def prepare_tensors(X_train, X_test, y_train, y_test):
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_train_tensor = torch.FloatTensor(y_train.values).unsqueeze(1).to(device)
    y_test_tensor = torch.FloatTensor(y_test.values).unsqueeze(1).to(device)

    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor


def train_epoch(model, train_loader, criterion, optimizer):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def evaluate_model_dl(model, X_tensor, y_tensor, threshold=0.5):
    model.eval()
    with torch.no_grad():
        y_pred_proba = model(X_tensor).cpu().numpy().flatten()
        y_pred = (y_pred_proba > threshold).astype(int)
        y_true = y_tensor.cpu().numpy().flatten()

    accuracy = accuracy_score(y_true, y_pred)
    from sklearn.metrics import precision_score, recall_score, f1_score
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_proba)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'y_true': y_true
    }


def train_deep_model(X_train, y_train, X_val, y_val, input_dim, epochs=150, batch_size=32, lr=0.001):
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = HeartDiseaseNet(input_dim).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    best_f1 = 0
    best_model_state = None
    patience_counter = 0
    max_patience = 25

    train_losses = []
    val_f1s = []

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)

        val_metrics = evaluate_model_dl(model, X_val, y_val)
        val_f1 = val_metrics['f1']
        scheduler.step(val_f1)

        train_losses.append(train_loss)
        val_f1s.append(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= max_patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

        if (epoch + 1) % 25 == 0:
            print(f"  Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val F1={val_f1:.4f}")

    model.load_state_dict(best_model_state)
    return model, train_losses, val_f1s


def plot_training_curves(train_losses, val_f1s, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses)
    ax1.set_title(f'{model_name} - Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('BCE Loss')
    ax1.grid(True, alpha=0.3)

    ax2.plot(val_f1s)
    ax2.set_title(f'{model_name} - Validation F1')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1 Score')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'training_curves_dl_{model_name.lower().replace(" ", "_")}.png', dpi=150)
    plt.close()


def plot_results_dl(y_test, y_pred_proba, model_name):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    axes[0, 0].plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], 'k--')
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('ROC Curve')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].text(0.5, 0.5, 'Feature importance\nrequires additional\nanalysis (SHAP/permutation)', 
                    ha='center', va='center', transform=axes[0, 1].transAxes)
    axes[0, 1].set_title('Feature Importances')

    y_pred = (y_pred_proba > 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
                xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
    axes[1, 0].set_xlabel('Predicted')
    axes[1, 0].set_ylabel('Actual')
    axes[1, 0].set_title('Confusion Matrix')

    axes[1, 1].hist(y_pred_proba[y_test==0], bins=20, alpha=0.5, label='No Disease', density=True)
    axes[1, 1].hist(y_pred_proba[y_test==1], bins=20, alpha=0.5, label='Disease', density=True)
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('Prediction Distribution by Class')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'evaluation_plots_dl_{model_name.lower().replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    print(f"\nEvaluation plots saved to 'evaluation_plots_dl_{model_name.lower().replace(' ', '_')}.png'")
    plt.close()


def save_model_dl(model, preprocessor, feature_names, model_name):
    model_data = {
        'model_state_dict': model.state_dict(),
        'model_class': 'HeartDiseaseNet',
        'input_dim': len(feature_names),
        'preprocessor': preprocessor,
        'feature_names': feature_names
    }
    joblib.dump(model_data, f'heart_disease_dl_{model_name.lower().replace(" ", "_")}.pkl')
    print(f"\nDeep learning model saved to 'heart_disease_dl_{model_name.lower().replace(' ', '_')}.pkl'")


def predict_risk_dl(model, preprocessor, patient_data):
    df = pd.DataFrame([patient_data])
    X_transformed = preprocessor.transform(df)
    X_tensor = torch.FloatTensor(X_transformed).to(device)
    model.eval()
    with torch.no_grad():
        prob = model(X_tensor).item()
    prediction = int(prob > 0.5)
    return {
        'probability': prob,
        'prediction': prediction,
        'risk_level': 'High' if prob > 0.7 else 'Medium' if prob > 0.3 else 'Low'
    }


def main():
    print("="*60)
    print("HEART DISEASE PREDICTION - DEEP LEARNING PIPELINE")
    print("="*60)

    print("Loading data...")
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['target'].value_counts()}")

    df, numerical_cols, categorical_cols = preprocess_data(df)

    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y_train
    )

    preprocessor = create_preprocessor(numerical_cols, categorical_cols)
    X_train_processed = preprocessor.fit_transform(X_train_sub)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = numerical_cols + categorical_cols
    input_dim = X_train_processed.shape[1]

    print(f"\nTrain: {X_train_sub.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    print(f"Input dimension: {input_dim}")

    X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor = prepare_tensors(
        X_train_processed, X_test_processed, y_train_sub, y_test
    )
    X_val_tensor, _, y_val_tensor, _ = prepare_tensors(
        X_val_processed, X_test_processed, y_val, y_test
    )

    print("\n" + "="*60)
    print("DEEP LEARNING MODEL TRAINING")
    print("="*60)

    architectures = {
        'Deep Net (128-64-32)': [128, 64, 32],
        'Deep Net (256-128-64)': [256, 128, 64],
        'Wide Net (512-256)': [512, 256],
        'Shallow Net (64-32)': [64, 32],
    }

    best_model = None
    best_f1 = 0
    best_name = ""
    best_test_metrics = None

    for name, hidden_dims in architectures.items():
        print(f"\nTraining {name}...")
        model, train_losses, val_f1s = train_deep_model(
            X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor,
            input_dim=input_dim, epochs=150, batch_size=32, lr=0.001
        )

        plot_training_curves(train_losses, val_f1s, name)

        test_metrics = evaluate_model_dl(model, X_test_tensor, y_test_tensor)
        print(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  Test Precision: {test_metrics['precision']:.4f}")
        print(f"  Test Recall: {test_metrics['recall']:.4f}")
        print(f"  Test F1: {test_metrics['f1']:.4f}")
        print(f"  Test AUC: {test_metrics['auc']:.4f}")

        if test_metrics['f1'] > best_f1:
            best_f1 = test_metrics['f1']
            best_model = model
            best_name = name
            best_test_metrics = test_metrics

    print(f"\n{'='*60}")
    print(f"BEST DEEP LEARNING MODEL: {best_name} (F1 = {best_f1:.4f})")
    print(f"{'='*60}")

    print(f"\nEvaluating best model: {best_name}")
    print("\n" + "="*60)
    print("FINAL MODEL EVALUATION")
    print("="*60)

    y_pred = best_test_metrics['y_pred']
    y_pred_proba = best_test_metrics['y_pred_proba']

    print(f"\n{best_name}:")
    print(f"  Test AUC: {best_test_metrics['auc']:.4f}")
    print(f"  Test Acc: {best_test_metrics['accuracy']:.4f}")
    print(f"  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"  Classification Report:\n{classification_report(y_test, y_pred)}")

    plot_results_dl(y_test, y_pred_proba, best_name)
    save_model_dl(best_model, preprocessor, feature_names, best_name)

    print("\n" + "="*60)
    print("EXAMPLE PREDICTION")
    print("="*60)

    sample_patient = {
        'age': 55,
        'sex': 1,
        'cp': 2,
        'trestbps': 130,
        'chol': 250,
        'fbs': 0,
        'restecg': 1,
        'thalach': 150,
        'exang': 0,
        'oldpeak': 1.5,
        'slope': 2,
        'ca': 0,
        'thal': 3
    }

    result = predict_risk_dl(best_model, preprocessor, sample_patient)
    print(f"Patient: {sample_patient}")
    print(f"Prediction: {result['prediction']} (1=Heart Disease, 0=No Disease)")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Risk Level: {result['risk_level']}")

    print("\n" + "="*60)
    print("DEEP LEARNING TRAINING COMPLETE!")
    print("="*60)
    print(f"\nFiles created:")
    print(f"  - heart_disease_dl_{best_name.lower().replace(' ', '_')}.pkl")
    print(f"  - evaluation_plots_dl_{best_name.lower().replace(' ', '_')}.png")
    print(f"  - training_curves_dl_{best_name.lower().replace(' ', '_')}.png")


if __name__ == '__main__':
    main()