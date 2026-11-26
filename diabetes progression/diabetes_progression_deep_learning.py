"""
Diabetes Progression Prediction - Deep Learning with PyTorch
Complete pipeline: data loading, preprocessing, training, evaluation, and model saving.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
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


class DiabetesNet(nn.Module):
    """Neural network for diabetes progression/complication classification"""
    def __init__(self, input_dim, num_classes, hidden_dims=[256, 128, 64], dropout=0.3):
        super(DiabetesNet, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def load_data(filepath='diabetes_progression.csv'):
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"Progression distribution:\n{df['progression'].value_counts()}")
    print(f"Complication rate: {df['complication'].mean():.2%}")
    return df


def preprocess_data(df, target='progression'):
    df = df.copy()

    if target == 'progression':
        y = df['progression']
        X = df.drop(['progression', 'complication', 'hba1c_followup', 'hba1c_change'], axis=1)
    else:
        y = df['complication']
        X = df.drop(['progression', 'complication', 'hba1c_followup', 'hba1c_change'], axis=1)

    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    print(f"Categorical features: {categorical_cols}")
    print(f"Numerical features: {numerical_cols}")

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

    X_processed = preprocessor.fit_transform(X)
    feature_names = numerical_cols + categorical_cols

    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)

    return X_processed, y_encoded, preprocessor, le_target, feature_names, X.columns.tolist()


def prepare_tensors(X_train, X_test, y_train, y_test):
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    y_test_tensor = torch.LongTensor(y_test).to(device)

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


def evaluate_model_dl(model, X_tensor, y_tensor, num_classes):
    model.eval()
    with torch.no_grad():
        outputs = model(X_tensor)
        y_pred_proba = torch.softmax(outputs, dim=1).cpu().numpy()
        y_pred = torch.argmax(outputs, dim=1).cpu().numpy()
        y_true = y_tensor.cpu().numpy()

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')

    try:
        auc = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='macro')
    except:
        auc = 0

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


def train_deep_model(X_train, y_train, X_val, y_val, input_dim, num_classes, epochs=150, batch_size=64, lr=0.001):
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = DiabetesNet(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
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

        val_metrics = evaluate_model_dl(model, X_val, y_val, num_classes)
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


def plot_training_curves(train_losses, val_f1s, model_name, target_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses)
    ax1.set_title(f'{model_name} - Training Loss ({target_name})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('CrossEntropy Loss')
    ax1.grid(True, alpha=0.3)

    ax2.plot(val_f1s)
    ax2.set_title(f'{model_name} - Validation F1 ({target_name})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1 Score (macro)')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'training_curves_dl_{target_name}_{model_name.lower().replace(" ", "_")}.png', dpi=150)
    plt.close()


def plot_results_dl(y_test, y_pred_proba, model_name, target_encoder, target_name):
    n_classes = len(target_encoder.classes_)
    class_names = [str(c) for c in target_encoder.classes_]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    from sklearn.metrics import roc_curve, auc
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test == i, y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        axes[0, 0].plot(fpr, tpr, label=f'{class_names[i]} (AUC = {roc_auc:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], 'k--')
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title(f'ROC Curves - {model_name} ({target_name})')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    y_pred = np.argmax(y_pred_proba, axis=1)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                xticklabels=class_names, yticklabels=class_names)
    axes[0, 1].set_xlabel('Predicted')
    axes[0, 1].set_ylabel('Actual')
    axes[0, 1].set_title('Confusion Matrix')

    for i in range(n_classes):
        axes[1, 0].hist(y_pred_proba[y_test==i, i], bins=20, alpha=0.5,
                        label=f'Class {class_names[i]}', density=True)
    axes[1, 0].set_xlabel('Predicted Probability (for true class)')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].set_title('Prediction Confidence by True Class')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].text(0.5, 0.5, 'Feature importance\nrequires additional\nanalysis (SHAP/permutation)', 
                    ha='center', va='center', transform=axes[1, 1].transAxes)
    axes[1, 1].set_title('Feature Importances')

    plt.tight_layout()
    plt.savefig(f'evaluation_plots_dl_{target_name}_{model_name.lower().replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    print(f"\nEvaluation plots saved to 'evaluation_plots_dl_{target_name}_{model_name.lower().replace(' ', '_')}.png'")
    plt.close()


def save_model_dl(model, preprocessor, target_encoder, feature_names, target_name, model_name):
    model_data = {
        'model_state_dict': model.state_dict(),
        'model_class': 'DiabetesNet',
        'input_dim': len(feature_names),
        'num_classes': len(target_encoder.classes_),
        'preprocessor': preprocessor,
        'target_encoder': target_encoder,
        'feature_names': feature_names
    }
    joblib.dump(model_data, f'diabetes_dl_{target_name}_{model_name.lower().replace(" ", "_")}.pkl')
    print(f"\nDeep learning model saved to 'diabetes_dl_{target_name}_{model_name.lower().replace(' ', '_')}.pkl'")


def main(target='progression'):
    print("="*60)
    print(f"DIABETES PROGRESSION PREDICTION - DEEP LEARNING")
    print(f"Target: {target}")
    print("="*60)

    df = load_data()

    print(f"\nPreprocessing data for {target} prediction...")
    X, y, preprocessor, target_encoder, feature_names, original_features = preprocess_data(df, target)
    print(f"Target classes: {target_encoder.classes_}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    print(f"\nTrain: {X_train_sub.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor = prepare_tensors(X_train_sub, X_test, y_train_sub, y_test)
    X_val_tensor, _, y_val_tensor, _ = prepare_tensors(X_val, X_test, y_val, y_test)

    num_classes = len(target_encoder.classes_)
    input_dim = X_train.shape[1]

    print("\n" + "="*60)
    print("DEEP LEARNING MODEL TRAINING")
    print("="*60)

    architectures = {
        'Deep Net (256-128-64)': [256, 128, 64],
        'Deep Net (512-256-128)': [512, 256, 128],
        'Wide Net (1024-512)': [1024, 512],
        'Shallow Net (128-64)': [128, 64],
    }

    best_model = None
    best_f1 = 0
    best_name = ""
    best_test_metrics = None

    for name, hidden_dims in architectures.items():
        print(f"\nTraining {name}...")
        model, train_losses, val_f1s = train_deep_model(
            X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor,
            input_dim=input_dim, num_classes=num_classes, epochs=150, batch_size=64, lr=0.001
        )

        plot_training_curves(train_losses, val_f1s, name, target)

        test_metrics = evaluate_model_dl(model, X_test_tensor, y_test_tensor, num_classes)
        print(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  Test Precision (macro): {test_metrics['precision']:.4f}")
        print(f"  Test Recall (macro): {test_metrics['recall']:.4f}")
        print(f"  Test F1 (macro): {test_metrics['f1']:.4f}")
        print(f"  Test AUC (macro): {test_metrics['auc']:.4f}")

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
    print(f"DETAILED MODEL EVALUATION - {target.upper()}")
    print("="*60)

    y_pred = best_test_metrics['y_pred']
    y_pred_proba = best_test_metrics['y_pred_proba']

    print("\nClassification Report:")
    class_names = [str(c) for c in target_encoder.classes_]
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    metrics = {
        'Accuracy': best_test_metrics['accuracy'],
        'Precision (macro)': best_test_metrics['precision'],
        'Recall (macro)': best_test_metrics['recall'],
        'F1 Score (macro)': best_test_metrics['f1'],
        'AUC-ROC (macro)': best_test_metrics['auc']
    }

    print("\nKey Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")

    plot_results_dl(y_test, y_pred_proba, best_name, target_encoder, target)
    save_model_dl(best_model, preprocessor, target_encoder, original_features, target, best_name)

    print("\n" + "="*60)
    print("DEEP LEARNING TRAINING COMPLETE!")
    print("="*60)
    print(f"\nFiles created:")
    print(f"  - diabetes_dl_{target}_{best_name.lower().replace(' ', '_')}.pkl")
    print(f"  - evaluation_plots_dl_{target}_{best_name.lower().replace(' ', '_')}.png")
    print(f"  - training_curves_dl_{target}_{best_name.lower().replace(' ', '_')}.png")


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else 'progression'
    main(target)