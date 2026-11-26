import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
from imblearn.over_sampling import SMOTE

class StrokeDataLoader:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.data_cfg = self.config["data"]
        self.feat_cfg = self.config["features"]
        self.prep_cfg = self.config["preprocessing"]
        self.preprocessor = None
        self.smote = None

    def load_raw(self) -> pd.DataFrame:
        return pd.read_csv(self.data_cfg["raw_path"])

    def create_preprocessor(self):
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy=self.prep_cfg["handle_missing"])),
            ("scaler", RobustScaler() if self.prep_cfg["scaler"] == "robust" else None)
        ])
        
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        
        self.preprocessor = ColumnTransformer([
            ("num", num_pipeline, self.feat_cfg["numerical"]),
            ("cat", cat_pipeline, self.feat_cfg["categorical"]),
        ], remainder="drop")

    def preprocess(self, df: pd.DataFrame, fit: bool = True, apply_smote: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        df = df.copy()
        
        if self.feat_cfg["drop"]:
            df = df.drop(columns=self.feat_cfg["drop"], errors="ignore")
        
        target = self.data_cfg["target_column"]
        X = df.drop(columns=[target])
        y = df[target].values
        
        if fit:
            self.create_preprocessor()
            X_transformed = self.preprocessor.fit_transform(X)
            if apply_smote and self.prep_cfg.get("handle_imbalance") == "smote":
                self.smote = SMOTE(random_state=self.data_cfg["random_state"])
                X_transformed, y = self.smote.fit_resample(X_transformed, y)
        else:
            X_transformed = self.preprocessor.transform(X)
        
        return X_transformed, y

    def split(self, X: np.ndarray, y: np.ndarray) -> Tuple:
        test_size = self.data_cfg["test_size"]
        val_size = self.data_cfg["val_size"]
        rs = self.data_cfg["random_state"]
        
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=rs, stratify=y)
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio, random_state=rs, stratify=y_temp)
        
        return X_train, X_val, X_test, y_train, y_val, y_test

    def get_feature_names(self) -> list:
        if self.preprocessor:
            return self.preprocessor.get_feature_names_out().tolist()
        return []

    def save(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.preprocessor, Path(path) / "preprocessor.pkl")
        if self.smote:
            joblib.dump(self.smote, Path(path) / "smote.pkl")

    def load(self, path: str):
        self.preprocessor = joblib.load(Path(path) / "preprocessor.pkl")
        smote_path = Path(path) / "smote.pkl"
        if smote_path.exists():
            self.smote = joblib.load(smote_path)