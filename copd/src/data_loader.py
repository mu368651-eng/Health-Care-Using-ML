import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
import torch
from torch.utils.data import DataLoader, TensorDataset

class COPDDataLoader:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.data_cfg = self.config["data"]
        self.feat_cfg = self.config["features"]
        self.prep_cfg = self.config["preprocessing"]
        self.scaler = None
        self.cat_encoders = {}
        self.imputer = None
        self.cat_dims = {}

    def load_raw(self) -> pd.DataFrame:
        return pd.read_csv(self.data_cfg["raw_path"])

    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        df = df.copy()
        
        if self.feat_cfg["drop"]:
            df = df.drop(columns=self.feat_cfg["drop"], errors="ignore")
        
        target = self.data_cfg["target_column"]
        X_num = df[self.feat_cfg["numerical"]].copy()
        X_cat = df[self.feat_cfg["categorical"]].copy() if self.feat_cfg["categorical"] else pd.DataFrame(index=df.index)
        y = df[target].values.astype(np.float32)
        
        if fit:
            self.imputer = SimpleImputer(strategy=self.prep_cfg["handle_missing"])
            X_num = self.imputer.fit_transform(X_num)
            
            self.scaler = StandardScaler()
            X_num = self.scaler.fit_transform(X_num)
            
            for col in self.feat_cfg["categorical"]:
                le = LabelEncoder()
                X_cat[col] = le.fit_transform(X_cat[col].astype(str))
                self.cat_encoders[col] = le
                self.cat_dims[col] = len(le.classes_)
        else:
            X_num = self.imputer.transform(X_num)
            X_num = self.scaler.transform(X_num)
            
            for col, le in self.cat_encoders.items():
                X_cat[col] = le.transform(X_cat[col].astype(str))
        
        X_num_tensor = torch.FloatTensor(X_num)
        X_cat_tensor = torch.LongTensor(X_cat.values) if len(X_cat.columns) > 0 else torch.empty(len(X_num), 0, dtype=torch.long)
        y_tensor = torch.FloatTensor(y)
        
        return X_num_tensor, X_cat_tensor, y_tensor

    def split(self, X_num, X_cat, y) -> Tuple:
        test_size = self.data_cfg["test_size"]
        val_size = self.data_cfg["val_size"]
        rs = self.data_cfg["random_state"]
        
        indices = np.arange(len(y))
        idx_temp, idx_test = train_test_split(indices, test_size=test_size, random_state=rs, stratify=y)
        val_ratio = val_size / (1 - test_size)
        idx_train, idx_val = train_test_split(idx_temp, test_size=val_ratio, random_state=rs, stratify=y[idx_temp])
        
        return (X_num[idx_train], X_cat[idx_train], y[idx_train],
                X_num[idx_val], X_cat[idx_val], y[idx_val],
                X_num[idx_test], X_cat[idx_test], y[idx_test])

    def get_dataloaders(self, batch_size: int = 64) -> Tuple[DataLoader, DataLoader, DataLoader]:
        (X_num_train, X_cat_train, y_train,
         X_num_val, X_cat_val, y_val,
         X_num_test, X_cat_test, y_test) = self.split(*self.preprocess(self.load_raw(), fit=True))
        
        train_ds = TensorDataset(X_num_train, X_cat_train, y_train)
        val_ds = TensorDataset(X_num_val, X_cat_val, y_val)
        test_ds = TensorDataset(X_num_test, X_cat_test, y_test)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader

    def get_feature_info(self) -> Dict:
        return {
            "num_features": len(self.feat_cfg["numerical"]),
            "cat_dims": self.cat_dims,
            "cat_features": self.feat_cfg["categorical"]
        }

    def save(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, Path(path) / "scaler.pkl")
        joblib.dump(self.imputer, Path(path) / "imputer.pkl")
        joblib.dump(self.cat_encoders, Path(path) / "cat_encoders.pkl")
        joblib.dump(self.cat_dims, Path(path) / "cat_dims.pkl")

    def load(self, path: str):
        self.scaler = joblib.load(Path(path) / "scaler.pkl")
        self.imputer = joblib.load(Path(path) / "imputer.pkl")
        self.cat_encoders = joblib.load(Path(path) / "cat_encoders.pkl")
        self.cat_dims = joblib.load(Path(path) / "cat_dims.pkl")