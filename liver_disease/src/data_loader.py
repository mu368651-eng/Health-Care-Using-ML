import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

class DataLoader:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.data_cfg = self.config["data"]
        self.feat_cfg = self.config["features"]
        self.prep_cfg = self.config["preprocessing"]
        self.scaler = None
        self.encoders = {}
        self.imputer = None

    def load_raw(self) -> pd.DataFrame:
        return pd.read_csv(self.data_cfg["raw_path"])

    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        df = df.copy()
        
        if self.feat_cfg["drop"]:
            df = df.drop(columns=self.feat_cfg["drop"], errors="ignore")
        
        # Map target values from 1/2 to 0/1
        target = self.data_cfg["target_column"]
        if target in df.columns:
            df[target] = df[target].map({1: 0, 2: 1}).fillna(df[target])
        
        if fit:
            self.imputer = SimpleImputer(strategy=self.prep_cfg["handle_missing"])
            df[self.feat_cfg["numerical"]] = self.imputer.fit_transform(df[self.feat_cfg["numerical"]])
            
            for col in self.feat_cfg["categorical"]:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
            
            if self.prep_cfg["scaler"] == "standard":
                self.scaler = StandardScaler()
                df[self.feat_cfg["numerical"]] = self.scaler.fit_transform(df[self.feat_cfg["numerical"]])
        else:
            df[self.feat_cfg["numerical"]] = self.imputer.transform(df[self.feat_cfg["numerical"]])
            for col, le in self.encoders.items():
                df[col] = le.transform(df[col].astype(str))
            if self.scaler:
                df[self.feat_cfg["numerical"]] = self.scaler.transform(df[self.feat_cfg["numerical"]])
        
        return df

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        target = self.data_cfg["target_column"]
        X = df.drop(columns=[target])
        y = df[target]
        
        test_size = self.data_cfg["test_size"]
        val_size = self.data_cfg["val_size"]
        rs = self.data_cfg["random_state"]
        
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=rs, stratify=y)
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio, random_state=rs, stratify=y_temp)
        
        return X_train, X_val, X_test, y_train, y_val, y_test

    def save_preprocessors(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, Path(path) / "scaler.pkl")
        joblib.dump(self.imputer, Path(path) / "imputer.pkl")
        joblib.dump(self.encoders, Path(path) / "encoders.pkl")

    def load_preprocessors(self, path: str):
        self.scaler = joblib.load(Path(path) / "scaler.pkl")
        self.imputer = joblib.load(Path(path) / "imputer.pkl")
        self.encoders = joblib.load(Path(path) / "encoders.pkl")