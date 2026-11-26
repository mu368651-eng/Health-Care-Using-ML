import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Dict, Any, Optional
import mlflow
from src.models import MLP, FTTransformer, TabNet

class COPDLightningModule(pl.LightningModule):
    def __init__(self, model_name: str, model_params: Dict, feature_info: Dict, 
                 learning_rate: float = 0.001, weight_decay: float = 1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        num_features = feature_info["num_features"]
        cat_dims = feature_info["cat_dims"]
        
        # Filter out training-only params (not model architecture params)
        training_params = {"learning_rate", "weight_decay", "batch_size", "epochs", "early_stopping_patience", "lambda_sparse"}
        arch_params = {k: v for k, v in model_params.items() if k not in training_params}
        
        if model_name == "mlp":
            self.model = MLP(num_features, **arch_params)
        elif model_name == "ft_transformer":
            self.model = FTTransformer(num_features, cat_dims, **arch_params)
        elif model_name == "tabnet":
            self.model = TabNet(num_features, **arch_params)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        self.criterion = nn.BCEWithLogitsLoss()
        self.train_aucs = []
        self.val_aucs = []

    def forward(self, x_num, x_cat):
        return self.model(x_num, x_cat)

    def training_step(self, batch, batch_idx):
        x_num, x_cat, y = batch
        logits = self(x_num, x_cat)
        loss = self.criterion(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x_num, x_cat, y = batch
        logits = self(x_num, x_cat)
        loss = self.criterion(logits, y)
        
        probs = torch.sigmoid(logits)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_auc", self._compute_auc(probs, y), prog_bar=True)
        return {"val_loss": loss, "probs": probs, "targets": y}

    def _compute_auc(self, probs, targets):
        try:
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(targets.cpu().numpy(), probs.cpu().numpy())
        except:
            return 0.0

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_auc",
                "interval": "epoch",
            }
        }

class COPDTrainer:
    def __init__(self, config_path: str = "configs/config.yaml"):
        import yaml
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.models_cfg = self.config["models"]
        self.train_cfg = self.config["training"]
        self.mlflow_cfg = self.config["mlflow"]
        self.optuna_cfg = self.config.get("optuna", {})
        self.best_model = None
        self.best_params = None
        self.best_score = 0
        self.best_model_name = None

    def objective(self, trial, train_loader, val_loader, model_name, feature_info):
        if model_name == "mlp":
            params = {
                "hidden_dims": trial.suggest_categorical("hidden_dims", [[128,64,32], [256,128,64], [64,32]]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.5),
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
            }
        elif model_name == "ft_transformer":
            params = {
                "d_token": trial.suggest_categorical("d_token", [32, 64, 128]),
                "n_heads": trial.suggest_categorical("n_heads", [2, 4, 8]),
                "n_layers": trial.suggest_int("n_layers", 2, 4),
                "dropout": trial.suggest_float("dropout", 0.1, 0.4),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
            }
        elif model_name == "tabnet":
            params = {
                "n_d": trial.suggest_categorical("n_d", [32, 64, 128]),
                "n_a": trial.suggest_categorical("n_a", [32, 64, 128]),
                "n_steps": trial.suggest_int("n_steps", 3, 7),
                "gamma": trial.suggest_float("gamma", 1.0, 2.0),
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True),
            }
        else:
            return 0

        model_cfg = next(m for m in self.models_cfg if m["name"] == model_name)
        base_params = model_cfg["params"]
        final_params = {**base_params, **params}
        
        module = COPDLightningModule(model_name, final_params, feature_info,
                                     learning_rate=final_params["learning_rate"],
                                     weight_decay=final_params.get("weight_decay", 1e-4))
        
        trainer = pl.Trainer(
            max_epochs=min(final_params.get("epochs", 50), 30),
            accelerator=self.train_cfg.get("accelerator", "auto"),
            devices=self.train_cfg.get("devices", "auto"),
            precision=self.train_cfg.get("precision", "16-mixed"),
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            callbacks=[pl.callbacks.EarlyStopping(monitor="val_auc", patience=5, mode="max")]
        )
        
        trainer.fit(module, train_loader, val_loader)
        return trainer.callback_metrics.get("val_auc", 0)

    def optimize_hyperparams(self, train_loader, val_loader, model_name, feature_info):
        import optuna
        study = optuna.create_study(direction=self.optuna_cfg.get("direction", "maximize"))
        study.optimize(
            lambda t: self.objective(t, train_loader, val_loader, model_name, feature_info),
            n_trials=self.optuna_cfg.get("n_trials", 20),
            timeout=self.optuna_cfg.get("timeout", 3600),
        )
        return study.best_params

    def train_model(self, model_name, params, train_loader, val_loader, feature_info):
        model_cfg = next(m for m in self.models_cfg if m["name"] == model_name)
        base_params = model_cfg["params"]
        final_params = {**base_params, **params}
        
        module = COPDLightningModule(model_name, final_params, feature_info,
                                     learning_rate=final_params["learning_rate"],
                                     weight_decay=final_params.get("weight_decay", 1e-4))
        
        mlflow.set_experiment(self.mlflow_cfg["experiment_name"])
        with mlflow.start_run(run_name=f"{model_name}_training") as run:
            mlflow.log_params(final_params)
            mlflow.log_param("model_name", model_name)
            
            trainer = pl.Trainer(
                max_epochs=final_params.get("epochs", 100),
                accelerator=self.train_cfg.get("accelerator", "auto"),
                devices=self.train_cfg.get("devices", "auto"),
                precision=self.train_cfg.get("precision", "16-mixed"),
                callbacks=[
                    pl.callbacks.EarlyStopping(monitor="val_auc", patience=final_params.get("early_stopping_patience", 10), mode="max"),
                    pl.callbacks.ModelCheckpoint(monitor="val_auc", mode="max", save_top_k=1),
                    pl.callbacks.LearningRateMonitor(logging_interval="epoch")
                ],
                logger=pl.loggers.MLFlowLogger(experiment_name=self.mlflow_cfg["experiment_name"], tracking_uri=self.mlflow_cfg["tracking_uri"]),
                log_every_n_steps=10,
            )
            
            trainer.fit(module, train_loader, val_loader)
            
            best_auc = trainer.callback_metrics.get("val_auc", 0)
            mlflow.log_metric("best_val_auc", best_auc)
            
            if self.mlflow_cfg.get("log_model", False):
                mlflow.pytorch.log_model(module, "model")
            
            return module, {"val_roc_auc": float(best_auc)}

    def train_all(self, train_loader, val_loader, feature_info):
        results = {}
        
        for model_cfg in self.models_cfg:
            name = model_cfg["name"]
            base_params = model_cfg.get("params", {})
            
            print(f"\nOptimizing {name}...")
            best_params = self.optimize_hyperparams(train_loader, val_loader, name, feature_info)
            final_params = {**base_params, **best_params}
            
            print(f"Training {name}...")
            model, metrics = self.train_model(name, final_params, train_loader, val_loader, feature_info)
            
            results[name] = {"model": model, "params": final_params, "metrics": metrics}
            
            if metrics["val_roc_auc"] > self.best_score:
                self.best_score = metrics["val_roc_auc"]
                self.best_model = model
                self.best_params = final_params
                self.best_model_name = name
        
        return results

    def save_best_model(self, path: str):
        from pathlib import Path
        import json
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.best_model.state_dict(), Path(path) / "best_model.pt")
        with open(Path(path) / "best_model_info.json", "w") as f:
            json.dump({
                "model_name": self.best_model_name,
                "best_score": float(self.best_score),
                "params": self.best_params
            }, f, indent=2)