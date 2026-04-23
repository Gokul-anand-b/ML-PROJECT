from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any

# Import cloned modules
from datasets.synthetic import get_synthetic_data, SYNTHETIC_DATASETS
from datasets.real import get_real_dataset, get_feature_names, REAL_DATASETS
from models.builder import build_model
from models.evaluator import train_and_evaluate, EvalResult

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class DatasetParams(BaseModel):
    source: str  # 'Synthetic' or 'Real (sklearn)'
    key: str
    n_samples: Optional[int] = 300
    noise: Optional[float] = 0.1
    random_seed: Optional[int] = 42
    feature_indices: Optional[list] = None

class TrainParams(BaseModel):
    model_key: str
    dataset_params: DatasetParams
    hyperparams: Dict[str, Any]
    test_split: float = 0.2
    random_seed: int = 42

def to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    return obj

@app.get("/")
async def root():
    return {"message": "ML Playground Cloned Backend API is running"}

@app.post("/get_data")
async def get_data(params: DatasetParams):
    try:
        if params.source == "Synthetic":
            X, y = get_synthetic_data(
                dataset_type=params.key, 
                n_samples=params.n_samples, 
                noise=params.noise, 
                random_seed=params.random_seed
            )
            feature_names = ["Feature 0", "Feature 1"]
            n_classes = SYNTHETIC_DATASETS[params.key]["n_classes"]
            class_names = [f"Class {i}" for i in range(n_classes)]
        elif params.source == "Real (sklearn)":
            X, X_vis, y, feature_names, class_names = get_real_dataset(
                dataset_name=params.key,
                feature_indices=tuple(params.feature_indices) if params.feature_indices else (0, 1)
            )
        else:
            raise HTTPException(status_code=400, detail="Unsupported source")

        return {
            "X": to_serializable(X),
            "y": to_serializable(y),
            "feature_names": feature_names,
            "class_names": class_names
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train(params: TrainParams):
    try:
        # 1. Get Data
        dp = params.dataset_params
        if dp.source == "Synthetic":
            X, y = get_synthetic_data(dp.key, dp.n_samples, dp.noise, dp.random_seed)
            class_names = [f"Class {i}" for i in range(SYNTHETIC_DATASETS[dp.key]["n_classes"])]
        else:
            X, _, y, _, class_names = get_real_dataset(dp.key, tuple(dp.feature_indices) if dp.feature_indices else (0,1))

        # 2. Split (Mirroring dataset.py logic)
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=params.test_split, 
            random_state=params.random_seed
        )

        # 3. Build Model
        clf = build_model(params.model_key, params.hyperparams)

        # 4. Train & Evaluate
        result = train_and_evaluate(
            clf, X_train, X_test, y_train, y_test, 
            class_names=class_names
        )

        if result.error:
            raise HTTPException(status_code=400, detail=result.error)

        return to_serializable({
            "metrics": {
                "train_accuracy": result.train_accuracy,
                "train_f1": result.train_f1,
                "train_precision": result.train_precision,
                "train_recall": result.train_recall,
                "test_accuracy": result.test_accuracy,
                "test_f1": result.test_f1,
                "test_precision": result.test_precision,
                "test_recall": result.test_recall,
                "train_time_ms": result.train_time_ms
            },
            "conf_matrix": result.conf_matrix,
            "roc": {
                "auc": result.roc_auc,
                "fpr": result.fpr,
                "tpr": result.tpr
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
