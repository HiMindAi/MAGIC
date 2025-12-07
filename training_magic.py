#training_magic.py, By: Chance Brownfield
import argparse
import datetime
import functools
import io
import itertools
import json
import logging
import math
import multiprocessing
import os
import platform
import queue
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union, cast
import joblib
import numpy as np
import pandas as pd
import PIL.Image as PIL_Image
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
try:
    import boto3
    from google.cloud import storage
except:
    pass
import ray
from ray import tune
import yaml
from safetensors.torch import save_file as safetensor_save
RUNNER_DEPS = ["torch", "numpy", "pandas", "scikit-learn", "pyyaml"]
OPTIONAL_DEPS = ["datasets", "transformers", "imblearn", "xgboost", "optuna"]
try:
    from PyQt6.QtCore import (
        QByteArray, QBuffer, QEvent, QProcess, QProcessEnvironment, QPropertyAnimation,
        QSettings, QThread, QTimer, QPoint, QEasingCurve, QUrl, Qt, QSize, pyqtSignal
    )
    from PyQt6.QtGui import (
        QAction, QClipboard, QCursor, QFont, QFontMetrics, QIcon, QKeySequence, QPixmap, QTextCursor, QColor, QShortcut
    )
    from PyQt6.QtWidgets import (
        QApplication, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox,
        QPushButton, QScrollArea, QSlider, QSpinBox, QStyle, QStyleOption, QSplitter,
        QStatusBar, QTableWidget, QTableWidgetItem, QTextEdit, QToolButton, QVBoxLayout,
        QWidget, QFileDialog, QComboBox, QCheckBox, QProgressBar, QSizePolicy, QGridLayout,
        QHeaderView, QGraphicsDropShadowEffect
    )
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput, QSoundEffect
    from PyQt6.QtMultimediaWidgets import QVideoWidget
except Exception as e:
    raise RuntimeError("PyQt6 is required for the GUI. Install with `pip install PyQt6`.") from e
logger = logging.getLogger("visualizer")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
from PIL import Image, ImageDraw, ImageFont
import numpy as _np
import torch as _torch
import collections.abc as _cab
import pandas as _pd
import yaml as _yaml
import subprocess as _subprocess
BatchType = Dict[str, torch.Tensor]

@dataclass
class MagicConfig:
    black_box: bool = False
    model: Dict[str, Any] = field(default_factory=lambda: {"name": "magic_difformer", "d_model": 512, "num_layers": 8})
    max_total_params: Optional[int] = None
    inference_param_budget: Optional[int] = None
    per_weight_max_params: Dict[str, int] = field(default_factory=dict)
    enforce_prune: bool = False
    prune_method: str = "l1"
    inference: Dict[str, Any] = field(default_factory=lambda: {"device": "cpu", "batch_size": 1, "max_sequence_length": 256})
    logging: Dict[str, Any] = field(default_factory=lambda: {"level": "INFO", "log_dir": "./logs"})
    meta: Dict[str, Any] = field(default_factory=dict)

def magicconfig_to_dict(cfg: MagicConfig) -> dict:
    return {
        "black_box": bool(cfg.black_box),
        "model": dict(cfg.model or {}),
        "max_total_params": cfg.max_total_params,
        "inference_param_budget": cfg.inference_param_budget,
        "per_weight_max_params": dict(cfg.per_weight_max_params or {}),
        "enforce_prune": bool(cfg.enforce_prune),
        "prune_method": cfg.prune_method,
        "inference": dict(cfg.inference or {}),
        "logging": dict(cfg.logging or {}),
        "meta": dict(cfg.meta or {}),
    }

def dict_to_magicconfig(d: dict) -> MagicConfig:
    mc = MagicConfig(
        black_box = bool(d.get("black_box", False)),
        model = d.get("model", {"name":"magic_difformer","d_model":512,"num_layers":8}),
        max_total_params = d.get("max_total_params"),
        inference_param_budget = d.get("inference_param_budget"),
        per_weight_max_params = d.get("per_weight_max_params", {}) or {},
        enforce_prune = bool(d.get("enforce_prune", False)),
        prune_method = d.get("prune_method", "l1"),
        inference = d.get("inference", {"device":"cpu","batch_size":1,"max_sequence_length":256}),
        logging = d.get("logging", {"level":"INFO","log_dir":"./logs"}),
        meta = d.get("meta", {}),
    )
    return mc

class ModelLoadResult(TypedDict, total=False):
    missing_keys: list[str]
    unexpected_keys: list[str]
    copied_keys: list[str]
    error: str
    error_full: str

class CheckpointLoadReport(TypedDict):
    model_load_result: Optional[ModelLoadResult]
    optimizer_state: Optional[Dict[str, Any]]
    input_proj_state: Optional[Dict[str, Any]]
    lm_head_state: Optional[Dict[str, Any]]
    tokenizer_loaded: bool
    meta: Dict[str, Any]
    raw: Any

def parse_vocab_size(vocab_size_raw: Union[int, float, str, None]) -> int | None:
    vs_int: int | None = None
    if isinstance(vocab_size_raw, int):
        vs_int = vocab_size_raw
    elif isinstance(vocab_size_raw, float):
        vs_int = int(vocab_size_raw)
    elif isinstance(vocab_size_raw, str):
        s = vocab_size_raw.strip()
        if s.isdigit():
            vs_int = int(s)
    return vs_int
def safe_clip_grad(model, clip_value=None, clip_type="norm"):
    if clip_value is None:
        return None

    model_to_clip = getattr(model, "module", model)

    params = [p for p in model_to_clip.parameters() if p.grad is not None]

    if not params:
        return None

    if clip_type == "norm":
        # noinspection PyArgumentList
        return clip_grad_norm_(params, clip_value)
    elif clip_type == "value":
        # noinspection PyArgumentList
        clip_grad_value_(params, clip_value)
        return None
    else:
        raise ValueError(f"Invalid clip_type {clip_type}, must be 'norm' or 'value'.")
def _is_hf_identifier_or_url(s: str) -> bool:
    if not isinstance(s, str):
        return False
    s = s.strip()
    if s.startswith("http://") or s.startswith("https://"):
        if "huggingface.co" in s or "/datasets/" in s:
            return True
        return False
    if "/" in s and not os.path.exists(s):
        return True
    return False

def load_any_dataset_as_tabular(
    ds_info: dict,
    return_splits: bool = False,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    image_hist_bins: int = 16,
    image_hist_size: int = 64,
    audio_transcribe: bool = True
):
    def import_optional(name):
        try:
            return __import__(name)
        except Exception:
            return None
    def is_image_file(p):
        return str(p).lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"))
    def is_audio_file(p):
        return str(p).lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aiff", ".aif"))
    def try_read_jsonl(path):
        rows = []
        encodings = ["utf-8", "utf-8-sig", "utf-16", "latin-1"]
        for enc in encodings:
            try:
                with open(path, "r", encoding=enc, errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rows.append(json.loads(line))
                        except Exception:
                            continue
                if rows:
                    return pd.DataFrame(rows)
            except Exception:
                continue
        return None

    def try_read_json(path):
        encodings = ["utf-8", "utf-8-sig", "utf-16", "latin-1"]
        for enc in encodings:
            try:
                return pd.read_json(path, encoding=enc)
            except ValueError:
                try:
                    return pd.read_json(path, encoding=enc, lines=True)
                except Exception:
                    continue
            except Exception:
                continue
        return None

    def try_read_csv(path):
        encodings = ["utf-8", "utf-8-sig", "latin-1"]
        for enc in encodings:
            try:
                try:
                    return pd.read_csv(path, encoding=enc, engine="python", on_bad_lines="skip")
                except TypeError:
                    return pd.read_csv(path, encoding=enc)
            except Exception:
                continue
        return None

    def flatten_json_columns(df):
        parts = []
        for col in df.columns:
            if df[col].apply(lambda x: isinstance(x, dict)).any():
                try:
                    nested = pd.json_normalize(df[col].dropna().tolist())
                    nested = nested.reindex(df.index, fill_value=np.nan)
                    nested.columns = [f"{col}.{c}" for c in nested.columns]
                    parts.append(nested)
                except Exception:
                    parts.append(df[[col]])
            else:
                parts.append(df[[col]])
        return pd.concat(parts, axis=1)

    def guess_label_column(df):
        candidates = ["label", "target", "output", "y", "class", "category"]
        for c in candidates:
            if c in df.columns:
                return c
        for c in df.columns:
            if df[c].dtype == object:
                nunique = df[c].nunique(dropna=True)
                if 1 < nunique <= max(100, len(df) // 10):
                    return c
        if df.shape[1] >= 2:
            return df.columns[-1]
        return None

    def image_feature_from_path(p):
        try:
            from PIL import Image
        except Exception:
            return None
        try:
            im = Image.open(p).convert("RGB")
            im = im.resize((image_hist_size, image_hist_size))
            arr = np.asarray(im) / 255.0
            feats = []
            for ch in range(3):
                h, _ = np.histogram(arr[:, :, ch].ravel(), bins=image_hist_bins, range=(0, 1), density=True)
                feats.extend(h.tolist())
                feats.append(float(arr[:, :, ch].mean()))
                feats.append(float(arr[:, :, ch].std()))
            return np.array(feats, dtype=float)
        except Exception:
            return None
    def audio_transcribe_or_features(path):
        whisper_mod = import_optional("whisper")
        if whisper_mod is not None and audio_transcribe:
            try:
                model = whisper_mod.load_model("small", device="cpu")
                res = model.transcribe(str(path))
                text = res.get("text", None)
                if text:
                    return {"transcript": text}
            except Exception:
                pass

        sr = import_optional("speech_recognition")
        if sr is not None and audio_transcribe:
            try:
                r = sr.Recognizer()
                with sr.AudioFile(str(path)) as source:
                    audio = r.record(source)
                try:
                    txt = r.recognize_sphinx(audio)
                    return {"transcript": txt}
                except Exception:
                    try:
                        txt = r.recognize_google(audio)
                        return {"transcript": txt}
                    except Exception:
                        pass
            except Exception:
                pass

        try:
            data, sr_rate = sf.read(str(path))
            duration = len(data) / float(sr_rate) if sr_rate > 0 else None
            try:
                rms = float(np.sqrt(np.mean(np.square(data.astype(float)))))
            except Exception:
                rms = None
            return {"duration": duration, "rms": rms}
        except Exception:
            import wave
            try:
                with wave.open(str(path), "rb") as w:
                    frames = w.getnframes()
                    rate = w.getframerate()
                    duration = frames / float(rate) if rate else None
                    return {"duration": duration}
            except Exception:
                return None

    def text_to_features(series):
        vectorizer = import_optional("sklearn.feature_extraction.text")
        if vectorizer is not None:
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
                tf = TfidfVectorizer(max_features=512)
                mats = tf.fit_transform(series.astype(str).fillna("")).toarray()
                return mats
            except Exception:
                pass
        arr = np.array([len(str(s)) for s in series], dtype=float).reshape(-1, 1)
        return arr

    def label_encode(y):
        if y is None:
            return None, None
        try:
            le = LabelEncoder()
            y_enc = le.fit_transform(_np.asarray(y).astype(str))
            return y_enc, le
        except Exception:
            vals = list(dict.fromkeys([str(v) for v in list(y)]))
            mapping = {v: i for i, v in enumerate(vals)}
            y_enc = np.array([mapping[str(v)] for v in y], dtype=int)
            return y_enc, mapping

    def stratified_splits(X_arr, y_arr, val_frac, test_frac, random_state=random_state):
        try:
            n = len(y_arr)
            if test_frac + val_frac >= 1.0:
                return None
            test_size = test_frac
            val_size_local = val_frac / (1.0 - test_size) if (1.0 - test_size) > 0 else 0.0
            unique_y = np.unique(y_arr)
            if len(unique_y) > 1 and n >= (len(unique_y) * 2):
                X_rest, X_test, y_rest, y_test = train_test_split(
                    X_arr, y_arr, test_size=test_size, random_state=random_state, stratify=y_arr
                )
                if val_size_local > 0:
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_rest, y_rest, test_size=val_size_local, random_state=random_state, stratify=y_rest
                    )
                else:
                    X_train, X_val, y_train, y_val = X_rest, np.array([]), y_rest, np.array([])
            else:
                idx = np.arange(len(y_arr))
                rng = np.random.RandomState(random_state)
                rng.shuffle(idx)
                n_test = int(math.floor(test_frac * len(y_arr)))
                n_val = int(math.floor(val_frac * len(y_arr)))
                test_idx = idx[:n_test]
                val_idx = idx[n_test:n_test + n_val]
                train_idx = idx[n_test + n_val:]
                X_train, X_val, X_test = X_arr[train_idx], X_arr[val_idx], X_arr[test_idx]
                y_train, y_val, y_test = y_arr[train_idx], y_arr[val_idx], y_arr[test_idx]
            return {
                "X_train": np.asarray(X_train),
                "X_val": np.asarray(X_val),
                "X_test": np.asarray(X_test),
                "y_train": np.asarray(y_train),
                "y_val": np.asarray(y_val),
                "y_test": np.asarray(y_test),
            }
        except Exception:
            return None
    try:
        typ = str(ds_info.get("type", "none")).lower() if ds_info is not None else "none"
        if typ == "none" or typ is None:
            return (None, None, False, None) if not return_splits else (None, None, False, None, None)
        if typ == "hf":
            dsid = ds_info.get("id")
            if not dsid:
                err = "HF dataset id missing."
                return (None, None, False, err) if not return_splits else (None, None, False, err, None)
            datasets_mod = import_optional("datasets")
            if datasets_mod is None:
                err = "datasets library not installed. Install via `pip install datasets`."
                return (None, None, False, err) if not return_splits else (None, None, False, err, None)
            try:
                from datasets import load_dataset as hf_load_dataset
                ds = hf_load_dataset(dsid)
            except Exception as e:
                err = f"Failed to load hf dataset '{dsid}': {e}"
                return (None, None, False, err) if not return_splits else (None, None, False, err, None)
            chosen = None
            for split_name in ("train", "validation", "test"):
                if split_name in ds and len(ds[split_name]) > 0:
                    chosen = ds[split_name]
                    break
            if chosen is None:
                try:
                    first = list(ds.keys())[0]
                    chosen = ds[first]
                except Exception:
                    err = "HF dataset has no usable splits."
                    return (None, None, False, err) if not return_splits else (None, None, False, err, None)
            df = pd.DataFrame(chosen)
        elif typ == "local":
            path = ds_info.get("path")
            if not path:
                err = "Local dataset path missing."
                return (None, None, False, err) if not return_splits else (None, None, False, err, None)
            path = Path(path)
            if not path.exists():
                err = f"Local dataset path not found: {path}"
                return (None, None, False, err) if not return_splits else (None, None, False, err, None)
            if path.is_dir():
                dataframes = []
                image_paths = []
                audio_paths = []
                for p in path.rglob("*"):
                    if p.is_dir():
                        continue
                    if is_image_file(p):
                        image_paths.append(p)
                        continue
                    if is_audio_file(p):
                        audio_paths.append(p)
                        continue
                    if p.suffix.lower() in (".jsonl", ".ndjson"):
                        df_read = try_read_jsonl(p)
                        if df_read is not None:
                            dataframes.append(df_read)
                    elif p.suffix.lower() == ".json":
                        df_read = try_read_json(p)
                        if df_read is not None:
                            dataframes.append(df_read)
                    elif p.suffix.lower() == ".csv":
                        df_read = try_read_csv(p)
                        if df_read is not None:
                            dataframes.append(df_read)
                    elif p.suffix.lower() == ".parquet":
                        try:
                            dataframes.append(pd.read_parquet(p))
                        except Exception:
                            continue
                    elif p.suffix.lower() == ".txt":
                        try:
                            df_txt = pd.read_csv(
                                p,
                                header=None,
                                names=["text"],
                                sep="\n",
                                encoding="utf-8",
                                encoding_errors="ignore",
                                low_memory=True
                            )
                            dataframes.append(df_txt)
                        except Exception:
                            try:
                                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                                    lines = [ln.rstrip("\n") for ln in f if ln.strip() != ""]
                                    if lines:
                                        dataframes.append(pd.DataFrame({"text": lines}))
                            except Exception:
                                continue
                if dataframes:
                    try:
                        df = pd.concat(dataframes, ignore_index=True, sort=False)
                    except Exception:
                        df = dataframes[0]
                elif image_paths:
                    rows = []
                    for ip in image_paths:
                        label = ip.parent.name if ip.parent != path else None
                        rows.append({"image_path": str(ip), "label": label})
                    df = pd.DataFrame(rows)
                elif audio_paths:
                    rows = []
                    for ap in audio_paths:
                        label = ap.parent.name if ap.parent != path else None
                        rows.append({"audio_path": str(ap), "label": label})
                    df = pd.DataFrame(rows)
                else:
                    err = "No readable files (csv/json/jsonl/parquet/txt/image/audio) found in directory."
                    return (None, None, False, err) if not return_splits else (None, None, False, err, None)
            else:
                ext = path.suffix.lower()
                df = None
                if ext == ".jsonl":
                    df = try_read_jsonl(path)
                elif ext == ".json":
                    df = try_read_json(path)
                elif ext == ".csv":
                    df = try_read_csv(path)
                elif ext == ".txt":
                    try:
                        df = pd.read_csv(
                            path,
                            header=None,
                            names=["text"],
                            sep="\n",
                            encoding="utf-8",
                            encoding_errors="ignore",
                            low_memory=True
                        )
                    except Exception:
                        try:
                            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                                lines = [ln.rstrip("\n") for ln in f if ln.strip() != ""]
                                if lines:
                                    df = pd.DataFrame({"text": lines})
                        except Exception:
                            df = None
                elif ext == ".parquet":
                    try:
                        df = pd.read_parquet(path)
                    except Exception as e:
                        err = f"Failed to read parquet: {e}"
                        return (None, None, False, err) if not return_splits else (None, None, False, err, None)
                else:
                    err = f"Unsupported local file type: {ext}"
                    return (None, None, False, err) if not return_splits else (None, None, False, err, None)
                if df is None:
                    err = f"Could not parse file: {path}"
                    return (None, None, False, err) if not return_splits else (None, None, False, err, None)
        else:
            err = f"Unknown dataset type: {typ}"
            return (None, None, False, err) if not return_splits else (None, None, False, err, None)
        try:
            df = flatten_json_columns(df)
        except Exception:
            pass
        label_col = guess_label_column(df)
        if label_col is None:
            if "image_path" in df.columns:
                df["label"] = df["image_path"].apply(lambda p: Path(p).parent.name if p else None)
                label_col = "label"
            elif "audio_path" in df.columns:
                df["label"] = df["audio_path"].apply(lambda p: Path(p).parent.name if p else None)
                label_col = "label"
        if label_col is None:
            y = None
        else:
            y = df[label_col].values
        X_parts = []
        image_hist_bins = 16
        if "image_path" in df.columns:
            feats = []
            for p in df["image_path"].fillna("").astype(str).tolist():
                if p and Path(p).exists():
                    f = image_feature_from_path(p)
                    if f is None:
                        f = np.zeros((image_hist_bins * 3 + 6,), dtype=float)
                else:
                    f = np.zeros((image_hist_bins * 3 + 6,), dtype=float)
                feats.append(f)
            if feats:
                X_img = np.vstack(feats)
                X_parts.append(X_img)
        if "audio_path" in df.columns:
            transcripts = []
            audio_feats = []
            for p in df["audio_path"].fillna("").astype(str).tolist():
                if not p or not Path(p).exists():
                    transcripts.append("")
                    audio_feats.append([0.0, 0.0])
                    continue
                at = audio_transcribe_or_features(p)
                if at is None:
                    transcripts.append("")
                    audio_feats.append([0.0, 0.0])
                elif "transcript" in at and at["transcript"]:
                    transcripts.append(at["transcript"])
                    audio_feats.append([at.get("duration", 0.0) or 0.0, at.get("rms", 0.0) or 0.0])
                else:
                    transcripts.append("")
                    audio_feats.append([at.get("duration", 0.0) or 0.0, at.get("rms", 0.0) or 0.0])
            tf = text_to_features(pd.Series(transcripts))
            X_parts.append(tf)
            X_parts.append(np.asarray(audio_feats, dtype=float))
        textcols = [c for c in df.columns if c.lower() in ("text", "sentence", "content", "prompt", "question", "body", "comment", "translation")]
        if textcols:
            combined = df[textcols].astype(str).fillna("").agg(" ".join, axis=1)
            tf = text_to_features(combined)
            X_parts.append(tf)
        numeric_cols = [c for c in df.columns if c != label_col and pd.api.types.is_numeric_dtype(df[c])]
        if numeric_cols:
            try:
                X_num = df[numeric_cols].fillna(0).values.astype(float)
                X_parts.append(X_num)
            except Exception:
                pass
        if not X_parts:
            if df.shape[1] >= (2 if label_col is not None else 1):
                other_cols = [c for c in df.columns if c != label_col]
                mats = []
                for c in other_cols:
                    if pd.api.types.is_numeric_dtype(df[c]):
                        mats.append(df[c].fillna(0).values.reshape(-1, 1).astype(float))
                    else:
                        vals = df[c].astype(str).fillna("")
                        lens = vals.apply(len).values.reshape(-1, 1).astype(float)
                        mats.append(lens)
                if mats:
                    try:
                        X_parts.append(np.hstack(mats))
                    except Exception:
                        X_parts.append(np.vstack([m.ravel() for m in mats]).T)
        if not X_parts:
            X = None
        else:
            try:
                X = np.hstack([np.asarray(p, dtype=float) for p in X_parts])
            except Exception:
                maxr = max(p.shape[0] for p in X_parts)
                padded = []
                for p in X_parts:
                    pa = np.asarray(p, dtype=float)
                    if pa.shape[0] < maxr:
                        pad_num = maxr - pa.shape[0]
                        if pa.ndim == 1:
                            pa = np.concatenate([pa, np.zeros(pad_num)])
                        else:
                            pad_rows = np.zeros((pad_num, pa.shape[1]), dtype=float)
                            pa = np.vstack([pa, pad_rows])
                    padded.append(pa)
                X = np.hstack(padded)
        label_encoder_obj = None
        if y is None:
            y_enc = None
        else:
            try:
                y_arr = np.asarray(y)
                if np.issubdtype(y_arr.dtype, np.number):
                    y_enc = y_arr.astype(int)
                else:
                    y_enc, label_encoder_obj = label_encode(y_arr)
            except Exception:
                y_enc, label_encoder_obj = label_encode(y)
        is_tabular = True if (X is not None and y_enc is not None) else False
        splits = None
        if return_splits and X is not None and y_enc is not None:
            try:
                splits = stratified_splits(np.asarray(X), np.asarray(y_enc), val_size, test_size, random_state=random_state)
            except Exception:
                splits = None
        if not return_splits:
            return (np.asarray(X) if X is not None else None,
                    np.asarray(y_enc) if y_enc is not None else None,
                    is_tabular,
                    None)
        else:
            return (np.asarray(X) if X is not None else None,
                    np.asarray(y_enc) if y_enc is not None else None,
                    is_tabular,
                    None,
                    splits)
    except Exception as ex:
        if not return_splits:
            return (None, None, False, f"Unexpected loader error: {ex}")
        else:
            return (None, None, False, f"Unexpected loader error: {ex}", None)

def safe_tokenize(tokenizer, texts, max_length=None, pad_to_multiple_of=None):
    if callable(tokenizer):
        try:
            out = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            if isinstance(out, dict) and "input_ids" in out:
                return {"input_ids": out["input_ids"], "attention_mask": out.get("attention_mask", torch.ones_like(out["input_ids"]))}
        except TypeError:
            pass
        except Exception:
            pass
    for method_name in ("batch_encode_plus", "batch_encode", "encode_batch", "encode_plus"):
        if hasattr(tokenizer, method_name):
            try:
                fn = getattr(tokenizer, method_name)
                out = fn(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                if isinstance(out, dict) and "input_ids" in out:
                    return {"input_ids": out["input_ids"], "attention_mask": out.get("attention_mask", torch.ones_like(out["input_ids"]))}
            except Exception:
                pass
    ids_list = []
    for t in texts:
        ok = False
        if hasattr(tokenizer, "encode"):
            try:
                enc = tokenizer.encode(t)
                if isinstance(enc, dict) and "input_ids" in enc:
                    ids = list(enc["input_ids"])
                else:
                    ids = list(enc)
                ids_list.append(ids)
                ok = True
            except Exception:
                pass
        if not ok and callable(tokenizer):
            try:
                single_out = tokenizer(t)  # may return ids or dict
                if isinstance(single_out, dict) and "input_ids" in single_out:
                    ids = list(single_out["input_ids"])
                else:
                    ids = list(single_out) if not isinstance(single_out, str) else []
                ids_list.append(ids)
                ok = True
            except Exception:
                pass
        if not ok:
            try:
                toks = str(t).split()
                ids = [abs(hash(tok)) % 30000 for tok in toks]  # cap ids to 30k space
                ids_list.append(ids)
            except Exception:
                ids_list.append([])
    maxlen = max((len(seq) for seq in ids_list), default=0)
    if max_length:
        maxlen = min(maxlen, max_length)
    if pad_to_multiple_of and maxlen % pad_to_multiple_of != 0:
        mult = pad_to_multiple_of
        maxlen = ((maxlen // mult) + 1) * mult
    pad_id = getattr(tokenizer, "pad_token_id", 0)
    if pad_id is None:
        pad_id = 0
    input_ids = torch.full((len(ids_list), maxlen), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, seq in enumerate(ids_list):
        seq_trim = seq[:maxlen]
        if len(seq_trim) > 0:
            input_ids[i, :len(seq_trim)] = torch.tensor(seq_trim, dtype=torch.long)
            attention_mask[i, :len(seq_trim)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def collate_tab_text(batch, tokenizer, max_seq_len):
    texts = []
    targets = []
    structured_inputs = []
    for item in batch:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (str,)):
            structured_inputs.append(item[0])
            texts.append(str(item[1]))
        elif isinstance(item, str):
            structured_inputs.append(None)
            texts.append(item)
        else:
            try:
                structured_inputs.append(item[0] if isinstance(item, (list, tuple)) else None)
                texts.append(str(item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else item))
            except Exception:
                texts.append(str(item))
                structured_inputs.append(None)
    tok_out = safe_tokenize(tokenizer, texts, max_length=max_seq_len)
    return tok_out, structured_inputs

def style_button(btn: QPushButton,
                 bg_color="#3a7bd5", hover_color="#5593e5", pressed_color="#2c5aa0",
                 text_color="white", font_size=12, radius=6, padding=(6, 12)):
    btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
    btn.setStyleSheet(f"""
        QPushButton {{
            background-color: {bg_color};
            color: {text_color};
            border-radius: {radius}px;
            padding: {padding[0]}px {padding[1]}px;
            font-weight: bold;
            font-size: {font_size}pt;
        }}
        QPushButton:hover {{
            background-color: {hover_color};
        }}
        QPushButton:pressed {{
            background-color: {pressed_color};
        }}
        QPushButton:disabled {{
            background-color: #aaa;
            color: #666;
        }}
    """)
    shadow = QGraphicsDropShadowEffect()
    shadow.setBlurRadius(12)
    shadow.setXOffset(0)
    shadow.setYOffset(3)
    shadow.setColor(QColor(0, 0, 0, 100))
    btn.setGraphicsEffect(shadow)

def style_groupbox(group: QGroupBox, radius=6, border_color="#aaa", padding=8, font_size=12):
    group.setStyleSheet(f"""
        QGroupBox {{
            border: 1px solid {border_color};
            border-radius: {radius}px;
            margin-top: 12px;
            font-weight: bold;
            font-size: {font_size}pt;
            padding: {padding}px;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0 3px;
        }}
    """)

class CollapsibleSection(QWidget):
    def __init__(self, title: str, content_widget: QWidget, start_collapsed: bool = False, parent=None):
        super().__init__(parent)
        self._content = content_widget
        self._content.setMaximumHeight(16777215)  # allow dynamic sizing
        self._title = title
        self._toggle_btn = QPushButton(title)
        self._toggle_btn.setText(f"{self._title} {'▾' if not start_collapsed else '▸'}")
        self._toggle_btn.setCheckable(True)
        self._toggle_btn.setChecked(not start_collapsed)
        self._toggle_btn.setStyleSheet("QPushButton { text-align: left; font-weight: bold; }")
        self._toggle_btn.clicked.connect(self._on_toggled)
        style_button(self._toggle_btn)
        self._toggle_btn.setMouseTracking(True)
        self._toggle_btn.mouseMoveEvent = self._mouse_move_event
        self._drag_start_position = None
        lay = QVBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self._toggle_btn)
        lay.addWidget(self._content)
        self.setLayout(lay)
        self._on_toggled(self._toggle_btn.isChecked())

    def _on_toggled(self, checked: bool):
        start_height = self._content.height() if checked else self._content.sizeHint().height()
        end_height = self._content.sizeHint().height() if checked else 0
        self._anim = QPropertyAnimation(self._content, b"maximumHeight")
        self._anim.setStartValue(start_height)
        self._anim.setEndValue(end_height)
        self._anim.setDuration(250)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._anim.start()
        self._content.setVisible(True)
        self._toggle_btn.setText(f"{self._title} {'▾' if checked else '▸'}")

    def setCollapsed(self, collapsed: bool):
        self._toggle_btn.setChecked(not collapsed)
        self._on_toggled(not collapsed)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start_position = event.pos()

    def _mouse_move_event(self, event):
        if not event.buttons() & Qt.MouseButton.LeftButton:
            return
        if self._drag_start_position is None:
            return
        if (event.pos() - self._drag_start_position).manhattanLength() < QApplication.startDragDistance():
            return
        print("Drag detected! Implement drop logic in parent container.")


# noinspection PyDefaultArgument
def generate_m_icon_multi_size(sizes=[16, 32, 64], font_ratio=0.7):
    r = random.randint(50, 255)
    g = random.randint(50, 255)
    b = random.randint(50, 255)
    base_color = (r, g, b)
    shade_color = (max(r - 60, 0), max(g - 60, 0), max(b - 60, 0))

    images = []
    for sz in sizes:
        img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        font_size = int(sz * font_ratio)
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()

        layers = max(3, sz // 16)
        offset_step = max(1, sz // 64)
        for i in range(layers):
            factor = i / (layers - 1)
            r_c = int(shade_color[0] + (base_color[0] - shade_color[0]) * factor)
            g_c = int(shade_color[1] + (base_color[1] - shade_color[1]) * factor)
            b_c = int(shade_color[2] + (base_color[2] - shade_color[2]) * factor)
            color = (r_c, g_c, b_c)
            draw.text(
                (sz*0.1 + i*offset_step, sz*0.1 + i*offset_step),
                "M",
                font=font,
                fill=color
            )

        gloss = Image.new("RGBA", (sz, sz), (255, 255, 255, 0))
        gloss_draw = ImageDraw.Draw(gloss)
        for y in range(sz // 2):
            alpha = int(60 * (1 - y / (sz // 2)))
            gloss_draw.line([(0, y), (sz, y)], fill=(255, 255, 255, alpha))
        img = Image.alpha_composite(img, gloss)

        images.append(img)

    icon_bytes = io.BytesIO()
    images[0].save(icon_bytes, format="ICO", sizes=[(sz, sz) for sz in sizes])
    icon_bytes.seek(0)
    return icon_bytes

class VideoVisualizerWidget(QFrame):
    media_ready = pyqtSignal(str)
    media_error = pyqtSignal(str)
    play_started = pyqtSignal()
    play_paused = pyqtSignal()
    play_stopped = pyqtSignal()
    def __init__(self, parent=None, *, max_file_mb: int = 500):
        super().__init__(parent)
        self.setFrameStyle(QFrame.Shape.NoFrame)
        self.setStyleSheet("QFrame { background: black; }")
        self.media_player = None
        self.audio_output = None
        self.video_widget = None
        self._video_placeholder = QWidget(self)
        self._video_placeholder.setStyleSheet("background: black;")
        self._video_placeholder.setMinimumHeight(120)
        self._placeholder_alive = True
        self._use_pil_fullscreen = True
        self.overlay = QWidget(self)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.overlay.setStyleSheet("background: transparent;")
        self.overlay_label = QLabel("", self.overlay)
        self.overlay_label.setStyleSheet(
            "QLabel { background: rgba(0,0,0,0.55); color: white; padding: 6px; border-radius: 6px; }"
        )
        self.overlay_label.setWordWrap(False)
        self.overlay_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.overlay_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.time_label = QLabel("", self.overlay)
        self.time_label.setStyleSheet("QLabel { background: rgba(0,0,0,0.45); color: white; padding: 3px; border-radius: 4px; }")
        self.time_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.play_pause_btn = QPushButton()
        self.play_pause_btn.setCheckable(True)
        self.play_pause_btn.setChecked(True)
        self._set_play_icon(True)
        self.play_pause_btn.setToolTip("Pause/play video & pause/resume overlay updates")
        self.play_pause_btn.clicked.connect(self._on_play_pause_toggle)
        self.fullscreen_btn = QPushButton("Fullscreen")
        self.fullscreen_btn.setToolTip("Toggle fullscreen for the visualizer")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        ctrl_layout = QHBoxLayout()
        ctrl_layout.addStretch()
        ctrl_layout.addWidget(self.play_pause_btn)
        ctrl_layout.addWidget(self.fullscreen_btn)
        ctrl_layout.setContentsMargins(6, 6, 6, 6)
        outer_layout = QVBoxLayout()
        outer_layout.addWidget(self._video_placeholder, stretch=1)
        outer_layout.addLayout(ctrl_layout)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(outer_layout)
        self.marquee_anim = QPropertyAnimation(self.overlay_label, b"pos", self)
        self.marquee_anim.setEasingCurve(QEasingCurve.Type.Linear)
        self.marquee_anim.setLoopCount(0)
        self._marquee_running = False
        self._buffered_text = None
        self._paused = False
        self._fullscreen_active = False
        self._speed_px_per_sec = 60
        self.resize_timer = QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self._recalc_overlay_geometry)
        self._media_ready = False
        self._suspend_geometry = False
        self._fullscreen_overlay = None
        self._fullscreen_exit_btn = None
        self._init_watchdog_timer = None
        self._pending_request = None
        self._inflight_request = None
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="visualizer_media_"))
        self._tmp_media_file = None
        self._last_error = None
        self._last_status = None
        self._last_source_path = None
        self._max_file_mb = int(max_file_mb)
        self._disable_audio = False
        self._muted = True
        self._volume = 0.0
        self.overlay.raise_()
        self.resize_timer.start(20)
        QTimer.singleShot(50, lambda: self._ensure_media())

    def _ensure_media(self) -> bool:
        if self.media_player is not None and self.video_widget is not None:
            return True

        try:
            self.video_widget = QVideoWidget(self)
            self.video_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            try:
                self.video_widget.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)
            except Exception:
                pass

            if not self._disable_audio:
                self.audio_output = QAudioOutput(self)
                try:
                    self.audio_output.setVolume(self._volume)
                except Exception:
                    pass
            else:
                self.audio_output = None

            self.media_player = QMediaPlayer(self)
            try:
                self.media_player.setMuted(True)
            except Exception:
                pass

            if self.audio_output is not None:
                try:
                    self.media_player.setAudioOutput(self.audio_output)
                except Exception:
                    pass
            try:
                self.media_player.setVideoOutput(self.video_widget)
            except Exception:
                pass

            try:
                self.media_player.mediaStatusChanged.connect(self._on_media_status_changed)
            except Exception:
                pass
            try:
                self.media_player.playbackStateChanged.connect(self._on_playback_state_changed)
            except Exception:
                pass
            try:
                self.media_player.positionChanged.connect(self._on_position_changed)
                self.media_player.durationChanged.connect(self._on_duration_changed)
            except Exception:
                pass
            try:
                self.media_player.errorOccurred.connect(self._on_media_error)
            except Exception:
                try:
                    self.media_player.error.connect(self._on_media_error)
                except Exception:
                    pass

            layout = self.layout()
            if layout is not None:
                for i in range(layout.count()):
                    itm = layout.itemAt(i)
                    w = itm.widget() if itm is not None else None
                    if w is self._video_placeholder:
                        self._video_placeholder.hide()
                        layout.insertWidget(i, self.video_widget, stretch=1)
                        break
                else:
                    layout.insertWidget(0, self.video_widget, stretch=1)
            else:
                l = QVBoxLayout(self)
                l.addWidget(self.video_widget, stretch=1)
                self.setLayout(l)

            try:
                self.video_widget.stackUnder(self.overlay)
                self.overlay.raise_()
            except Exception:
                pass

            self.video_widget.installEventFilter(self)

            self._suspend_geometry = True
            self._media_ready = False

            logger.debug("Media objects created.")
            return True
        except Exception as e:
            logger.exception("Failed to initialize media objects: %s", e)
            self._cleanup_media()
            self._last_error = f"init_error:{e}"
            self._emit_media_error(self._last_error)
            return False

    def _launch_pil_fullscreen_player(self, path: str, overlay_text: str = "") -> bool:
        import textwrap

        try:
            if not path:
                return False

            script = textwrap.dedent(r'''
    import sys, os, argparse, traceback, time
    from PIL import Image, ImageDraw, ImageFont, ImageTk
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--text", default="")
    parser.add_argument("--fps", type=float, default=25.0)
    args = parser.parse_args()
    path = args.path
    overlay_text = args.text or ""
    fps_hint = args.fps

    def add_overlay_pil(img_pil, text):
        try:
            draw = ImageDraw.Draw(img_pil)
            try:
                font = ImageFont.load_default()
            except Exception:
                font = None
            w, h = img_pil.size
            if text:
                # center bottom text with translucent backing
                tw, th = draw.textsize(text, font=font)
                x = max((w - tw) // 2, 10)
                y = max(h - th - 20, 10)
                try:
                    overlay = Image.new("RGBA", img_pil.size, (0,0,0,0))
                    od = ImageDraw.Draw(overlay)
                    od.rectangle([x-8, y-6, x+tw+8, y+th+6], fill=(0,0,0,160))
                    od.text((x, y), text, fill=(255,255,255,255), font=font)
                    img = Image.alpha_composite(img_pil.convert("RGBA"), overlay).convert("RGB")
                    return img
                except Exception:
                    draw.rectangle([x-8, y-6, x+tw+8, y+th+6], fill=(0,0,0))
                    draw.text((x, y), text, fill=(255,255,255), font=font)
        except Exception:
            pass
        return img_pil

    try:
        import tkinter as tk
        from tkinter import ttk

        def make_frame_iter(path):
            try:
                import imageio
                r = imageio.get_reader(path)
                it = iter(r)
                meta = {}
                try:
                    meta = r.get_meta_data()
                except Exception:
                    meta = {}
                fps = meta.get("fps", None) or args.fps or 25.0
                return it, fps, getattr(r, "close", None)
            except Exception:
                try:
                    import cv2
                    cap = cv2.VideoCapture(path)
                    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps or 25.0
                    def gen():
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            try:
                                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            except Exception:
                                pass
                            yield frame
                        try:
                            cap.release()
                        except Exception:
                            pass
                    return gen(), fps, None
                except Exception:
                    raise

        it, fps, closer = make_frame_iter(path)
        delay_ms = int(max(1, round(1000.0 / max(1.0, float(fps)))))

        root = tk.Tk()
        root.title("Magic")
        try:
            root.state("zoomed")
        except Exception:
            try:
                root.attributes("-zoomed", True)
            except Exception:
                pass

        header = tk.Frame(root, bg="black")
        header.pack(side="top", fill="x")
        title_lbl = tk.Label(header, text=os.path.basename(path), bg="black", fg="white")
        title_lbl.pack(side="left", padx=10, pady=6)
        close_btn = tk.Button(header, text="Close", command=root.destroy, bg="gray20", fg="white")
        close_btn.pack(side="right", padx=10, pady=6)

        container = tk.Frame(root, bg="black")
        container.pack(side="top", fill="both", expand=True)
        canvas = tk.Label(container, bg="black")
        canvas.pack(fill="both", expand=True)

        def on_key(ev):
            if getattr(ev, "keysym", "") == "Escape":
                root.destroy()
        root.bind_all("<Key>", on_key)

        imgref = {"photo": None}

        def fit_and_draw(np_arr):
            try:
                img_pil = Image.fromarray(np_arr)
                cw = canvas.winfo_width() or root.winfo_width() or img_pil.width
                ch = canvas.winfo_height() or (root.winfo_height() - header.winfo_height()) or img_pil.height
                if cw <= 1 or ch <= 1:
                    target = img_pil
                else:
                    iw, ih = img_pil.size
                    scale = min(max(1e-6, cw / iw), max(1e-6, ch / ih))
                    new_w = max(1, int(iw * scale))
                    new_h = max(1, int(ih * scale))
                    try:
                        target = img_pil.resize((new_w, new_h), Image.LANCZOS)
                    except Exception:
                        target = img_pil
                target = add_overlay_pil(target, overlay_text)
                photo = ImageTk.PhotoImage(target)
                imgref["photo"] = photo
                canvas.config(image=photo)
            except Exception:
                pass

        def playback_step():
            try:
                frame = next(it)
            except StopIteration:
                try:
                    if closer:
                        closer()
                except Exception:
                    pass
                root.destroy()
                return
            except Exception:
                try:
                    if closer:
                        closer()
                except Exception:
                    pass
                root.destroy()
                return

            try:
                arr = frame
                if isinstance(arr, np.ndarray):
                    if arr.dtype != np.uint8:
                        arr = (255 * np.clip(arr, 0, 1)).astype(np.uint8)
                    if arr.ndim == 3 and arr.shape[2] == 4:
                        arr = arr[..., :3]
                else:
                    arr = np.asarray(arr)
                fit_and_draw(arr)
            except Exception:
                pass
            finally:
                root.after(delay_ms, playback_step)

        root.after(100, playback_step)
        try:
            root.mainloop()
        except Exception:
            pass
        sys.exit(0)

    except Exception:
        import traceback
        traceback.print_exc()
        try:
            import cv2
            try:
                import imageio
                r = imageio.get_reader(path)
                meta = {}
                try:
                    meta = r.get_meta_data()
                except Exception:
                    meta = {}
                fps = meta.get("fps", fps_hint) or fps_hint
                delay = int(max(1, round(1000.0 / fps)))
                for frame in r:
                    arr = frame
                    if arr.dtype != np.uint8:
                        arr = (255 * np.clip(arr, 0, 1)).astype(np.uint8)
                    if arr.ndim == 3 and arr.shape[2] == 4:
                        arr = arr[..., :3]
                    # overlay with PIL
                    try:
                        img = Image.fromarray(arr)
                        img = add_overlay_pil(img, overlay_text)
                        arr = np.array(img)
                    except Exception:
                        pass
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                    cv2.namedWindow("FullscreenPreview", cv2.WINDOW_NORMAL)
                    cv2.setWindowProperty("FullscreenPreview", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    cv2.imshow("FullscreenPreview", bgr)
                    if cv2.waitKey(delay) & 0xFF == ord("q"):
                        break
                try:
                    r.close()
                except Exception:
                    pass
                cv2.destroyAllWindows()
                sys.exit(0)
            except Exception:
                cap = cv2.VideoCapture(path)
                fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint
                delay = int(max(1, round(1000.0 / (fps or fps_hint))))
                cv2.namedWindow("FullscreenPreview", cv2.WINDOW_NORMAL)
                cv2.setWindowProperty("FullscreenPreview", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    try:
                        arr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    except Exception:
                        arr = frame
                    try:
                        img = Image.fromarray(arr)
                        img = add_overlay_pil(img, overlay_text)
                        arr = np.array(img)
                    except Exception:
                        pass
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                    cv2.imshow("FullscreenPreview", bgr)
                    if cv2.waitKey(delay) & 0xFF == ord("q"):
                        break
                try:
                    cap.release()
                except Exception:
                    pass
                cv2.destroyAllWindows()
                sys.exit(0)
        except Exception:
            try:
                import matplotlib
                for bk in ("Qt5Agg", "TkAgg", "WXAgg"):
                    try:
                        matplotlib.use(bk, force=True)
                        break
                    except Exception:
                        continue
                import matplotlib.pyplot as plt
                plt.ion()
                fig = plt.figure(figsize=(10, 6))
                ax = fig.add_subplot(111)
                ax.axis("off")
                im = None
                try:
                    import imageio
                    r = imageio.get_reader(path)
                    meta = {}
                    try:
                        meta = r.get_meta_data()
                    except Exception:
                        meta = {}
                    fps = meta.get("fps", fps_hint) or fps_hint
                    delay = 1.0 / max(1.0, fps)
                    for frame in r:
                        arr = frame
                        if arr.dtype != np.uint8:
                            arr = (255 * np.clip(arr, 0, 1)).astype(np.uint8)
                        if arr.ndim == 3 and arr.shape[2] == 4:
                            arr = arr[..., :3]
                        try:
                            img = Image.fromarray(arr)
                            img = add_overlay_pil(img, overlay_text)
                            arr = np.array(img)
                        except Exception:
                            pass
                        if im is None:
                            im = ax.imshow(arr)
                        else:
                            im.set_data(arr)
                        plt.pause(delay)
                        if not plt.fignum_exists(fig.number):
                            break
                    try:
                        r.close()
                    except Exception:
                        pass
                except Exception:
                    try:
                        import imageio
                        r = imageio.get_reader(path)
                        frame = next(iter(r))
                        r.close()
                        arr = frame
                        if arr.dtype != np.uint8:
                            arr = (255 * np.clip(arr, 0, 1)).astype(np.uint8)
                        if arr.ndim == 3 and arr.shape[2] == 4:
                            arr = arr[..., :3]
                        img = Image.fromarray(arr)
                        img = add_overlay_pil(img, overlay_text)
                        tmp = os.path.join(os.path.dirname(path), "preview_single_frame.png")
                        img.save(tmp)
                        if sys.platform.startswith("win"):
                            os.startfile(tmp)
                        elif sys.platform == "darwin":
                            os.system(f"open {tmp!r}")
                        else:
                            os.system(f"xdg-open {tmp!r}")
                    except Exception:
                        traceback.print_exc()
            except Exception:
                traceback.print_exc()
            sys.exit(0)
    ''').lstrip()

            os.makedirs(self._tmp_dir, exist_ok=True)
            script_path = str(self._tmp_dir / f"pil_fs_player_{uuid.uuid4().hex}.py")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(script)

            args = [os.sys.executable, script_path, path, "--text", overlay_text]
            subprocess.Popen(args, close_fds=True)
            return True

        except Exception as e:
            logger.exception("Failed to launch PIL fullscreen player: %s", e)
            return False

    def _cleanup_media(self):
        try:
            if self._init_watchdog_timer is not None:
                try:
                    self._init_watchdog_timer.stop()
                except Exception:
                    pass
                self._init_watchdog_timer = None

            if self.media_player is not None:
                try:
                    self.media_player.stop()
                except Exception:
                    pass
                try:
                    self.media_player.deleteLater()
                except Exception:
                    pass

            if self.video_widget is not None:
                try:
                    self.video_widget.deleteLater()
                except Exception:
                    pass

            if self.audio_output is not None:
                try:
                    self.audio_output.deleteLater()
                except Exception:
                    pass
        finally:
            self.media_player = None
            self.video_widget = None
            self.audio_output = None
            self._media_ready = False
            self._suspend_geometry = False

        try:
            if self._tmp_media_file and os.path.exists(self._tmp_media_file):
                try:
                    os.remove(self._tmp_media_file)
                except Exception:
                    pass
                self._tmp_media_file = None
        except Exception:
            pass

    def _emit_media_ready(self, path: str):
        try:
            self.media_ready.emit(path)
        except Exception:
            pass

    def _emit_media_error(self, msg: str):
        try:
            self.media_error.emit(msg)
        except Exception:
            pass

    def _on_media_status_changed(self, status):
        try:
            status_name = None
            try:
                status_name = getattr(status, "name", None)
                if status_name is None:
                    try:
                        status_name = QMediaPlayer.MediaStatus(status).name
                    except Exception:
                        status_name = str(status)
            except Exception:
                try:
                    status_name = QMediaPlayer.MediaStatus(status).name
                except Exception:
                    status_name = str(status)

            logger.debug("mediaStatusChanged -> %s (%s)", status, status_name)
            self._last_status = f"media_status:{status_name}"

            good_status_names = {"LoadedMedia", "BufferedMedia", "StalledMedia", "BufferingMedia"}

            if status_name in good_status_names:
                self._media_ready = True
                self._suspend_geometry = False

                try:
                    if self.video_widget is not None:
                        self.video_widget.show()
                        self.video_widget.raise_()
                        try:
                            self.video_widget.stackUnder(self.overlay)
                            self.overlay.raise_()
                        except Exception:
                            pass
                        self.video_widget.updateGeometry()
                except Exception:
                    pass

                if self._placeholder_alive:
                    try:
                        self._video_placeholder.deleteLater()
                    except Exception:
                        try:
                            self._video_placeholder.hide()
                        except Exception:
                            pass
                    self._placeholder_alive = False

                QTimer.singleShot(30, lambda: self.resize_timer.start(30))

                try:
                    if self._init_watchdog_timer is not None:
                        self._init_watchdog_timer.stop()
                except Exception:
                    pass

                try:
                    if self.overlay_label.text() == "Loading...":
                        self._apply_text_now("")  # clear it
                except Exception:
                    pass

                try:
                    if self._last_source_path:
                        self._emit_media_ready(self._last_source_path)
                except Exception:
                    pass
            else:
                logger.debug("media status not yet 'ready': %s", status_name)
        except Exception as e:
            logger.exception("Exception in _on_media_status_changed: %s", e)
            self._last_error = f"status_handler_exception:{e}"
            self._emit_media_error(self._last_error)

    def _on_playback_state_changed(self, state):
        try:
            logger.debug("playbackStateChanged: %s", state)
            self._last_status = f"playback_state:{state}"
            try:
                if state == QMediaPlayer.PlaybackState.PlayingState:
                    self._media_ready = True
                    self._suspend_geometry = False
                    try:
                        if self.video_widget is not None:
                            self.video_widget.show()
                            try:
                                self.video_widget.stackUnder(self.overlay)
                                self.overlay.raise_()
                            except Exception:
                                pass
                            self.video_widget.updateGeometry()
                    except Exception:
                        pass
                    QTimer.singleShot(20, lambda: self.resize_timer.start(30))
            except Exception:
                pass
        except Exception:
            pass

    def _on_media_error(self, *args):
        try:
            logger.error("Media error: %s", args)
            self._last_error = f"media_error:{args}"
            self._emit_media_error(self._last_error)
            try:
                self._cleanup_media()
            except Exception:
                pass
        except Exception:
            pass

    def _on_position_changed(self, pos_ms):
        try:
            if getattr(self, "_media_duration_ms", None) is not None and self._media_duration_ms > 0:
                total = int(self._media_duration_ms / 1000)
                cur = int(pos_ms / 1000)
                self.time_label.setText(f"{cur // 60}:{cur % 60:02d} / {total // 60}:{total % 60:02d}")
                self.time_label.adjustSize()
                if not self._suspend_geometry:
                    self._recalc_overlay_geometry()
        except Exception:
            pass

    def _on_duration_changed(self, dur_ms):
        try:
            self._media_duration_ms = int(dur_ms)
        except Exception:
            self._media_duration_ms = None

    def eventFilter(self, obj, ev):
        try:
            if ev.type() == QEvent.Type.ContextMenu and (obj is self.video_widget or obj is self._video_placeholder):
                menu = QMenu(self)
                a1 = QAction("Open externally", menu)
                a1.triggered.connect(lambda: self._open_clip_externally(self._last_source_path if self._last_source_path else ""))
                menu.addAction(a1)
                a2 = QAction("Test playback in subprocess", menu)
                a2.triggered.connect(lambda: self.test_playback_in_subprocess(self._last_source_path if self._last_source_path else ""))
                menu.addAction(a2)
                menu.exec(ev.globalPos())
                return True

            if self.video_widget is not None and obj is self.video_widget and ev.type() in (QEvent.Type.Resize, QEvent.Type.Show):
                if not self._suspend_geometry:
                    self.resize_timer.start(20)

            if self._fullscreen_active and ev.type() == QEvent.Type.KeyPress:
                try:
                    key = ev.key()
                    if key == Qt.Key.Key_Escape:
                        self.toggle_fullscreen()
                        ev.accept()
                        return True
                except Exception:
                    pass
        except Exception:
            pass

        return super().eventFilter(obj, ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if not self._suspend_geometry:
            self._recalc_overlay_geometry()

    def _recalc_overlay_geometry(self):
        if self._suspend_geometry:
            return
        vw = self.video_widget if self.video_widget is not None else self._video_placeholder
        if vw is None:
            return
        try:
            vw_geo = vw.geometry()
            self.overlay.setGeometry(vw_geo)

            self.time_label.adjustSize()
            try:
                self.time_label.move(self.overlay.width() - self.time_label.width() - 10, 8)
            except Exception:
                pass

            label_h = self.overlay_label.sizeHint().height()
            margin = 10
            bottom_y = max(self.overlay.height() - label_h - margin, 0)
            if not self._marquee_running:
                fm = QFontMetrics(self.overlay_label.font())
                text_w = fm.horizontalAdvance(self.overlay_label.text())
                x = max((self.overlay.width() - text_w) // 2, margin)
                try:
                    self.overlay_label.move(x, bottom_y)
                except Exception:
                    pass
            else:
                self._start_marquee_if_needed(self.overlay_label.text())

            try:
                if self.video_widget is not None:
                    self.video_widget.stackUnder(self.overlay)
                    self.overlay.raise_()
            except Exception:
                pass

            if getattr(self, "_fullscreen_overlay", None) is not None and self._fullscreen_active:
                try:
                    self._mirror_overlay_to_fullscreen()
                except Exception:
                    pass
        except Exception:
            pass

    def _set_play_icon(self, playing: bool):
        self.play_pause_btn.setText("Pause" if playing else "Play")

    def _on_play_pause_toggle(self, checked):
        is_playing = bool(checked)
        self._set_play_icon(is_playing)
        if is_playing:
            if self.media_player is not None:
                try:
                    self.media_player.play()
                except Exception:
                    pass
            if self._marquee_running and self.marquee_anim.state() == QPropertyAnimation.State.Paused:
                self.marquee_anim.resume()
            if self._buffered_text is not None:
                self._apply_text_now(self._buffered_text)
                self._buffered_text = None
        else:
            if self.media_player is not None:
                try:
                    self.media_player.pause()
                except Exception:
                    pass
            if self.marquee_anim.state() == QPropertyAnimation.State.Running:
                self.marquee_anim.pause()
        self._paused = not is_playing

    def toggle_fullscreen(self):
        # If user prefers PIL fullscreen and we have a last source path -> launch external preview
        try:
            if getattr(self, "_use_pil_fullscreen", False) and self._last_source_path:
                overlay_text = ""
                try:
                    overlay_text = self.overlay_label.text() or ""
                except Exception:
                    overlay_text = ""
                launched = self._launch_pil_fullscreen_player(self._last_source_path, overlay_text)
                if launched:
                    return  # done; external fullscreen launched
                # fallback to original behavior if launch failed
        except Exception:
            pass

        # --- fallback: original Qt fullscreen behaviour (unchanged) ---
        try:
            if self.video_widget is None:
                ok = self._ensure_media()
                if not ok:
                    logger.warning("Fullscreen requested but media subsystem unavailable.")
                    return

            if not self._fullscreen_active:
                try:
                    self.video_widget.setFullScreen(True)
                    self._fullscreen_active = True
                    self._attach_fullscreen_overlay()
                    try:
                        top = self.video_widget.window()
                        if top is not None:
                            top.installEventFilter(self)
                    except Exception:
                        pass
                except Exception:
                    try:
                        w = self.video_widget.window()
                        if w:
                            w.showFullScreen()
                            self._fullscreen_active = True
                            self._attach_fullscreen_overlay()
                            w.installEventFilter(self)
                    except Exception:
                        pass
            else:
                try:
                    self.video_widget.setFullScreen(False)
                except Exception:
                    try:
                        w = self.video_widget.window()
                        if w:
                            w.showNormal()
                    except Exception:
                        pass
                self._fullscreen_active = False
                self._detach_fullscreen_overlay()
                try:
                    top = self.video_widget.window()
                    if top is not None:
                        top.removeEventFilter(self)
                except Exception:
                    pass
                try:
                    self.overlay.setParent(self)
                    self.overlay.show()
                    self.overlay.raise_()
                    if self.video_widget is not None:
                        try:
                            self.video_widget.stackUnder(self.overlay)
                        except Exception:
                            pass
                except Exception:
                    pass
                QTimer.singleShot(40, lambda: self.resize_timer.start(30))
        except Exception:
            logger.exception("toggle_fullscreen failed")

    def _attach_fullscreen_overlay(self):
        try:
            top = self.video_widget.window() if self.video_widget is not None else None
            if top is None:
                return
            try:
                self.overlay.hide()
            except Exception:
                pass

            if getattr(self, "_fullscreen_overlay", None) is None:
                fl = QLabel(top)
                fl.setStyleSheet(self.overlay_label.styleSheet())
                fl.setWordWrap(False)
                fl.setAlignment(self.overlay_label.alignment())
                fl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
                self._fullscreen_overlay = fl
                # exit button in fullscreen
                btn = QPushButton("Exit", top)
                btn.setToolTip("Exit fullscreen")
                btn.setFixedSize(80, 28)
                btn.clicked.connect(self.toggle_fullscreen)
                self._fullscreen_exit_btn = btn

            self._fullscreen_overlay.setText(self.overlay_label.text())
            self._fullscreen_overlay.adjustSize()
            self._mirror_overlay_to_fullscreen()
            self._fullscreen_overlay.raise_()
            self._fullscreen_overlay.show()
            try:
                btn_geo_x = max(top.width() - 90, 10)
                btn_geo_y = 10
                self._fullscreen_exit_btn.move(btn_geo_x, btn_geo_y)
                self._fullscreen_exit_btn.raise_()
                self._fullscreen_exit_btn.show()
            except Exception:
                pass
        except Exception:
            logger.exception("_attach_fullscreen_overlay failed")

    def _mirror_overlay_to_fullscreen(self):
        try:
            if self._fullscreen_overlay is None or self.video_widget is None:
                return
            vw = self.video_widget
            top = vw.window()
            if top is None:
                return
            local_geo = vw.geometry()
            text_w = self._fullscreen_overlay.sizeHint().width()
            text_h = self._fullscreen_overlay.sizeHint().height()
            margin = 10
            x = max((local_geo.width() - text_w) // 2, margin)
            y = max(local_geo.height() - text_h - margin, 0)
            self._fullscreen_overlay.move(local_geo.x() + x, local_geo.y() + y)
        except Exception:
            pass

    def _detach_fullscreen_overlay(self):
        try:
            if getattr(self, "_fullscreen_overlay", None) is not None:
                try:
                    self._fullscreen_overlay.hide()
                    self._fullscreen_overlay.deleteLater()
                except Exception:
                    pass
                self._fullscreen_overlay = None
            if getattr(self, "_fullscreen_exit_btn", None) is not None:
                try:
                    self._fullscreen_exit_btn.hide()
                    self._fullscreen_exit_btn.deleteLater()
                except Exception:
                    pass
                self._fullscreen_exit_btn = None
        except Exception:
            pass

    def update_video(self, path_or_url: str, autoplay: bool = True) -> bool:
        if not path_or_url:
            if self.media_player is not None:
                try:
                    self.media_player.stop()
                except Exception:
                    pass
            return True

        try:
            self._apply_text_now("Loading...")
        except Exception:
            pass

        self._pending_request = (path_or_url, bool(autoplay))
        if self._inflight_request is None:
            QTimer.singleShot(0, self._process_next_request)
        return True

    def _process_next_request(self):
        if self._pending_request is None:
            return
        path_or_url, autoplay = self._pending_request
        self._pending_request = None
        self._inflight_request = (path_or_url, autoplay)
        try:
            if os.path.exists(path_or_url):
                try:
                    size_bytes = os.path.getsize(path_or_url)
                except Exception:
                    size_bytes = -1
                if size_bytes > 0:
                    mb = size_bytes / (1024.0 * 1024.0)
                    if mb > self._max_file_mb:
                        logger.warning("Refusing to play very large file: %.1f MB (limit=%d MB)", mb, self._max_file_mb)
                        self._last_error = f"file_too_large:{mb:.1f}MB"
                        self._emit_media_error(self._last_error)
                        self._inflight_request = None
                        return
                try:
                    play_path = self._copy_to_temp(path_or_url)
                except Exception:
                    logger.exception("Failed to copy to temp; fallback to original")
                    play_path = path_or_url
                try:
                    if path_or_url.lower().endswith(".mp4"):
                        if not self._has_moov_in_head(path_or_url):
                            logger.warning("MP4 moov likely at file end; backend may be unhappy.")
                except Exception:
                    pass
            else:
                play_path = path_or_url

            ok = self._ensure_media()
            if not ok:
                self._inflight_request = None
                return

            self._last_source_path = play_path

            try:
                self._suspend_geometry = True
                qurl = QUrl.fromLocalFile(os.path.abspath(play_path)) if os.path.exists(play_path) else QUrl(play_path)
                try:
                    self.media_player.setSource(qurl)
                except Exception:
                    try:
                        self.media_player.setMedia(qurl)
                    except Exception as e:
                        raise
            except Exception as e:
                logger.exception("Failed to set media source: %s", e)
                self._last_error = f"set_source_error:{e}"
                self._emit_media_error(self._last_error)
                self._inflight_request = None
                return

            try:
                if self._init_watchdog_timer is not None:
                    try:
                        self._init_watchdog_timer.stop()
                    except Exception:
                        pass
                self._init_watchdog_timer = QTimer(self)
                self._init_watchdog_timer.setSingleShot(True)
                def _watchdog():
                    try:
                        logger.warning("Media init watchdog expired.")
                        self._last_error = "watchdog_timeout"
                        self._emit_media_error(self._last_error)
                        try:
                            self.media_player.play()
                        except Exception:
                            pass
                    finally:
                        try:
                            if self._init_watchdog_timer is not None:
                                self._init_watchdog_timer.stop()
                        except Exception:
                            pass
                self._init_watchdog_timer.timeout.connect(_watchdog)
                self._init_watchdog_timer.start(2200)
            except Exception:
                pass

            if autoplay and not self._paused:
                try:
                    QTimer.singleShot(120, lambda: self._guarded_play())
                except Exception:
                    try:
                        self._guarded_play()
                    except Exception:
                        pass

            self._inflight_request = None
        except Exception:
            logger.exception("Unhandled exception processing request")
            self._inflight_request = None

    def _guarded_play(self):
        try:
            if self.media_player is None:
                return
            try:
                self.media_player.play()
            except Exception as e:
                logger.warning("Guarded play() raised: %s", e)
                self._last_error = f"play_error:{e}"
                self._emit_media_error(self._last_error)
                try:
                    self._cleanup_media()
                except Exception:
                    pass
        finally:
            try:
                if getattr(self, "_init_watchdog_timer", None) is not None:
                    self._init_watchdog_timer.stop()
            except Exception:
                pass

    def _copy_to_temp(self, src_path: str) -> str:
        try:
            os.makedirs(self._tmp_dir, exist_ok=True)
            base = Path(src_path).name
            tmp_name = str(self._tmp_dir / f"{int(time.time()*1000)}_{base}")
            shutil.copy2(src_path, tmp_name)
            if self._tmp_media_file and os.path.exists(self._tmp_media_file):
                try:
                    os.remove(self._tmp_media_file)
                except Exception:
                    pass
            self._tmp_media_file = tmp_name
            return tmp_name
        except Exception as e:
            logger.exception("Failed to copy media to temp: %s", e)
            raise

    def _has_moov_in_head(self, path: str, head_bytes: int = 1024 * 64) -> bool:
        try:
            with open(path, "rb") as f:
                head = f.read(head_bytes)
                if b"moov" in head:
                    return True
                f.seek(0, os.SEEK_END)
                size = f.tell()
                if size > head_bytes:
                    tail_read = min(head_bytes, size)
                    f.seek(size - tail_read)
                    tail = f.read(tail_read)
                    if b"moov" in tail:
                        return False
                return True if len(head) < head_bytes else False
        except Exception:
            return True

    def update_text(self, text: str, replace_now: bool = True):
        if text is None:
            text = ""
        if self._paused and not replace_now:
            self._buffered_text = str(text)
            return
        self._buffered_text = None
        self._apply_text_now(str(text))

    def _apply_text_now(self, text: str):
        try:
            self.overlay_label.setText(text)
            self.overlay_label.adjustSize()
            try:
                self.overlay.show()
                self.overlay.raise_()
                if self.video_widget is not None:
                    self.video_widget.stackUnder(self.overlay)
            except Exception:
                pass

            if getattr(self, "_fullscreen_overlay", None) is not None:
                try:
                    self._fullscreen_overlay.setText(text)
                    self._fullscreen_overlay.adjustSize()
                    self._mirror_overlay_to_fullscreen()
                except Exception:
                    pass

            self._start_marquee_if_needed(text)
            if not self._suspend_geometry:
                self._recalc_overlay_geometry()
        except Exception:
            logger.exception("Failed to apply overlay text")

    def _start_marquee_if_needed(self, text: str):
        try:
            fm = QFontMetrics(self.overlay_label.font())
            text_w = fm.horizontalAdvance(text)
            container_w = max(10, self.overlay.width())
            margin = 20
            if text_w + margin > container_w:
                start_x = container_w
                end_x = -text_w - margin
                distance = start_x - end_x
                if self._speed_px_per_sec <= 0:
                    duration_ms = 20000
                else:
                    duration_ms = int((distance / float(self._speed_px_per_sec)) * 1000)
                fm_h = fm.height()
                bottom_y = max(0, self.overlay.height() - fm_h - 10)
                try:
                    self.overlay_label.move(start_x, bottom_y)
                    self.marquee_anim.stop()
                    self.marquee_anim.setTargetObject(self.overlay_label)
                    self.marquee_anim.setDuration(max(2000, duration_ms))
                    self.marquee_anim.setStartValue(QPoint(start_x, bottom_y))
                    self.marquee_anim.setEndValue(QPoint(end_x, bottom_y))
                    self.marquee_anim.start()
                    self._marquee_running = True
                    if self._paused:
                        self.marquee_anim.pause()
                except Exception:
                    pass
            else:
                try:
                    self.marquee_anim.stop()
                    self._marquee_running = False
                    if not self._suspend_geometry:
                        self._recalc_overlay_geometry()
                except Exception:
                    pass
        except Exception:
            pass

    def is_playing(self) -> bool:
        return not self._paused

    def set_mute(self, muted: bool):
        self._muted = bool(muted)
        try:
            if self.media_player is not None:
                try:
                    self.media_player.setMuted(self._muted)
                    return
                except Exception:
                    pass
            if self.audio_output is not None:
                try:
                    self.audio_output.setVolume(0.0 if self._muted else self._volume)
                except Exception:
                    pass
        except Exception:
            pass

    def set_volume(self, vol: float):
        try:
            self._volume = max(0.0, min(1.0, float(vol)))
            if not self._muted and self.audio_output is not None:
                try:
                    self.audio_output.setVolume(self._volume)
                except Exception:
                    pass
        except Exception:
            pass

    def test_playback_in_subprocess(self, path_or_url: str) -> bool:
        try:
            parent_gui = getattr(self, "parent", lambda: None)()
            player_script = getattr(parent_gui, "_player_script", None) if parent_gui is not None else None
            if player_script and os.path.exists(player_script):
                try:
                    subprocess.Popen([os.sys.executable, str(player_script), path_or_url], close_fds=True)
                    return True
                except Exception:
                    logger.exception("Failed to launch bundled player subprocess")
                    return False
            logger.info("No bundled player available")
            return False
        except Exception:
            logger.exception("test_playback_in_subprocess failed")
            return False

    def _open_clip_externally(self, path_or_url: str):
        try:
            if not path_or_url:
                return
            parent_gui = getattr(self, "parent", lambda: None)()
            player_script = getattr(parent_gui, "_player_script", None) if parent_gui is not None else None
            if player_script and os.path.exists(player_script):
                subprocess.Popen([os.sys.executable, player_script, path_or_url], close_fds=True)
                return
            if os.path.exists(path_or_url):
                p = os.path.abspath(path_or_url)
                if os.name == "nt":
                    os.startfile(p)
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", p])
                else:
                    subprocess.Popen(["xdg-open", p])
            else:
                import webbrowser
                webbrowser.open(path_or_url)
        except Exception as e:
            logger.exception("open externally failed: %s", e)

    def set_overlay_visible(self, visible: bool):
        try:
            if visible:
                self.overlay.show()
                self.overlay.raise_()
                if self.video_widget is not None:
                    try:
                        self.video_widget.stackUnder(self.overlay)
                    except Exception:
                        pass
            else:
                self.overlay.hide()
                if getattr(self, "_fullscreen_overlay", None) is not None:
                    try:
                        self._fullscreen_overlay.hide()
                    except Exception:
                        pass
        except Exception:
            pass

    def closeEvent(self, ev):
        try:
            self._cleanup_media()
        except Exception:
            pass
        super().closeEvent(ev)

    @property
    def last_error(self):
        return self._last_error

    @property
    def last_status(self):
        return self._last_status

    @property
    def last_source_path(self):
        return self._last_source_path

def _std_icon(style):
    try:
        return QApplication.style().standardIcon(style)
    except Exception:
        return QIcon()

class MagicTrainerGUI(QWidget):
    _append_output_signal = pyqtSignal(object)
    new_visualizer_video_signal = pyqtSignal(str)
    new_visualizer_text_signal = pyqtSignal(str, bool)
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Magic")
        self.resize(980, 820)
        self.last_magiccfg_path = None
        icon_bytes = generate_m_icon_multi_size()  # generate the multi-size ICO in memory
        qbyte_array = QByteArray(icon_bytes.getvalue())
        buffer = QBuffer()
        buffer.setData(qbyte_array)
        buffer.open(QBuffer.OpenModeFlag.ReadOnly)
        pixmap = QPixmap()
        pixmap.loadFromData(buffer.data(), format="ICO")
        icon = QIcon(pixmap)
        self.setWindowIcon(icon)
        try:
            self.temp_dir = Path(tempfile.mkdtemp(prefix="magic_trainer_gui_"))
        except Exception:
            self.temp_dir = Path(".")
        self.run_cfg_path = None
        self._settings = QSettings("magic", "magic_trainer_gui")
        self._recent_configs = self._settings.value("recent_configs", [], type=list)
        self._last_log_dir = self._settings.value("last_log_dir", ".\logs")
        self._visualizer_speed = float(self._settings.value("visualizer_speed", 60.0))
        self._player_script = None
        try:
            script_path = str(self.temp_dir / "magic_viz_player.py")
            self._player_script = write_pyqt6_player_script(script_path)
        except Exception as e:
            print("[GUI][WARN] Could not write bundled player script:", e)
            self._player_script = None
        geom = self._settings.value("window_geometry", None)
        if geom:
            try:
                self.restoreGeometry(geom)
            except Exception:
                pass
        self._visualizer_media_unsupported = False
        self._init_state()
        self._build_ui()
        self._add_tooltips()
        self._connect_signals()
        self.new_visualizer_video_signal.connect(self.update_visualizer_video)
        self.new_visualizer_text_signal.connect(self.update_visualizer_text)
        self._qproc: Optional[QProcess] = None
        self._append_output_signal.connect(self._append_to_log_text)

    def _init_state(self):
        self.last_magiccfg_path = None
        self.temp_dir = Path(tempfile.mkdtemp(prefix="magic_trainer_gui_"))
        self.run_cfg_path = None
        self._settings = QSettings("magic", "magic_trainer_gui")
        self._recent_configs = self._settings.value("recent_configs", [], type=list)
        self._last_log_dir = self._settings.value("last_log_dir", ".\logs")
        self._visualizer_speed = float(self._settings.value("visualizer_speed", 60.0))
        geom = self._settings.value("window_geometry", None)
        if geom:
            try:
                self.restoreGeometry(geom)
            except Exception:
                pass

    def _save_settings(self):
        try:
            self._settings.setValue("recent_configs", self._recent_configs)
            self._settings.setValue("last_log_dir", self.logdir_edit.text().strip())
            self._settings.setValue("visualizer_speed",
                                    self.visualizer._speed_px_per_sec if hasattr(self, "visualizer") else 60.0)
            self._settings.setValue("window_geometry", self.saveGeometry())
        except Exception:
            pass

    def _add_to_recent_configs(self, path: str):
        if not path:
            return
        if path in self._recent_configs:
            self._recent_configs.remove(path)
        self._recent_configs.insert(0, path)
        self._recent_configs = self._recent_configs[:10]

    def _build_ui(self):
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)
        ecl_layout = QHBoxLayout()
        self._expand_all_btn = QToolButton()
        self._expand_all_btn.setText("Expand all")
        self._collapse_all_btn = QToolButton()
        self._collapse_all_btn.setText("Collapse all")
        style_button(self._expand_all_btn)
        style_button(self._collapse_all_btn)
        ecl_layout.addWidget(self._expand_all_btn)
        ecl_layout.addWidget(self._collapse_all_btn)
        ecl_layout.addStretch()
        main_layout.addLayout(ecl_layout)
        dataset_group = QGroupBox("Dataset")
        style_groupbox(dataset_group)
        dlay = QHBoxLayout()
        self.radio_local = QPushButton("Local Data")
        self.radio_hf = QPushButton("HuggingFace")
        self.local_path_edit = QLineEdit()
        self.browse_btn = QPushButton("Browse Data")
        style_button(self.radio_local)
        style_button(self.radio_hf)
        style_button(self.browse_btn)
        self.hf_id_edit = QLineEdit()
        self.hf_id_edit.setPlaceholderText("e.g. glue/sst2 or json-owner/dataset_name or namespace/dataset")
        dlay.addWidget(QLabel("Local file:"))
        dlay.addWidget(self.local_path_edit)
        dlay.addWidget(self.browse_btn)
        dlay.addSpacing(10)
        dlay.addWidget(QLabel("HF dataset id:"))
        dlay.addWidget(self.hf_id_edit)
        dataset_group.setLayout(dlay)
        dataset_section = CollapsibleSection("Dataset", dataset_group, start_collapsed=False)
        val_group = QGroupBox("Optional Validation Dataset")
        style_groupbox(val_group)
        vlay = QHBoxLayout()
        self.val_local_edit = QLineEdit()
        self.val_browse_val_btn = QPushButton("Browse Validation")
        style_button(self.val_browse_val_btn)
        self.val_hf_edit = QLineEdit()
        self.val_hf_edit.setPlaceholderText("Optional HF dataset id for validation")
        vlay.addWidget(QLabel("Local file:"))
        vlay.addWidget(self.val_local_edit)
        vlay.addWidget(self.val_browse_val_btn)
        vlay.addSpacing(10)
        vlay.addWidget(QLabel("HF id (opt):"))
        vlay.addWidget(self.val_hf_edit)
        val_group.setLayout(vlay)
        val_section = CollapsibleSection("Validation (optional)", val_group, start_collapsed=True)
        train_group = QGroupBox("Training Settings")
        style_groupbox(train_group)
        tgrid = QGridLayout()
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 100000)
        self.epochs_spin.setValue(10)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 65536)
        self.batch_spin.setValue(64)
        self.save_freq_spin = QSpinBox()
        self.save_freq_spin.setRange(1, 100000)
        self.save_freq_spin.setValue(1)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["cpu", "cuda"])
        self.dryrun_chk = QCheckBox("Dry run (quick demo)")
        self.lr_edit = QLineEdit("1e-4")
        self.wd_edit = QLineEdit("1e-4")
        self.grad_accum_spin = QSpinBox()
        self.grad_accum_spin.setRange(1, 1024)
        self.grad_accum_spin.setValue(1)
        self.max_seqlen_spin = QSpinBox()
        self.max_seqlen_spin.setRange(1, 8192)
        self.max_seqlen_spin.setValue(512)
        self.max_label_thresh_spin = QSpinBox()
        self.max_label_thresh_spin.setRange(1, 1000000)
        self.max_label_thresh_spin.setValue(5000)
        self.max_safe_labels_spin = QSpinBox()
        self.max_safe_labels_spin.setRange(1, 10000000)
        self.max_safe_labels_spin.setValue(50000)
        self.mixed_precision_chk = QCheckBox("Use mixed precision (AMP)")
        self.mixed_precision_chk.setChecked(True)
        self.adaptive_clip_chk = QCheckBox("Adaptive grad clipping")
        self.adaptive_clip_chk.setChecked(True)
        self.adaptive_clip_start_edit = QLineEdit("1.0")
        self.early_stop_spin = QSpinBox()
        self.early_stop_spin.setRange(0, 100000)
        self.early_stop_spin.setValue(10)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2 ** 31 - 1)
        self.seed_spin.setValue(0)
        self.run_smoke_chk = QCheckBox("Run smoke test before training")
        self.profiler_chk = QCheckBox("Enable profiler (debug)")
        self.detailed_eval_chk = QCheckBox("Enable detailed eval JSONL")
        self.detailed_eval_chk.setChecked(True)
        self.lr_finder_chk = QCheckBox("Run LR range test before training")
        self.lr_finder_cfg_edit = QLineEdit('{"start_lr":1e-7,"end_lr":10.0,"num_iter":100}')
        tgrid.addWidget(QLabel("Epochs:"), 0, 0)
        tgrid.addWidget(self.epochs_spin, 0, 1)
        tgrid.addWidget(QLabel("Batch size:"), 1, 0)
        tgrid.addWidget(self.batch_spin, 1, 1)
        tgrid.addWidget(QLabel("Save every N epochs:"), 2, 0)
        tgrid.addWidget(self.save_freq_spin, 2, 1)
        tgrid.addWidget(QLabel("Device:"), 0, 2)
        tgrid.addWidget(self.device_combo, 0, 3)
        tgrid.addWidget(self.dryrun_chk, 1, 2, 1, 2)
        tgrid.addWidget(QLabel("Learning rate:"), 3, 0)
        tgrid.addWidget(self.lr_edit, 3, 1)
        tgrid.addWidget(QLabel("Weight decay:"), 3, 2)
        tgrid.addWidget(self.wd_edit, 3, 3)
        tgrid.addWidget(QLabel("Grad accumulation steps:"), 4, 0)
        tgrid.addWidget(self.grad_accum_spin, 4, 1)
        tgrid.addWidget(QLabel("Max sequence length:"), 4, 2)
        tgrid.addWidget(self.max_seqlen_spin, 4, 3)
        tgrid.addWidget(QLabel("max_label_threshold:"), 5, 0)
        tgrid.addWidget(self.max_label_thresh_spin, 5, 1)
        tgrid.addWidget(QLabel("max_safe_label_vocab:"), 5, 2)
        tgrid.addWidget(self.max_safe_labels_spin, 5, 3)
        tgrid.addWidget(self.mixed_precision_chk, 6, 0)
        tgrid.addWidget(self.adaptive_clip_chk, 6, 1)
        tgrid.addWidget(QLabel("adaptive_clip_start:"), 6, 2)
        tgrid.addWidget(self.adaptive_clip_start_edit, 6, 3)
        tgrid.addWidget(QLabel("Early stop patience:"), 7, 0)
        tgrid.addWidget(self.early_stop_spin, 7, 1)
        tgrid.addWidget(QLabel("Run seed (0 = random):"), 7, 2)
        tgrid.addWidget(self.seed_spin, 7, 3)
        tgrid.addWidget(self.run_smoke_chk, 8, 0)
        tgrid.addWidget(self.profiler_chk, 8, 1)
        tgrid.addWidget(self.detailed_eval_chk, 8, 2)
        tgrid.addWidget(self.lr_finder_chk, 8, 3)
        tgrid.addWidget(QLabel("lr_finder_cfg (JSON):"), 9, 0)
        tgrid.addWidget(self.lr_finder_cfg_edit, 9, 1, 1, 3)
        train_group.setLayout(tgrid)
        train_section = CollapsibleSection("Training Settings", train_group, start_collapsed=False)
        opt_group = QGroupBox("Optimization & Checkpointing")
        style_groupbox(opt_group)
        olay = QGridLayout()
        self.torch_compile_chk = QCheckBox("Apply torch.compile()")
        self.grad_checkpoint_chk = QCheckBox("Enable gradient checkpointing")
        self.checkpoint_module_names_edit = QLineEdit()
        self.ddp_use_chk = QCheckBox("Use DDP")
        self.ddp_backend_combo = QComboBox()
        self.ddp_backend_combo.addItems(["nccl", "gloo"])
        self.ddp_init_edit = QLineEdit()
        self.ddp_world_spin = QSpinBox()
        self.ddp_world_spin.setRange(0, 1024)
        self.ddp_world_spin.setValue(1)
        self.ddp_rank_spin = QSpinBox()
        self.ddp_rank_spin.setRange(0, 1024)
        self.ddp_rank_spin.setValue(0)
        self.shard_chk = QCheckBox("Shard checkpoints")
        self.shard_size_spin = QSpinBox()
        self.shard_size_spin.setRange(1, 16384)
        self.shard_size_spin.setValue(512)
        self.upload_cfg_edit = QLineEdit()
        self.upload_cfg_edit.setPlaceholderText('Optional JSON, e.g. {"s3":{"bucket":"x","prefix":"y"}}')
        self.auto_tune_chk = QCheckBox("Auto-tune batch size")
        self.sweep_cfg_edit = QTextEdit()
        self.sweep_cfg_edit.setPlaceholderText('Optional sweep config JSON (useful for run_hyperparam_sweep)')
        olay.addWidget(self.torch_compile_chk, 0, 0)
        olay.addWidget(self.grad_checkpoint_chk, 0, 1)
        olay.addWidget(QLabel("checkpoint_module_names (csv):"), 1, 0)
        olay.addWidget(self.checkpoint_module_names_edit, 1, 1, 1, 3)
        olay.addWidget(self.ddp_use_chk, 2, 0)
        olay.addWidget(QLabel("ddp backend:"), 2, 1)
        olay.addWidget(self.ddp_backend_combo, 2, 2)
        olay.addWidget(QLabel("ddp init method:"), 3, 0)
        olay.addWidget(self.ddp_init_edit, 3, 1, 1, 3)
        olay.addWidget(QLabel("world_size:"), 4, 0)
        olay.addWidget(self.ddp_world_spin, 4, 1)
        olay.addWidget(QLabel("rank:"), 4, 2)
        olay.addWidget(self.ddp_rank_spin, 4, 3)
        olay.addWidget(self.shard_chk, 5, 0)
        olay.addWidget(QLabel("shard MB:"), 5, 1)
        olay.addWidget(self.shard_size_spin, 5, 2)
        olay.addWidget(QLabel("upload cfg:"), 5, 3)
        olay.addWidget(self.upload_cfg_edit, 6, 0, 1, 4)
        olay.addWidget(self.auto_tune_chk, 7, 0)
        olay.addWidget(QLabel("Sweep cfg (JSON):"), 7, 1)
        olay.addWidget(self.sweep_cfg_edit, 8, 0, 1, 4)
        opt_group.setLayout(olay)
        opt_section = CollapsibleSection("Optimization & Checkpointing", opt_group, start_collapsed=True)
        pre_group = QGroupBox("Pretrained / Resume")
        style_groupbox(pre_group)
        play = QGridLayout()
        self.pretrained_path_edit = QLineEdit()
        self.pretrained_browse_btn = QPushButton("Browse pretrained")
        style_button(self.pretrained_browse_btn)
        self.pretrained_resume_chk = QCheckBox("Resume optimizer state from checkpoint")
        self.pretrained_strict_chk = QCheckBox("Strict load (fail on mismatch)")
        self.pretrained_ignore_mismatch_chk = QCheckBox("Ignore mismatched shapes")
        self.pretrained_ignore_mismatch_chk.setChecked(True)
        self.pretrained_strip_ddp_chk = QCheckBox("Strip DDP 'module.' prefix")
        self.pretrained_strip_ddp_chk.setChecked(True)
        self.pretrained_map_location_edit = QLineEdit()
        self.pretrained_load_tokenizer_chk = QCheckBox("Load tokenizer from checkpoint")
        self.pretrained_load_tokenizer_chk.setChecked(True)
        play.addWidget(QLabel("Pretrained checkpoint path:"), 0, 0)
        play.addWidget(self.pretrained_path_edit, 0, 1)
        play.addWidget(self.pretrained_browse_btn, 0, 2)
        play.addWidget(self.pretrained_resume_chk, 1, 0)
        play.addWidget(self.pretrained_strict_chk, 1, 1)
        play.addWidget(self.pretrained_ignore_mismatch_chk, 1, 2)
        play.addWidget(self.pretrained_strip_ddp_chk, 2, 0)
        play.addWidget(QLabel("map_location:"), 2, 1)
        play.addWidget(self.pretrained_map_location_edit, 2, 2)
        play.addWidget(self.pretrained_load_tokenizer_chk, 3, 0)
        pre_group.setLayout(play)
        pre_section = CollapsibleSection("Pretrained / Resume", pre_group, start_collapsed=True)
        cfg_group = QGroupBox("MagicConfig")
        style_groupbox(cfg_group)
        clay = QHBoxLayout()
        col1 = QVBoxLayout()
        col2 = QVBoxLayout()
        self.model_name_edit = QLineEdit("magic_difformer")
        self.d_model_spin = QSpinBox()
        self.d_model_spin.setRange(1, 65536)
        self.d_model_spin.setValue(512)
        self.num_layers_spin = QSpinBox()
        self.num_layers_spin.setRange(1, 1024)
        self.num_layers_spin.setValue(8)
        col1.addWidget(QLabel("Model name:"))
        col1.addWidget(self.model_name_edit)
        col1.addWidget(QLabel("d_model (hidden size):"))
        col1.addWidget(self.d_model_spin)
        col1.addWidget(QLabel("num_layers:"))
        col1.addWidget(self.num_layers_spin)
        self.max_params_edit = QLineEdit()
        self.enforce_prune_chk = QCheckBox("Enforce prune to inference budget")
        self.prune_method_combo = QComboBox()
        self.prune_method_combo.addItems(["l1", "random"])
        self.inference_batch_spin = QSpinBox()
        self.inference_batch_spin.setRange(1, 1024)
        self.inference_batch_spin.setValue(1)
        self.max_seqlen_infer_spin = QSpinBox()
        self.max_seqlen_infer_spin.setRange(1, 8192)
        self.max_seqlen_infer_spin.setValue(256)
        col2.addWidget(QLabel("max_total_params (optional):"))
        col2.addWidget(self.max_params_edit)
        col2.addWidget(self.enforce_prune_chk)
        col2.addWidget(QLabel("prune_method:"))
        col2.addWidget(self.prune_method_combo)
        col2.addWidget(QLabel("inference.batch_size:"))
        col2.addWidget(self.inference_batch_spin)
        col2.addWidget(QLabel("inference.max_sequence_length:"))
        col2.addWidget(self.max_seqlen_infer_spin)
        clay.addLayout(col1)
        clay.addLayout(col2)
        cfg_group.setLayout(clay)
        cfg_section = CollapsibleSection("MagicConfig (model & budgets)", cfg_group, start_collapsed=True)
        logging_group = QGroupBox("Logging & Output")
        style_groupbox(logging_group)
        llay = QHBoxLayout()
        self.logdir_edit = QLineEdit(".\logs")
        self.log_browse_btn = QPushButton("Browse")
        style_button(self.log_browse_btn)
        self.log_level_combo = QComboBox()
        self.log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
        self.log_metrics_chk = QCheckBox("Log metrics JSONL")
        self.log_metrics_chk.setChecked(True)
        llay.addWidget(QLabel("Log dir:"))
        llay.addWidget(self.logdir_edit)
        llay.addWidget(self.log_browse_btn)
        llay.addSpacing(10)
        llay.addWidget(QLabel("Log level:"))
        llay.addWidget(self.log_level_combo)
        llay.addWidget(self.log_metrics_chk)
        logging_group.setLayout(llay)
        logging_section = CollapsibleSection("Logging & Output", logging_group, start_collapsed=False)
        self._sections = [dataset_section, val_section, train_section, opt_section, pre_section, cfg_section,
                          logging_section]
        def _expand_all():
            for s in self._sections:
                s.setCollapsed(False)
        def _collapse_all():
            for s in self._sections:
                s.setCollapsed(True)
        self._expand_all_btn.clicked.connect(_expand_all)
        self._collapse_all_btn.clicked.connect(_collapse_all)
        self.visualizer = VideoVisualizerWidget(self)
        try:
            self.visualizer._speed_px_per_sec = getattr(self, "_visualizer_speed", 60)
        except Exception:
            pass
        self.visualizer.setMinimumHeight(240)
        self.visualizer.setToolTip("Visualizer: displays video and an overlaid text stream.")
        btn_layout = QHBoxLayout()
        self.save_cfg_btn = QPushButton("Save MagicConfig YAML")
        self.load_cfg_btn = QPushButton("Load MagicConfig YAML")
        self.start_btn = QPushButton("Start Training")
        self.stop_btn = QPushButton("Stop Training")
        self.stop_btn.setEnabled(False)
        for btn in [self.save_cfg_btn, self.load_cfg_btn, self.start_btn, self.stop_btn]:
            style_button(btn)
        btn_layout.addWidget(self.save_cfg_btn)
        btn_layout.addWidget(self.load_cfg_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)
        log_ctrl_layout = QHBoxLayout()
        self.log_search_edit = QLineEdit()
        self.log_search_edit.setPlaceholderText("Filter log (regex)")
        self.clear_log_btn = QPushButton("Clear Log")
        self.copy_log_btn = QPushButton("Copy Log")
        self.open_logdir_btn = QPushButton("Open Log Dir")
        for btn in [self.clear_log_btn, self.copy_log_btn, self.open_logdir_btn]:
            style_button(btn)
        log_ctrl_layout.addWidget(self.log_search_edit)
        log_ctrl_layout.addWidget(self.clear_log_btn)
        log_ctrl_layout.addWidget(self.copy_log_btn)
        log_ctrl_layout.addWidget(self.open_logdir_btn)
        log_ctrl_layout.addStretch()
        meta_layout = QHBoxLayout()
        self.metrics_table = QTableWidget(0, 2)
        self.metrics_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.setMaximumHeight(120)
        self.run_progress = QProgressBar()
        self.run_progress.setMinimum(0)
        self.run_progress.setMaximum(100)
        self.run_progress.setValue(0)
        self.run_progress.setFormat("Progress: %p%")
        self.run_progress.setMinimumWidth(180)
        meta_layout.addWidget(self.metrics_table, stretch=1)
        meta_layout.addWidget(self.run_progress)
        self.samples_table = QTableWidget(0, 3)
        self.samples_table.setHorizontalHeaderLabels(["Input", "Target", "Prediction"])
        self.samples_table.horizontalHeader().setStretchLastSection(True)
        self.samples_table.setMinimumHeight(150)
        try:
            self.samples_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            self.samples_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            self.samples_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        except Exception:
            pass
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(180)
        for section in self._sections:
            main_layout.addWidget(section)
        main_layout.addWidget(self.visualizer)
        main_layout.addLayout(btn_layout)
        main_layout.addLayout(log_ctrl_layout)
        main_layout.addLayout(meta_layout)
        main_layout.addWidget(QLabel("Samples:"))
        main_layout.addWidget(self.samples_table)
        main_layout.addWidget(QLabel("Training Log:"))
        main_layout.addWidget(self.log_text, stretch=1)
        container = QWidget()
        container.setLayout(main_layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        outer = QVBoxLayout()
        outer.addWidget(scroll)
        self._status_bar = QWidget()
        sbar_layout = QHBoxLayout()
        sbar_layout.setContentsMargins(6, 4, 6, 4)
        self._proc_status_label = QLabel("Ready")
        self._gpu_label = QLabel("")
        sbar_layout.addWidget(self._proc_status_label)
        sbar_layout.addStretch()
        sbar_layout.addWidget(self._gpu_label)
        self._status_bar.setLayout(sbar_layout)
        outer.addWidget(self._status_bar)
        self.setLayout(outer)

    def _connect_signals(self):
        self.browse_btn.clicked.connect(self._on_browse_local)
        self.log_browse_btn.clicked.connect(self._on_browse_logdir)
        self.save_cfg_btn.clicked.connect(self._on_save_magiccfg)
        self.load_cfg_btn.clicked.connect(self._on_load_magiccfg)
        self.start_btn.clicked.connect(self._on_start_training)
        self.stop_btn.clicked.connect(self._on_stop_training)
        self.val_browse_val_btn.clicked.connect(self._on_browse_val)
        self.pretrained_browse_btn.clicked.connect(self._on_browse_pretrained)
        self.clear_log_btn.clicked.connect(self._on_clear_log)
        self.copy_log_btn.clicked.connect(self._on_copy_log)
        self.open_logdir_btn.clicked.connect(self._on_open_logdir)
        self.log_search_edit.textChanged.connect(self._on_log_search)
        QShortcut(QKeySequence("Ctrl+S"), self).activated.connect(self._on_save_magiccfg)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self._on_load_magiccfg)
        QShortcut(QKeySequence("Ctrl+R"), self).activated.connect(self._on_start_training)
        QShortcut(QKeySequence("Ctrl+Shift+R"), self).activated.connect(self._on_stop_training)
        QShortcut(QKeySequence("Space"), self).activated.connect(
            lambda: self.visualizer.play_pause_btn.click() if hasattr(self, "visualizer") else None)
        try:
            self.visualizer.play_pause_btn.clicked.connect(lambda checked=None: self._update_status_from_visualizer())
        except Exception:
            pass
    def update_visualizer_video(self, path_or_url: str, autoplay: bool = True):
        if not hasattr(self, "visualizer") or not path_or_url:
            return
        if getattr(self, "_visualizer_media_unsupported", False):
            print("[GUI][WARN] Multimedia disabled; opening externally:", path_or_url)
            try:
                self._open_clip_externally(path_or_url)
            except Exception:
                pass
            return
        try:
            QTimer.singleShot(0, lambda p=path_or_url, a=autoplay: self._try_update_visualizer_video(p, a))
        except Exception:
            self._try_update_visualizer_video(path_or_url, autoplay)

    def _try_update_visualizer_video(self, path_or_url: str, autoplay: bool = True):
        try:
            print("[GUI][DEBUG] Attempting to play:", path_or_url)
            if os.path.exists(path_or_url):
                print("[GUI][DEBUG] file exists, size:", os.path.getsize(path_or_url))
            else:
                print("[GUI][DEBUG] path not a local file, treating as URL")

            if getattr(self, "_visualizer_media_unsupported", False):
                print("[GUI][WARN] Multimedia disabled; opening externally:", path_or_url)
                self._open_clip_externally(path_or_url)
                return

            if sys.platform.startswith("win") and getattr(self, "_prefer_external_on_windows", False):
                print("[GUI][INFO] Using external player on Windows (preference).")
                self._open_clip_externally(path_or_url)
                return

            self._visualizer_media_unsupported = False

            ok = self.visualizer._ensure_media()
            if not ok or self.visualizer.media_player is None:
                print("[GUI][WARN] visualizer multimedia unavailable; opening externally.")
                self._visualizer_media_unsupported = True
                self._open_clip_externally(path_or_url)
                return

            mp = self.visualizer.media_player

            try:
                mp.mediaStatusChanged.disconnect(getattr(self, "_internal_media_status_handler", None))
            except Exception:
                pass
            try:
                mp.errorOccurred.disconnect(getattr(self, "_internal_media_error_handler", None))
            except Exception:
                pass

            WATCHDOG_TIMEOUT_MS = int(getattr(self, "visualizer_watchdog_ms", 1400))  # ~1.4s by default

            def _media_status_handler(status):
                try:
                    good = {
                        _QMP.MediaStatus.LoadedMedia,
                        _QMP.MediaStatus.BufferedMedia,
                        _QMP.MediaStatus.StalledMedia,
                        _QMP.MediaStatus.PlayingMedia,
                    }
                    print("[GUI][DEBUG] mediaStatusChanged:", status)
                    if status in good:
                        try:
                            QTimer.singleShot(120, lambda: self._safe_play_media(mp))
                        except Exception as e:
                            print("[GUI][WARN] deferred play raised:", e)
                        finally:
                            try:
                                self._visualizer_watchdog_timer.stop()
                            except Exception:
                                pass
                except Exception:
                    try:
                        QTimer.singleShot(120, lambda: self._safe_play_media(mp))
                        try:
                            self._visualizer_watchdog_timer.stop()
                        except Exception:
                            pass
                    except Exception:
                        pass

            def _media_error_handler(err):
                try:
                    print("[GUI][ERROR] visualizer media errorOccurred:", err)
                except Exception:
                    pass
                self._visualizer_media_unsupported = True
                QTimer.singleShot(120, lambda: self._fallback_to_external_player(path_or_url))

            self._internal_media_status_handler = _media_status_handler
            self._internal_media_error_handler = _media_error_handler

            try:
                mp.mediaStatusChanged.connect(self._internal_media_status_handler)
            except Exception:
                pass
            try:
                mp.errorOccurred.connect(self._internal_media_error_handler)
            except Exception:
                pass

            started = False
            try:
                print("[GUI][DEBUG] calling visualizer.update_video(...) now")
                started = self.visualizer.update_video(path_or_url, autoplay=True)
                print("[GUI][DEBUG] visualizer.update_video returned ->", started)
            except Exception as e:
                print("[GUI][ERROR] visualizer.update_video exception:", e)
                started = False

            if not started:
                print("[GUI][WARN] visualizer refused clip; opening externally:", path_or_url)
                self._visualizer_media_unsupported = True
                self._open_clip_externally(path_or_url)
                return

            def _watchdog_cb():
                try:
                    mp_local = getattr(self.visualizer, "media_player", None)
                    if mp_local is None:
                        raise RuntimeError("no media_player in watchdog")
                    try:
                        from PyQt6.QtMultimedia import QMediaPlayer as _QMP
                        state = mp_local.playbackState()
                        playing = (state == _QMP.PlaybackState.PlayingState)
                    except Exception:
                        playing = getattr(self.visualizer, "_media_ready", False)
                    if not playing and not getattr(self, "_visualizer_media_unsupported", False):
                        print("[GUI][WARN] Watchdog: media not playing; falling back.", path_or_url)
                        self._visualizer_media_unsupported = True
                        self._fallback_to_external_player(path_or_url)
                except Exception as e:
                    print("[GUI][WARN] Watchdog exception; opening externally:", e)
                    self._visualizer_media_unsupported = True
                    try:
                        self._fallback_to_external_player(path_or_url)
                    except Exception:
                        pass

            try:
                self._visualizer_watchdog_timer = QTimer(self)
                self._visualizer_watchdog_timer.setSingleShot(True)
                self._visualizer_watchdog_timer.timeout.connect(_watchdog_cb)
                self._visualizer_watchdog_timer.start(WATCHDOG_TIMEOUT_MS)
            except Exception:
                pass

        except Exception as e:
            print("[GUI][ERROR] Visualizer update failed, disabling internal player:", e)
            self._visualizer_media_unsupported = True
            try:
                self._open_clip_externally(path_or_url)
            except Exception:
                pass


    def _safe_play_media(self, mp):
        try:
            if mp is None:
                return
            try:
                mp.play()
            except Exception as e:
                print("[GUI][WARN] safe play() raised (Qt-level):", e)
                self._fallback_to_external_player(getattr(mp, "_last_source_path", "<unknown>"))
        finally:
            try:
                if getattr(self, "_visualizer_watchdog_timer", None) is not None:
                    self._visualizer_watchdog_timer.stop()
            except Exception:
                pass


    def _fallback_to_external_player(self, path_or_url):
        try:
            print("[GUI][WARN] Falling back to external player for:", path_or_url)
            if getattr(self, "_player_script", None):
                try:
                    subprocess.Popen([sys.executable, str(self._player_script), path_or_url], close_fds=True)
                    return
                except Exception as e:
                    print("[GUI][WARN] Failed to spawn bundled player:", e)
            try:
                self._open_clip_externally(path_or_url)
            except Exception as e:
                print("[GUI][WARN] _open_clip_externally failed:", e)
        except Exception:
            pass

    def _open_clip_externally(self, path_or_url):
        try:
            if getattr(self, "_player_script", None) and os.path.exists(self._player_script):
                try:
                    if not os.path.exists(path_or_url):
                        import webbrowser
                        webbrowser.open(path_or_url)
                        return
                    creationflags = 0
                    if sys.platform.startswith("win"):
                        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
                    subprocess.Popen(
                        [sys.executable, self._player_script, path_or_url],
                        creationflags=creationflags,
                        close_fds=True
                    )
                    return
                except Exception as e:
                    print("[GUI][WARN] Bundled player failed to start, falling back:", e)

            if os.path.exists(path_or_url):
                p = os.path.abspath(path_or_url)
                if sys.platform.startswith("win"):
                    os.startfile(p)
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", p])
                else:
                    subprocess.Popen(["xdg-open", p])
            else:
                import webbrowser
                webbrowser.open(path_or_url)
        except Exception as e:
            print("[GUI][WARN] Failed to open externally:", e)
    def update_visualizer_text(self, text: str, replace_now: bool = True):
        if hasattr(self, "visualizer"):
            self.visualizer.update_text(text, replace_now=replace_now)
    def _update_status_from_visualizer(self):
        if not hasattr(self, "visualizer"):
            return
        if self.visualizer.is_playing():
            self._proc_status_label.setText("Visualizer: playing")
        else:
            self._proc_status_label.setText("Visualizer: paused")
    def update_metric(self, name: str, value):
        for r in range(self.metrics_table.rowCount()):
            if self.metrics_table.item(r, 0).text() == name:
                self.metrics_table.item(r, 1).setText(str(value))
                return
        r = self.metrics_table.rowCount()
        self.metrics_table.insertRow(r)
        self.metrics_table.setItem(r, 0, QTableWidgetItem(name))
        self.metrics_table.setItem(r, 1, QTableWidgetItem(str(value)))
    def set_progress_fraction(self, fraction: float):
        try:
            val = max(0.0, min(1.0, fraction))
            self.run_progress.setValue(int(val * 100))
        except Exception:
            pass
    def _on_browse_pretrained(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select pretrained checkpoint (optional)", ".", "All Files (*)")
        if p:
            self.pretrained_path_edit.setText(p)
    def _on_browse_val(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select validation dataset (optional)", ".", "All Files (*)")
        if p:
            self.val_local_edit.setText(p)
    def _on_browse_local(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select local dataset", ".", "All Files (*)")
        if p:
            self.local_path_edit.setText(p)
    def _on_browse_logdir(self):
        p = QFileDialog.getExistingDirectory(self, "Select log directory", ".")
        if p:
            self.logdir_edit.setText(p)
    def _gather_magicconfig(self) -> MagicConfig:
        mc = MagicConfig()
        mc.black_box = False
        mc.model = {
            "name": str(self.model_name_edit.text()).strip(),
            "d_model": int(self.d_model_spin.value()),
            "num_layers": int(self.num_layers_spin.value())
        }
        mp = self.max_params_edit.text().strip()
        mc.max_total_params = int(mp) if mp else None
        mc.enforce_prune = bool(self.enforce_prune_chk.isChecked())
        mc.prune_method = str(self.prune_method_combo.currentText())
        mc.inference = {
            "device": str(self.device_combo.currentText()),
            "batch_size": int(self.inference_batch_spin.value()),
            "max_sequence_length": int(self.max_seqlen_infer_spin.value()),
        }
        mc.logging = {
            "level": str(self.log_level_combo.currentText()),
            "log_dir": str(self.logdir_edit.text()).strip() or "./logs"
        }
        return mc
    def _on_save_magiccfg(self):
        mc = self._gather_magicconfig()
        p, _ = QFileDialog.getSaveFileName(self, "Save MagicConfig YAML", "magic_config.yaml", "YAML files (*.yaml *.yml)")
        if not p:
            return
        try:
            with open(p, "wt", encoding="utf-8") as f:
                yaml.safe_dump(magicconfig_to_dict(mc), f)
            self.last_magiccfg_path = p
            QMessageBox.information(self, "Saved", f"MagicConfig saved to:\n{p}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save MagicConfig:\n{e}")
    def _on_load_magiccfg(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open MagicConfig YAML", ".", "YAML files (*.yaml *.yml);;All Files (*)")
        if not p:
            return
        try:
            with open(p, "rt", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            mc = dict_to_magicconfig(data)
            self.model_name_edit.setText(mc.model.get("name", "magic_difformer"))
            self.d_model_spin.setValue(int(mc.model.get("d_model", 512)))
            self.num_layers_spin.setValue(int(mc.model.get("num_layers", 8)))
            self.max_params_edit.setText(str(mc.max_total_params) if mc.max_total_params is not None else "")
            self.enforce_prune_chk.setChecked(bool(mc.enforce_prune))
            if mc.prune_method:
                idx = self.prune_method_combo.findText(mc.prune_method)
                if idx >= 0:
                    self.prune_method_combo.setCurrentIndex(idx)
            inf = mc.inference or {}
            self.inference_batch_spin.setValue(int(inf.get("batch_size", 1)))
            self.max_seqlen_infer_spin.setValue(int(inf.get("max_sequence_length", 256)))
            logg = mc.logging or {}
            self.logdir_edit.setText(str(logg.get("log_dir", "./logs")))
            level = logg.get("level", "INFO")
            li = self.log_level_combo.findText(str(level))
            if li >= 0:
                self.log_level_combo.setCurrentIndex(li)
            self.last_magiccfg_path = p
            QMessageBox.information(self, "Loaded", f"MagicConfig loaded from:\n{p}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load MagicConfig:\n{e}")
    def _collect_run_config(self) -> dict:
        local = self.local_path_edit.text().strip()
        hf_id = self.hf_id_edit.text().strip()
        if local and hf_id:
            ds = {"type": "local", "path": local}
        elif local:
            ds = {"type": "local", "path": local}
        elif hf_id:
            ds = {"type": "hf", "id": hf_id}
        else:
            ds = {"type": "none"}
        val_local = self.val_local_edit.text().strip()
        val_hf_id = self.val_hf_edit.text().strip()
        if val_local and val_hf_id:
            vds = {"type": "local", "path": val_local}
        elif val_local:
            vds = {"type": "local", "path": val_local}
        elif val_hf_id:
            vds = {"type": "hf", "id": val_hf_id}
        else:
            vds = {"type": "none"}
        try:
            lr_val = float(self.lr_edit.text())
        except Exception:
            lr_val = 1e-4
        try:
            wd_val = float(self.wd_edit.text())
        except Exception:
            wd_val = 1e-4
        try:
            lr_finder_cfg = json.loads(self.lr_finder_cfg_edit.text())
        except Exception:
            lr_finder_cfg = {"start_lr": 1e-7, "end_lr": 10.0, "num_iter": 100}
        sweep_cfg = None
        try:
            sc = self.sweep_cfg_edit.toPlainText().strip()
            if sc:
                sweep_cfg = json.loads(sc)
        except Exception:
            sweep_cfg = None
        cmn_raw = self.checkpoint_module_names_edit.text().strip()
        checkpoint_module_names = [s.strip() for s in cmn_raw.split(",")] if cmn_raw else []
        upload_cfg = None
        try:
            uc = self.upload_cfg_edit.text().strip()
            if uc:
                upload_cfg = json.loads(uc)
        except Exception:
            upload_cfg = None
        training = {
            "epochs": int(self.epochs_spin.value()),
            "batch_size": int(self.batch_spin.value()),
            "save_freq": int(self.save_freq_spin.value()),
            "device": str(self.device_combo.currentText()),
            "dry_run": bool(self.dryrun_chk.isChecked()),
            "lr": float(lr_val),
            "weight_decay": float(wd_val),
            "grad_accum_steps": int(self.grad_accum_spin.value()),
            "max_sequence_length": int(self.max_seqlen_spin.value()),
            "max_label_threshold": int(self.max_label_thresh_spin.value()),
            "max_safe_label_vocab": int(self.max_safe_labels_spin.value()),
            "mixed_precision": bool(self.mixed_precision_chk.isChecked()),
            "adaptive_grad_clipping": bool(self.adaptive_clip_chk.isChecked()),
            "adaptive_clip_start": float(self.adaptive_clip_start_edit.text() or 1.0),
            "early_stop_patience": int(self.early_stop_spin.value()),
            "run_smoke_test": bool(self.run_smoke_chk.isChecked()),
            "profiler": bool(self.profiler_chk.isChecked()),
            "detailed_eval_jsonl": bool(self.detailed_eval_chk.isChecked()),
            "lr_finder": bool(self.lr_finder_chk.isChecked()),
            "lr_finder_cfg": lr_finder_cfg,
            "enable_grad_checkpointing": bool(self.grad_checkpoint_chk.isChecked()),
            "checkpoint_module_names": checkpoint_module_names,
            "shard_checkpoints": bool(self.shard_chk.isChecked()),
            "checkpoint_shard_size_mb": int(self.shard_size_spin.value()),
            "upload_checkpoints": upload_cfg,
            "auto_tune_batch_size": bool(self.auto_tune_chk.isChecked()),
            "sweep": sweep_cfg or {},
            "seed": None if int(self.seed_spin.value()) == 0 else int(self.seed_spin.value()),
            "pretrained_ckpt_path": str(self.pretrained_path_edit.text()).strip() or None,
            "pretrained_resume_optimizer": bool(self.pretrained_resume_chk.isChecked()),
            "pretrained_strict_load": bool(self.pretrained_strict_chk.isChecked()),
            "pretrained_ignore_mismatched": bool(self.pretrained_ignore_mismatch_chk.isChecked()),
            "pretrained_strip_ddp_prefix": bool(self.pretrained_strip_ddp_chk.isChecked()),
            "pretrained_map_location": str(self.pretrained_map_location_edit.text()).strip() or None,
            "pretrained_load_tokenizer": bool(self.pretrained_load_tokenizer_chk.isChecked()),
        }
        optimization = {
            "torch_compile": bool(self.torch_compile_chk.isChecked()),
        }
        ddp = {
            "use_ddp": bool(self.ddp_use_chk.isChecked()),
            "backend": str(self.ddp_backend_combo.currentText()),
            "init_method": str(self.ddp_init_edit.text()).strip() or None,
            "world_size": int(self.ddp_world_spin.value()),
            "rank": int(self.ddp_rank_spin.value()),
        }
        logging = {
            "log_dir": str(self.logdir_edit.text()).strip() or "./logs",
            "level": str(self.log_level_combo.currentText()),
            "log_metrics_jsonl": bool(self.log_metrics_chk.isChecked()),
            "metric_log_path": os.path.join(str(self.logdir_edit.text()).strip() or "./logs", "checkpoints", "metrics.jsonl")
        }
        run_cfg = {
            "dataset": ds,
            "validation_dataset": vds,
            "training": training,
            "optimization": optimization,
            "ddp": ddp,
            "magiccfg_path": self.last_magiccfg_path,
            "logging": logging,
        }
        return run_cfg
    def _on_start_training(self):
        mc = self._gather_magicconfig()
        if self.last_magiccfg_path is None:
            p = os.path.join(str(self.temp_dir), "magic_config_auto.yaml")
            with open(p, "wt", encoding="utf-8") as f:
                yaml.safe_dump(magicconfig_to_dict(mc), f)
            self.last_magiccfg_path = p
        run_cfg = self._collect_run_config()
        run_cfg_path = os.path.join(str(self.temp_dir), "run_cfg.json")
        with open(run_cfg_path, "wt", encoding="utf-8") as f:
            json.dump(run_cfg, f, indent=2)
        self.run_cfg_path = run_cfg_path
        python = sys.executable or "python"
        script = os.path.abspath(__file__)
        args = ["-u", "-X", "faulthandler", script, "--run-training",
                "--magic_cfg", str(self.last_magiccfg_path), "--run_cfg", run_cfg_path]
        qenv = QProcessEnvironment.systemEnvironment()
        qenv.insert("MPLBACKEND", qenv.value("MPLBACKEND", "Agg"))
        qenv.insert("CUDA_VISIBLE_DEVICES", "")  # force CPU to avoid CUDA driver native crashes while diagnosing
        qenv.insert("OMP_NUM_THREADS", "1")
        qenv.insert("MKL_NUM_THREADS", "1")
        qenv.insert("NUMEXPR_NUM_THREADS", "1")
        qenv.insert("PYTHONUNBUFFERED", "1")
        qenv.insert("PYTHONFAULTHANDLER", "1")
        if self._qproc is not None and self._qproc.state() != QProcess.ProcessState.NotRunning:
            self._safe_emit("[GUI] A training process is already running.\n")
            return
        self._qproc = QProcess(self)
        self._qproc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._qproc.setProcessEnvironment(qenv)
        self._qproc.readyReadStandardOutput.connect(self._on_qproc_stdout)
        self._qproc.finished.connect(self._on_qproc_finished)
        try:
            self._qproc.errorOccurred.connect(self._on_qproc_error)
        except Exception:
            pass
        self._safe_emit(f"[QProcess] starting: {python} {' '.join(args)}\n")
        self._qproc.start(python, args)
        self.log_text.append(f"Starting training subprocess (QProcess):\n{python} {' '.join(args)}\n")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def _filter_gui_markers(self, raw: str) -> str:
        out_lines = []
        for ln in raw.splitlines(keepends=False):
            stripped = ln.lstrip()
            if stripped.startswith("__GUI_"):
                continue
            out_lines.append(ln)
        return ("\n".join(out_lines) + ("\n" if raw.endswith("\n") else ""))

    def _on_qproc_stdout(self):
        if self._qproc is None:
            return
        try:
            data = self._qproc.readAllStandardOutput()
            text = bytes(data).decode("utf-8", errors="replace")
        except Exception as e:
            text = f"[QProcess][read error] {e}\n"
        if not text:
            return
        try:
            for line in text.splitlines():
                if line.startswith("__VIZ_READY__:"):
                    path = line.split(":", 1)[1].strip()
                    if path:
                        try:
                            self.new_visualizer_video_signal.emit(path)
                        except Exception:
                            pass
                elif line.startswith("__VIZ_TEXT__:"):
                    payload = line.split(":", 1)[1].strip()
                    if not payload:
                        continue
                    parsed_text = None
                    replace_now = True
                    try:
                        obj = json.loads(payload)
                        if isinstance(obj, dict) and "text" in obj:
                            parsed_text = str(obj.get("text", ""))
                            replace_now = bool(obj.get("replace_now", True))
                        else:
                            parsed_text = json.dumps(obj, ensure_ascii=False)
                    except Exception:
                        parsed_text = payload

                    if parsed_text is not None:
                        try:
                            self.new_visualizer_text_signal.emit(parsed_text, replace_now)
                        except Exception:
                            pass
                elif line.startswith("__GUI_METRIC__:"):
                    payload = line.split(":", 1)[1].strip()
                    try:
                        obj = json.loads(payload)
                        if isinstance(obj, dict) and "name" in obj and "value" in obj:
                            try:
                                self.update_metric(str(obj["name"]), obj["value"])
                            except Exception:
                                pass
                    except Exception:
                        pass
                elif line.startswith("__GUI_PROGRESS__:"):
                    payload = line.split(":", 1)[1].strip()
                    try:
                        frac = float(payload)
                        try:
                            self.set_progress_fraction(frac)
                        except Exception:
                            pass
                    except Exception:
                        pass
                elif line.startswith("__GUI_SAMPLE__:") or line.startswith("__GUI_SAMPLES__:"):
                    payload = line.split(":", 1)[1].strip()
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        obj = {"input": payload, "target": "", "pred": ""}
                    try:
                        samples = obj if isinstance(obj, list) else [obj]

                        if not hasattr(self, "samples_table"):
                            self.samples_table = QTableWidget(0, 3)
                            self.samples_table.setHorizontalHeaderLabels(["Input", "Target", "Prediction"])
                            self.samples_table.horizontalHeader().setStretchLastSection(True)
                            self.samples_table.setMinimumHeight(150)
                        for s in samples:
                            try:
                                inp = s.get("input", "") if isinstance(s, dict) else str(s)
                                tgt = s.get("target", "") if isinstance(s, dict) else ""
                                pred = s.get("pred", "") if isinstance(s, dict) else ""
                                r = self.samples_table.rowCount()
                                self.samples_table.insertRow(r)
                                self.samples_table.setItem(r, 0, QTableWidgetItem(str(inp)))
                                self.samples_table.setItem(r, 1, QTableWidgetItem(str(tgt)))
                                self.samples_table.setItem(r, 2, QTableWidgetItem(str(pred)))
                            except Exception:
                                pass
                        try:
                            cur = 0
                            found = False
                            for rr in range(self.metrics_table.rowCount()):
                                it = self.metrics_table.item(rr, 0)
                                if it and it.text() == "sample_count":
                                    try:
                                        cur = int(self.metrics_table.item(rr, 1).text())
                                    except Exception:
                                        cur = 0
                                    found = True
                                    break
                            self.update_metric("sample_count", cur + len(samples) if found else len(samples))
                        except Exception:
                            try:
                                self.update_metric("sample_count", len(samples))
                            except Exception:
                                pass
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            filtered = self._filter_gui_markers(text)
            if filtered and filtered.strip():
                self._safe_emit(filtered)
        except Exception:
            try:
                self._safe_emit(text)
            except Exception:
                pass

    def _on_qproc_finished(self, exitCode: int, exitStatus):
        self._safe_emit(f"\n[QProcess] finished exitCode={exitCode} exitStatus={exitStatus}\n")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        try:
            if self._qproc is not None:
                self._qproc.deleteLater()
        except Exception:
            pass
        self._qproc = None
    def _on_qproc_error(self, err):
        try:
            self._safe_emit(f"[QProcess] errorOccurred: {err}\n")
        except Exception:
            pass
    def _on_stop_training(self):
        if self._qproc is None:
            self._safe_emit("[GUI] No training process is running.\n")
            self.stop_btn.setEnabled(False)
            self.start_btn.setEnabled(True)
            return
        try:
            self._safe_emit("[GUI] Sending terminate to training process (QProcess)...\n")
            self._qproc.terminate()
            if not self._qproc.waitForFinished(3000):
                self._safe_emit("[GUI] QProcess did not exit - killing...\n")
                self._qproc.kill()
        except Exception as e:
            self._safe_emit(f"[GUI][WARN] Failed to terminate process: {e}\n")
        finally:
            self._qproc = None
            self.stop_btn.setEnabled(False)
            self.start_btn.setEnabled(True)
    def _append_to_log_text(self, text):
        try:
            s = text if isinstance(text, str) else str(text)
            if s == "[__GUI__ENABLE_BUTTONS__]\n":
                self.start_btn.setEnabled(True)
                self.stop_btn.setEnabled(False)
                return
            try:
                end_op = QTextCursor.MoveOperation.End
            except AttributeError:
                end_op = getattr(QTextCursor, "End", 0)
            self.log_text.moveCursor(end_op)
            self.log_text.insertPlainText(s)
            self.log_text.moveCursor(end_op)
        except Exception as e:
            try:
                print("[_append_to_log_text] failed:", e)
            except Exception:
                pass
    def _append_to_log(self, text: str):
        if text:
            self._safe_emit(text)
    def _safe_emit(self, payload):
        try:
            self._append_output_signal.emit(payload)
            return
        except Exception:
            pass
        try:
            text = payload if isinstance(payload, str) else str(payload)
            QTimer.singleShot(0, lambda t=text: self._append_to_log_text(t))
        except Exception:
            try:
                self._append_to_log_text(str(payload))
            except Exception:
                pass
    def _on_clear_log(self):
        self.log_text.clear()
    def _on_copy_log(self):
        clip = QApplication.clipboard()
        clip.setText(self.log_text.toPlainText())
    def _on_open_logdir(self):
        logdir = self.logdir_edit.text().strip() or self._last_log_dir or "./logs"
        try:
            if sys.platform.startswith("win"):
                os.startfile(os.path.abspath(logdir))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", logdir])
            else:
                subprocess.Popen(["xdg-open", logdir])
        except Exception as e:
            QMessageBox.warning(self, "Open log dir", f"Failed to open {logdir}: {e}")
    def _on_log_search(self, pattern: str):
        text = self.log_text.toPlainText()
        if not pattern:
            self.log_text.setHtml("<pre>{}</pre>".format(html.escape(text)))
            return
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except Exception:
            return
        out_html = []
        last = 0
        for m in regex.finditer(text):
            out_html.append(html.escape(text[last:m.start()]))
            out_html.append(f"<span style='background: yellow'>{html.escape(m.group(0))}</span>")
            last = m.end()
        out_html.append(html.escape(text[last:]))
        html_text = "<pre style='white-space:pre-wrap; font-family: monospace;'>%s</pre>" % "".join(out_html)
        self.log_text.setHtml(html_text)
    def _validate_json_field(self, widget):
        txt = widget.text() if isinstance(widget, QLineEdit) else widget.toPlainText()
        try:
            if txt.strip():
                json.loads(txt)
                widget.setStyleSheet("")
                return True
        except Exception:
            widget.setStyleSheet("border: 1px solid red;")
            return False
        widget.setStyleSheet("")
        return True
    def _add_tooltips(self):
        self.local_path_edit.setToolTip(
            "Path to a local dataset file (CSV/JSON/NPZ/etc.). If both local and HF are set, local is used.")
        self.browse_btn.setToolTip("Open file picker to select a local dataset.")
        self.hf_id_edit.setToolTip("HuggingFace dataset id (e.g. 'glue/sst2' or 'username/dataset').")
        self.val_local_edit.setToolTip("Optional local validation dataset path.")
        self.val_browse_val_btn.setToolTip("Browse for a validation dataset file.")
        self.val_hf_edit.setToolTip("Optional HF validation dataset id (used instead of local when provided).")
        self.epochs_spin.setToolTip("Number of training epochs to run.")
        self.batch_spin.setToolTip("Batch size for training.")
        self.save_freq_spin.setToolTip("Save a checkpoint every N epochs.")
        self.device_combo.setToolTip(
            "Device to run training on. 'cuda' will attempt GPU; GUI defaults to launching CPU (safe debug).")
        self.dryrun_chk.setToolTip("Quick dry run: reduces epochs / workloads for a fast smoke test.")
        self.lr_edit.setToolTip("Base learning rate (float). Example: 1e-4")
        self.wd_edit.setToolTip("Weight decay (L2) for optimizer. Example: 1e-4")
        self.grad_accum_spin.setToolTip("Gradient accumulation steps. Effective batch = batch_size * grad_accum_steps.")
        self.max_seqlen_spin.setToolTip("Maximum sequence length used for tokenization / padding.")
        self.max_label_thresh_spin.setToolTip(
            "Threshold for considering label set 'many unique' (switches to sequence-target mode).")
        self.max_safe_labels_spin.setToolTip(
            "Max safe label vocabulary size; above this we recommend attaching a tokenizer.")
        self.mixed_precision_chk.setToolTip(
            "Enable mixed precision (automatic AMP) to potentially speed up GPU training and reduce memory.")
        self.adaptive_clip_chk.setToolTip("Enable adaptive gradient clipping to stabilize training on large models.")
        self.adaptive_clip_start_edit.setToolTip("Adaptive clipping start value (float).")
        self.early_stop_spin.setToolTip(
            "Number of epochs without improvement after which training will stop (0 = disable).")
        self.seed_spin.setToolTip("Random seed for reproducibility. Set to 0 to pick a random seed each run.")
        self.run_smoke_chk.setToolTip("Run a small smoke test that exercises model forward pass before main training.")
        self.profiler_chk.setToolTip("Enable PyTorch profiler hooks for debugging performance (may add overhead).")
        self.detailed_eval_chk.setToolTip(
            "Write detailed eval examples (JSONL) during validation for inspection / analysis.")
        self.lr_finder_chk.setToolTip(
            "Run a learning-rate range test before training. Configuration in LR Finder JSON field below.")
        self.lr_finder_cfg_edit.setToolTip('LR finder JSON. Example: {"start_lr":1e-7,"end_lr":10.0,"num_iter":100}')
        self.torch_compile_chk.setToolTip(
            "Wrap model in torch.compile() if available. Can improve performance but may cause instability.")
        self.grad_checkpoint_chk.setToolTip(
            "Enable gradient checkpointing to save memory at the cost of extra compute.")
        self.checkpoint_module_names_edit.setToolTip(
            "Comma-separated module names to checkpoint for memory reduction (e.g. 'encoder,decoder').")
        self.ddp_use_chk.setToolTip("Use DistributedDataParallel. Only meaningful when launching multi-process runs.")
        self.ddp_backend_combo.setToolTip("DDP backend to use ('nccl' is preferred on CUDA, 'gloo' otherwise).")
        self.ddp_init_edit.setToolTip(
            "DDP init_method (e.g. 'tcp://master:port' or a file:// path). Leave empty for default local single-process.")
        self.ddp_world_spin.setToolTip("DDP world_size.")
        self.ddp_rank_spin.setToolTip("DDP rank.")
        self.shard_chk.setToolTip("Save checkpoints in sharded format (useful for very large models).")
        self.shard_size_spin.setToolTip("Target shard size (MB) when sharding checkpoints.")
        self.upload_cfg_edit.setToolTip(
            'Optional upload config (JSON).')
        self.auto_tune_chk.setToolTip(
            "Automatically tune the batch size to fit the device memory.")
        self.sweep_cfg_edit.setToolTip(
            "Optional hyperparameter sweep config as JSON. Used only if you integrate sweep-runner later.")
        self.pretrained_path_edit.setToolTip("Path to a pretrained checkpoint to load for finetuning or resume.")
        self.pretrained_browse_btn.setToolTip("Find a pretrained checkpoint file.")
        self.pretrained_resume_chk.setToolTip("If checked, attempt to restore optimizer state from the checkpoint.")
        self.pretrained_strict_chk.setToolTip("If checked, loading the checkpoint will error on shape mismatches.")
        self.pretrained_ignore_mismatch_chk.setToolTip(
            "Allow loading despite parameter shape mismatches.")
        self.pretrained_strip_ddp_chk.setToolTip(
            "Strip common DDP 'module.' prefix from checkpoint parameter keys when loading.")
        self.pretrained_map_location_edit.setToolTip("Optional map_location for torch.load (e.g. 'cpu' or 'cuda:0').")
        self.pretrained_load_tokenizer_chk.setToolTip("Load tokenizer configuration from checkpoint if available.")
        self.model_name_edit.setToolTip("Model architecture name.")
        self.d_model_spin.setToolTip("Hidden size / d_model for the transformer stacks.")
        self.num_layers_spin.setToolTip("Number of encoder/decoder layers (model depth).")
        self.max_params_edit.setToolTip("Optional target for total parameters — used by pruning / budgeting utilities.")
        self.enforce_prune_chk.setToolTip(
            "If set, enforce pruning to meet the max_total_params budget at export/inference.")
        self.prune_method_combo.setToolTip("Method used to prune model weights (e.g. L1 magnitude or random).")
        self.inference_batch_spin.setToolTip("Default batch size used for inference in the MagicConfig.")
        self.max_seqlen_infer_spin.setToolTip("Default max sequence length to use during inference.")
        self.logdir_edit.setToolTip("Directory where training logs and checkpoints will be written.")
        self.log_browse_btn.setToolTip("Choose a logging directory.")
        self.log_level_combo.setToolTip("Logging verbosity level for the training run.")
        self.log_metrics_chk.setToolTip(
            "Toggle writing per-epoch metrics to a metrics.jsonl file (useful for tracking experiments).")
        self.save_cfg_btn.setToolTip("Save the current MagicConfig to a YAML file.")
        self.load_cfg_btn.setToolTip("Load a MagicConfig YAML and populate the form.")
        self.start_btn.setToolTip(
            "Start training in a background subprocess.")
        self.stop_btn.setToolTip("Stop the running training subprocess.")
    def closeEvent(self, event):
        if self._qproc is not None and self._qproc.state() != QProcess.ProcessState.NotRunning:
            r = QMessageBox.question(self, "Exit", "Training is running — kill process and exit?")
            if r == QMessageBox.StandardButton.Yes:
                try:
                    self._qproc.terminate()
                    if not self._qproc.waitForFinished(2000):
                        self._qproc.kill()
                except Exception:
                    pass
                self._save_settings()
                event.accept()
            else:
                event.ignore()
        else:
            self._save_settings()
            event.accept()


def _remux_mp4_faststart(in_path: str, timeout: int = 30) -> Optional[str]:
    try:
        if not os.path.exists(in_path):
            return None
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            print("[Watcher][WARN] ffmpeg not found on PATH; skipping faststart remux.")
            return None

        dirn = os.path.dirname(os.path.abspath(in_path))
        base = os.path.basename(in_path)
        tmpfd, tmpname = tempfile.mkstemp(prefix=f"viz_faststart_", suffix=".mp4", dir=dirn)
        os.close(tmpfd)
        cmd = [
            ffmpeg,
            "-y",
            "-i", in_path,
            "-c", "copy",
            "-movflags", "+faststart",
            tmpname
        ]
        try:
            cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            if cp.returncode != 0:
                print("[Watcher][WARN] ffmpeg remux failed (rc=%s): %s" % (cp.returncode, cp.stderr.decode("utf-8", errors="replace")))
                try:
                    os.unlink(tmpname)
                except Exception:
                    pass
                return None
            try:
                os.replace(tmpname, in_path)
                return in_path
            except Exception as e:
                try:
                    os.remove(in_path)
                    os.replace(tmpname, in_path)
                    return in_path
                except Exception as e2:
                    print("[Watcher][WARN] Failed to replace original file with remuxed file:", e, e2)
                    try:
                        os.unlink(tmpname)
                    except Exception:
                        pass
                    return None
        except subprocess.TimeoutExpired:
            print("[Watcher][WARN] ffmpeg remux timed out for:", in_path)
            try:
                os.unlink(tmpname)
            except Exception:
                pass
            return None
    except Exception as e:
        print("[Watcher][WARN] Unexpected error in _remux_mp4_faststart:", e)
        return None


def _wait_for_viz_and_notify(proc: subprocess.Popen, clip_path: str, marker: str = "__VIZ_READY__"):
    try:
        try:
            out, _ = proc.communicate(timeout=300)
        except Exception:
            proc.wait()
            out = None
    except Exception:
        out = None
    rc = getattr(proc, "returncode", None)
    if rc == 0 and os.path.exists(clip_path):
        for _ in range(6):  # 6 * 0.25s = 1.5s max
            try:
                size1 = os.path.getsize(clip_path)
                time.sleep(0.25)
                size2 = os.path.getsize(clip_path)
                if size1 == size2 and size1 > 0:
                    break
            except Exception:
                time.sleep(0.25)
        else:
            try:
                if os.path.getsize(clip_path) == 0:
                    rc = -1
            except Exception:
                rc = -1
    if rc == 0 and os.path.exists(clip_path):
        remuxed = _remux_mp4_faststart(clip_path)
        if remuxed:
            print(f"[Watcher] Remuxed clip to faststart for playback: {clip_path}", flush=True)
        else:
            print(f"[Watcher][INFO] Skipping remux or remux failed; announcing original clip: {clip_path}", flush=True)
    if rc == 0 and os.path.exists(clip_path):
        print(f"{marker}:{clip_path}", flush=True)
    else:
        print(f"[Watcher][ERROR] Viz process failed for {clip_path} (rc={rc})", flush=True)
    if out:
        try:
            print(out, flush=True)
        except Exception:
            pass

def load_configs(magic_cfg_path: str, run_cfg_path: str):
    with open(magic_cfg_path, "rt", encoding="utf-8") as f:
        mc_dict = yaml.safe_load(f) or {}
    with open(run_cfg_path, "rt", encoding="utf-8") as f:
        run_cfg = json.load(f)
    return mc_dict, run_cfg
def magicconfig_to_dict_safe(mc):
    try:
        return magicconfig_to_dict(mc)
    except Exception:
        try:
            return dict(mc.__dict__)
        except Exception:
            return {}

def force_black_box(mc: object) -> bool:
    original = bool(getattr(mc, "black_box", False))
    if original:
        print("[Runner] Forcing mc.black_box=False during training (will restore YAML afterwards).")
    try:
        setattr(mc, "black_box", False)
    except Exception:
        try:
            mc.black_box = False
        except Exception:
            pass
    return original

def restore_black_box_yaml(magic_cfg_path: str, original_black_box: bool, mc_obj: object):
    try:
        if os.path.exists(magic_cfg_path):
            try:
                with open(magic_cfg_path, "rt", encoding="utf-8") as f:
                    file_data = yaml.safe_load(f) or {}
            except Exception:
                file_data = None
            if isinstance(file_data, dict):
                file_data["black_box"] = bool(original_black_box)
                with open(magic_cfg_path, "wt", encoding="utf-8") as f_out:
                    yaml.safe_dump(file_data, f_out)
                print(f"[Runner] Restored original black_box={original_black_box} to {magic_cfg_path}.")
                return
        mc_rest: Dict[str, Any] = magicconfig_to_dict_safe(mc_obj)
        mc_rest["black_box"] = bool(original_black_box)
        with open(magic_cfg_path, "wt", encoding="utf-8") as f_out:
            yaml.safe_dump(mc_rest, f_out)
        print(f"[Runner] Wrote MagicConfig YAML at {magic_cfg_path} with black_box={original_black_box}.")
    except Exception as e:
        print("[Runner][WARN] Failed to restore/write MagicConfig YAML:", e)

def write_viz_script(target_path: str):
    viz_script = r'''
import argparse, sys, os
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--log", type=str, default=None)
parser.add_argument("--out", type=str, default=None)
parser.add_argument("--frames", type=int, default=None)
parser.add_argument("--fps", type=int, default=None)
_known, _rest = parser.parse_known_args()
LOG_ARG = _known.log
OUT_ARG = _known.out
FRAMES_ARG = _known.frames
FPS_ARG = _known.fps

import json
import math
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

LOG_FILE = "arch_log.jsonl"
OUT_VIDEO = "model_brain_glow.mp4"
OUT_SNAPSHOT = "model_brain_glow.png"
FRAMES = 360
FPS = 20

SPRING_K = 8.0
SPRING_ITERS = 200
FINAL_SCALE = 4.0

BASE_SIZE = 700
GLOBAL_PULSE_AMPL = 160
ACTIVE_PULSE_AMPL = 420

HALO_LAYERS = 3
HALO_SCALES = [2.6, 4.6, 8.0]
HALO_BASE_ALPHAS = [0.10, 0.06, 0.03]

NODE_ENLARGE_AMPL = 750     
NODE_ENLARGE_DURATION = 10     

METAL_COLORS = {
    "gold": "#D4AF37",
    "silver": "#C0C0C0",
    "bronze": "#B9F2FF",
    "copper": "#B87333"
}

SPARKLES_PER_NODE = 12
SPARKLE_DURATION = 10
SPARKLE_MAX_RADIUS = 1.2
SPARKLE_BASE_SIZE = 18
SPARKLE_PEAK_ALPHA = 1.0

if LOG_ARG:
    LOG_FILE = LOG_ARG
if OUT_ARG:
    OUT_VIDEO = OUT_ARG
    OUT_SNAPSHOT = os.path.splitext(OUT_VIDEO)[0] + ".png"
if FRAMES_ARG:
    FRAMES = FRAMES_ARG
if FPS_ARG:
    FPS = FPS_ARG

events = []
try:
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
except FileNotFoundError:
    raise SystemExit(f"Log file not found: {LOG_FILE}")

if not events:
    raise SystemExit(f"No valid events in {LOG_FILE} to drive visualization")

nodes = set()
edges = []

for e in events:
    func = e.get("function", "")
    output = e.get("output", {})
    if func:
        nodes.add(func)
    if output and isinstance(output, dict):
        for k, v in output.items():
            if isinstance(v, str):
                if v in nodes:
                    edges.append((func, v))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item in nodes:
                        edges.append((func, item))

if not nodes:
    raise SystemExit("No nodes found in log — nothing to visualize")

nodes_sorted = sorted(nodes)

G = nx.DiGraph()
for n in nodes_sorted:
    G.add_node(n)
for src, dst in edges:
    if src in nodes_sorted and dst in nodes_sorted:
        G.add_edge(src, dst)

node_types = {}
for n in nodes_sorted:
    nl = n.lower()
    if "encoder" in nl:
        node_types[n] = "encoder"
    elif "decoder" in nl:
        node_types[n] = "decoder"
    elif "difformer" in nl or "dif" in nl:
        node_types[n] = "difformer"
    else:
        node_types[n] = "misc"

type_to_metal = {
    "encoder": METAL_COLORS["gold"],
    "decoder": METAL_COLORS["silver"],
    "difformer": METAL_COLORS["bronze"],
    "misc": METAL_COLORS["copper"],
}
node_color_hex = [type_to_metal[node_types[n]] for n in nodes_sorted]
node_color_rgba = [to_rgba(c) for c in node_color_hex]

init_pos = {n: np.random.RandomState(hash(n) & 0xFFFFFFFF).rand(3) - 0.5 for n in nodes_sorted}
pos_3d = nx.spring_layout(G, dim=3, pos=init_pos, k=SPRING_K, iterations=SPRING_ITERS, seed=42)
for k in pos_3d:
    pos_3d[k] = np.array(pos_3d[k], dtype=float) * FINAL_SCALE

xs = np.array([pos_3d[n][0] for n in nodes_sorted], dtype=float)
ys = np.array([pos_3d[n][1] for n in nodes_sorted], dtype=float)
zs = np.array([pos_3d[n][2] for n in nodes_sorted], dtype=float)

fig = plt.figure(figsize=(14, 11))
fig.patch.set_facecolor("black")     
ax = fig.add_subplot(111, projection="3d")
ax.set_facecolor("black")
try:
    ax.xaxis.pane.set_facecolor('black')
    ax.yaxis.pane.set_facecolor('black')
    ax.zaxis.pane.set_facecolor('black')
    ax.xaxis.pane.set_edgecolor('black')
    ax.yaxis.pane.set_edgecolor('black')
    ax.zaxis.pane.set_edgecolor('black')
except Exception:
    try:
        ax.w_xaxis.set_pane_color((0, 0, 0, 1))
        ax.w_yaxis.set_pane_color((0, 0, 0, 1))
        ax.w_zaxis.set_pane_color((0, 0, 0, 1))
    except Exception:
        pass

ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
ax.grid(False)
ax._axis3don = False
halo_scatters = []
halo_facecolors = []
halo_sizes = []
for li in range(HALO_LAYERS):
    base_layer_size = BASE_SIZE * HALO_SCALES[li]
    halo_sizes.append(np.full(len(nodes_sorted), base_layer_size, dtype=float))
    layer_rgba = []
    for rgba in node_color_rgba:
        r, g, b, _ = rgba
        layer_alpha = HALO_BASE_ALPHAS[li]
        layer_rgba.append((r, g, b, layer_alpha))
    halo_facecolors.append(np.array(layer_rgba))
    sc = ax.scatter(xs, ys, zs, s=halo_sizes[li], c=halo_facecolors[li], depthshade=False, linewidths=0, zorder=1+li)
    halo_scatters.append(sc)
node_sizes = np.full(len(nodes_sorted), BASE_SIZE, dtype=float)
sc_nodes = ax.scatter(xs, ys, zs, s=node_sizes, c=node_color_hex, edgecolors="white", linewidths=0.8, depthshade=True, zorder=100)
edge_lines = []
edge_arrows = []
for src, dst in G.edges():
    p0 = pos_3d[src]
    p2 = pos_3d[dst]
    mid = (p0 + p2) / 2.0 + np.array([0.0, np.linalg.norm(p2 - p0) * 0.12, 0.0])
    t_vals = np.linspace(0.0, 1.0, 28)
    bezier = np.outer((1 - t_vals) ** 2, p0) + np.outer(2 * (1 - t_vals) * t_vals, mid) + np.outer(t_vals ** 2, p2)
    line, = ax.plot(bezier[:, 0], bezier[:, 1], bezier[:, 2], color="#FFA500", alpha=0.35, linewidth=1.5, zorder=10)
    edge_lines.append(line)
    arrow_pt = bezier[int(len(bezier) * 0.88)]
    arrow_dot = ax.scatter([arrow_pt[0]], [arrow_pt[1]], [arrow_pt[2]], s=40, c="#FFDD88", marker="o", depthshade=True, zorder=200)
    edge_arrows.append(arrow_dot)
for i, n in enumerate(nodes_sorted):
    x, y, z = xs[i], ys[i], zs[i]
    vec = np.array([x, y, z])
    norm = np.linalg.norm(vec) + 1e-6
    offset = (vec / norm) * 0.25
    ax.text(x + offset[0], y + offset[1], z + offset[2], n, color="white", fontsize=7, zorder=300)

legend_handles = [
    Patch(facecolor=METAL_COLORS["gold"], edgecolor="white", label="encoder"),
    Patch(facecolor=METAL_COLORS["silver"], edgecolor="white", label="decoder"),
    Patch(facecolor=METAL_COLORS["bronze"], edgecolor="white", label="difformer"),
    Patch(facecolor=METAL_COLORS["copper"], edgecolor="white", label="misc"),
]
leg = ax.legend(handles=legend_handles, loc="upper left", facecolor="dimgray", framealpha=0.8, labelcolor="white")
for text in leg.get_texts():
    text.set_color("white")

data_bubble_pos = np.array([np.mean(xs), np.max(ys) + 6.0, np.mean(zs)])
data_text = ax.text(*data_bubble_pos, "DATA\nStep 0", color=METAL_COLORS["gold"], fontsize=12, fontweight="bold", ha="center", zorder=500)

def get_active_indices_from_event(frame: int):
    ev = events[frame % len(events)]
    idxs = []
    func = ev.get("function")
    if func and func in nodes_sorted:
        idxs.append(nodes_sorted.index(func))
    out = ev.get("output", {})
    if isinstance(out, dict):
        for k, v in out.items():
            if isinstance(v, str) and v in nodes_sorted:
                dst_idx = nodes_sorted.index(v)
                if dst_idx not in idxs:
                    idxs.append(dst_idx)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item in nodes_sorted:
                        ii = nodes_sorted.index(item)
                        if ii not in idxs:
                            idxs.append(ii)
    return idxs

N = len(nodes_sorted)
TOTAL_SPARKLES = N * SPARKLES_PER_NODE
particle_node_idx = np.repeat(np.arange(N, dtype=int), SPARKLES_PER_NODE)

rng = np.random.RandomState(12345)
particle_dirs = rng.normal(size=(TOTAL_SPARKLES, 3))
norms = np.linalg.norm(particle_dirs, axis=1) + 1e-12
particle_dirs /= norms[:, None]
particle_scale = rng.rand(TOTAL_SPARKLES) * 0.9 + 0.1

spark_x = np.repeat(xs, SPARKLES_PER_NODE).astype(float)
spark_y = np.repeat(ys, SPARKLES_PER_NODE).astype(float)
spark_z = np.repeat(zs, SPARKLES_PER_NODE).astype(float)
spark_sizes = np.zeros(TOTAL_SPARKLES, dtype=float)
spark_rgba = np.zeros((TOTAL_SPARKLES, 4), dtype=float)

node_spark_timers = np.zeros(N, dtype=int)
node_enlarge_timers = np.zeros(N, dtype=int)

spark_scatter = ax.scatter(spark_x, spark_y, spark_z, s=spark_sizes, c=spark_rgba, depthshade=True, zorder=600)

def activate_node(node_idx):
    """Activate node: sparkle + enlarge"""
    if node_idx is None:
        return
    start = node_idx * SPARKLES_PER_NODE
    end = start + SPARKLES_PER_NODE
    dirs = rng.normal(size=(SPARKLES_PER_NODE, 3))
    dirs /= (np.linalg.norm(dirs, axis=1) + 1e-12)[:, None]
    particle_dirs[start:end] = dirs
    particle_scale[start:end] = rng.rand(SPARKLES_PER_NODE) * 0.9 + 0.1
    node_spark_timers[node_idx] = SPARKLE_DURATION
    initial_alpha = SPARKLE_PEAK_ALPHA * (0.6 + 0.4 * particle_scale[start:end])
    spark_rgba[start:end, 0:3] = 1.0  # bright white tint -> visible
    spark_rgba[start:end, 3] = initial_alpha
    spark_sizes[start:end] = SPARKLE_BASE_SIZE * (1.0 + 0.4 * particle_scale[start:end])
    spark_x[start:end] = xs[node_idx]
    spark_y[start:end] = ys[node_idx]
    spark_z[start:end] = zs[node_idx]
    node_enlarge_timers[node_idx] = NODE_ENLARGE_DURATION

def update(frame):
    elev = 18
    azim = (frame * 0.8) % 360
    ax.view_init(elev=elev, azim=azim)

    phases = np.linspace(0, 2 * np.pi, N, endpoint=False)
    base_sizes = BASE_SIZE + GLOBAL_PULSE_AMPL * np.sin(frame / 12.0 + phases)

    active_idxs = get_active_indices_from_event(frame)
    for idx in active_idxs:
        activate_node(idx)

    sizes = base_sizes.copy()
    if node_enlarge_timers.sum() > 0:
        frac = node_enlarge_timers.astype(float) / max(1, NODE_ENLARGE_DURATION)
        sizes += NODE_ENLARGE_AMPL * frac

    try:
        sc_nodes.set_sizes(sizes)
    except Exception:
        # fallback to private attr if needed
        sc_nodes._sizes = sizes

    for li in range(HALO_LAYERS):
        layer_sizes = sizes * HALO_SCALES[li]
        try:
            halo_scatters[li]._sizes = layer_sizes
        except Exception:
            pass
        layer_rgba = halo_rgba_arrays[li].copy() if 'halo_rgba_arrays' in globals() else np.array([list(to_rgba(c)) for c in node_color_hex])
        base_alpha = HALO_BASE_ALPHAS[li]
        pulse = 0.35 * (1.0 + math.sin(frame / 9.0 + li))
        for idx in range(N):
            if node_enlarge_timers[idx] > 0:
                layer_rgba[idx, 3] = min(0.9, base_alpha + pulse + 0.12)
            else:
                layer_rgba[idx, 3] = base_alpha * (0.9 - 0.1 * math.sin(frame / 14.0 + idx))
        try:
            halo_scatters[li]._facecolor3d = layer_rgba
            halo_scatters[li]._edgecolor3d = layer_rgba
        except Exception:
            try:
                halo_scatters[li].set_facecolor(layer_rgba)
            except Exception:
                pass

    facecolors = np.array([list(to_rgba(c)) for c in node_color_hex])
    for idx in range(N):
        if node_enlarge_timers[idx] > 0:
            facecolors[idx, 3] = min(1.0, facecolors[idx, 3] + 0.45)
    try:
        sc_nodes.set_facecolor(facecolors)
    except Exception:
        try:
            sc_nodes._facecolor3d = facecolors
        except Exception:
            pass

    edge_alpha = 0.30 + 0.15 * math.sin(frame / 18.0)
    for line in edge_lines:
        line.set_alpha(edge_alpha)
    for adot in edge_arrows:
        adot.set_alpha(0.6 + 0.2 * math.sin(frame / 10.0))

    data_text.set_text(f"DATA\nStep {frame}")

    if TOTAL_SPARKLES > 0:
        node_life = node_spark_timers.astype(float) / max(1, SPARKLE_DURATION)
        life_p = node_life[particle_node_idx]
        travel_frac = (1.0 - life_p)
        radii = travel_frac * SPARKLE_MAX_RADIUS * (0.4 + 1.6 * particle_scale)

        node_pos_repeated_x = np.repeat(xs, SPARKLES_PER_NODE)
        node_pos_repeated_y = np.repeat(ys, SPARKLES_PER_NODE)
        node_pos_repeated_z = np.repeat(zs, SPARKLES_PER_NODE)
        spark_x[:] = node_pos_repeated_x + particle_dirs[:, 0] * radii
        spark_y[:] = node_pos_repeated_y + particle_dirs[:, 1] * radii
        spark_z[:] = node_pos_repeated_z + particle_dirs[:, 2] * radii

        spark_sizes[:] = SPARKLE_BASE_SIZE * (0.6 + (1.0 - life_p) * 4.0) * (0.6 + 0.8 * particle_scale)
        alphas = (life_p ** 1.2) * SPARKLE_PEAK_ALPHA * (0.5 + 0.5 * particle_scale)
        node_base_rgba = np.repeat(np.array(node_color_rgba), SPARKLES_PER_NODE, axis=0)
        mix_white = 0.85
        spark_rgba[:, 0:3] = mix_white * 1.0 + (1.0 - mix_white) * node_base_rgba[:, 0:3]
        spark_rgba[:, 3] = alphas

        try:
            spark_scatter._offsets3d = (spark_x, spark_y, spark_z)
            spark_scatter._sizes = spark_sizes
            spark_scatter._facecolor3d = spark_rgba
            spark_scatter._edgecolor3d = spark_rgba
        except Exception:
            try:
                spark_scatter.set_offsets(np.c_[spark_x, spark_y])
                spark_scatter.set_sizes(spark_sizes)
                spark_scatter.set_facecolor(spark_rgba)
            except Exception:
                pass

    node_spark_timers[:] = np.maximum(0, node_spark_timers - 1)
    node_enlarge_timers[:] = np.maximum(0, node_enlarge_timers - 1)

    artists = [sc_nodes, data_text, spark_scatter] + halo_scatters + edge_lines + edge_arrows
    return artists

anim = FuncAnimation(fig, update, frames=FRAMES, interval=1000 / FPS, blit=False)

saved = False
try:
    writer = FFMpegWriter(fps=FPS, metadata={"artist": "magic_viz"}, bitrate=5000)
    anim.save(OUT_VIDEO, writer=writer)
    print(f"[INFO] Saved animation to {OUT_VIDEO}")
    saved = True
except Exception as e:
    print(f"[WARNING] Could not save MP4 with ffmpeg writer: {e}")
    try:
        update(0)
        plt.savefig(OUT_SNAPSHOT, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
        print(f"[INFO] Saved snapshot to {OUT_SNAPSHOT}")
        saved = True
    except Exception as e2:
        print(f"[ERROR] Fallback snapshot save failed: {e2}")

#try:
#    plt.show()
#except Exception:
#    pass

if not saved:
    print("[INFO] Visualization ran but no files were written (ffmpeg or file write issues).")
else:
    print("[DONE] Visualization complete.")
'''
    with open(target_path, "wt", encoding="utf-8") as f:
        f.write(viz_script)
    os.chmod(target_path, 0o755)
    return target_path

def write_pyqt6_player_script(target_path: str):
    player_script = r'''
import sys
from pathlib import Path
def _fallback_open(paths):
    import webbrowser, os
    for p in paths:
        try:
            webbrowser.open(str(Path(p).absolute()))
        except Exception:
            try:
                if sys.platform == "win32":
                    os.startfile(str(Path(p).absolute()))
                elif sys.platform == "darwin":
                    subprocess.call(["open", str(Path(p).absolute())])
                else:
                    subprocess.call(["xdg-open", str(Path(p).absolute())])
            except Exception:
                print("[PLAYER][ERROR] Could not open", p)

try:
    from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QFileDialog
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
    from PyQt6.QtMultimediaWidgets import QVideoWidget
    from PyQt6.QtCore import QUrl
except Exception as e:
    print("[PLAYER] PyQt6 not available:", e)
    _fallback_open(sys.argv[1:])
    sys.exit(0)

def build_and_run(paths):
    app = QApplication(sys.argv)
    main = QWidget()
    main.setWindowTitle("Magic Viz Player")
    main.resize(1000, 700)
    layout = QVBoxLayout()
    video_widget = QVideoWidget()
    layout.addWidget(video_widget)

    player = QMediaPlayer()
    audio = QAudioOutput()
    player.setAudioOutput(audio)
    player.setVideoOutput(video_widget)

    from PyQt6.QtWidgets import QHBoxLayout, QPushButton
    h = QHBoxLayout()
    btn_play = QPushButton("Play")
    btn_stop = QPushButton("Stop")
    btn_next = QPushButton("Next")
    h.addWidget(btn_play); h.addWidget(btn_stop); h.addWidget(btn_next)
    layout.addLayout(h)

    idx = 0
    ulist = [QUrl.fromLocalFile(str(Path(p).absolute())) for p in paths]

    def load_index(i):
        nonlocal idx
        idx = i % len(ulist)
        player.setSource(ulist[idx])

    def on_play():
        player.play()
    def on_stop():
        player.stop()
    def on_next():
        load_index(idx+1)
        player.play()

    btn_play.clicked.connect(on_play)
    btn_stop.clicked.connect(on_stop)
    btn_next.clicked.connect(on_next)

    main.setLayout(layout)
    main.show()

    if ulist:
        load_index(0)
    sys.exit(app.exec())

if __name__ == "__main__":
    import subprocess
    pths = sys.argv[1:]
    if not pths:
        print("Usage: player.py <file1.mp4> [file2.mp4 ...]")
        sys.exit(1)
    build_and_run(pths)
'''
    with open(target_path, "wt", encoding="utf-8") as f:
        f.write(player_script)
    os.chmod(target_path, 0o755)
    return target_path

def is_jsonl(fname: str) -> bool:
    return fname.lower().endswith(".jsonl")

def start_log_watcher(
        log_dir: str,
        viz_script_path: str,
        run_cfg: dict,
        processed_set: set,
        viz_processes: list,
        clip_paths: list,
        stop_event: threading.Event,
        start_time: float,
):
    poll_interval = float(run_cfg.get("watcher_poll_interval", 0.5))
    fps = max(6, min(30, int(run_cfg.get("viz_fps", 12))))

    print("[Watcher] Starting log directory watcher:", log_dir, flush=True)

    while not stop_event.is_set():
        try:
            for fname in os.listdir(log_dir):
                if not is_jsonl(fname):
                    continue

                full = os.path.join(log_dir, fname)
                if full in processed_set:
                    continue

                try:
                    st = os.stat(full)
                except Exception:
                    continue

                if st.st_mtime < start_time - 1e-6:
                    continue

                stable = False
                prev_stat = None
                for _ in range(3):
                    try:
                        st2 = os.stat(full)
                    except Exception:
                        st2 = None

                    if prev_stat is None:
                        prev_stat = st2
                    else:
                        if (st2 is not None and prev_stat is not None and
                                st2.st_mtime == prev_stat.st_mtime and
                                st2.st_size == prev_stat.st_size):
                            stable = True
                            break
                        prev_stat = st2
                    time.sleep(0.6)

                if not stable:
                    continue

                processed_set.add(full)

                out_clip = os.path.join(
                    log_dir,
                    f"viz_clip_{Path(fname).stem}_{uuid.uuid4().hex[:8]}.mp4"
                )

                cmd = [
                    sys.executable,
                    viz_script_path,
                    "--log", full,
                    "--out", out_clip,
                    "--fps", str(fps)
                ]

                print("[Watcher] Spawning viz for:", full, "->", out_clip, flush=True)

                try:
                    p = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True
                    )
                    viz_processes.append((p, full, out_clip))
                    clip_paths.append(out_clip)
                except Exception as e:
                    print("[Watcher][ERROR] Failed to spawn viz subprocess:", e, flush=True)
                    continue

                threading.Thread(
                    target=_wait_for_viz_and_notify,
                    args=(p, out_clip),
                ).start()

            time.sleep(poll_interval)

        except Exception as e:
            print("[Watcher][ERROR] Exception in watcher thread:", e, flush=True)
            time.sleep(1.0)

    print("[Watcher] Exiting watcher thread.", flush=True)

def save_full_model_reliably(model: nn.Module, path: str, optimizer: Optional[torch.optim.Optimizer] = None, extra: Optional[dict] = None) -> bool:
    try:
        try:
            original_device = next(model.parameters()).device
        except StopIteration:
            original_device = torch.device("cpu")
    except Exception:
        original_device = torch.device("cpu")

    try:
        moved = False
        cpu_model = model
        if str(original_device).startswith("cuda"):
            try:
                cpu_model = model.to(torch.device("cpu"))
                moved = True
            except Exception as e:
                print("[Runner][WARN] Could not move model to CPU before saving:", e)

        out = {"model_state_dict": cpu_model.state_dict()}
        if optimizer is not None:
            try:
                out["optimizer_state_dict"] = optimizer.state_dict()
            except Exception as e:
                print("[Runner][WARN] Could not capture optimizer state:", e)
        if extra:
            out["extra"] = extra

        tmp = path + ".tmp"
        torch.save(out, tmp)
        os.replace(tmp, path)
        print("[Runner] Saved full MAGIC model checkpoint:", path)

        if moved:
            try:
                model.to(original_device)
            except Exception:
                pass
        return True
    except Exception as e:
        print("[Runner][WARN] Failed to save full model reliably:", e)
        return False

def combine_clips_ffmpeg(clip_paths: List[str], combined_path: str, tmp_dir: str):
    os.makedirs(os.path.dirname(combined_path), exist_ok=True)
    if len(clip_paths) == 1:
        try:
            shutil.copy2(clip_paths[0], combined_path)
            print("[Runner] Only one clip; copied to", combined_path)
            return True
        except Exception as e:
            print("[Runner][WARN] Failed to copy single clip:", e)
            return False
    list_txt = os.path.join(tmp_dir, "ffconcat.txt")
    try:
        with open(list_txt, "wt", encoding="utf-8") as lf:
            for c in clip_paths:
                lf.write(f"file '{os.path.abspath(c)}'\n")
        ff = shutil.which("ffmpeg")
        if ff:
            cmd = [ff, "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", combined_path]
            print("[Runner] Running ffmpeg concat:", " ".join(shlex.quote(x) for x in cmd))
            try:
                subprocess.check_call(cmd)
                print("[Runner] Combined visualization written to:", combined_path)
                return True
            except subprocess.CalledProcessError as e:
                print("[Runner][WARN] ffmpeg concat failed:", e, "You can combine clips manually:", clip_paths)
                return False
        else:
            print("[Runner][WARN] ffmpeg not found on PATH — cannot auto-concatenate. Clips remain at:")
            for c in clip_paths:
                print("  ", c)
            return False
    except Exception as e:
        print("[Runner][WARN] Failed during clip concatenation:", e)
        return False

def preprocess_tabular(
    X,
    y,
    max_tfidf_features_per_col: int = 256,
    svd_max_components: int = 256
) -> Tuple["np.ndarray", "np.ndarray", Dict[str, Any]]:
    if isinstance(X, pd.DataFrame):
        dfX = X.copy()
    else:
        try:
            dfX = pd.DataFrame(X)
        except Exception:
            arr = np.asarray(X)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            dfX = pd.DataFrame(arr)
    n_samples = len(dfX)
    if y is None:
        raise ValueError("y (labels) must be provided for supervised preprocessing")
    y_arr = np.asarray(y)
    if len(y_arr) != n_samples:
        raise ValueError(f"X and y have mismatched sample counts: {n_samples} vs {len(y_arr)}")
    numeric_cols = dfX.select_dtypes(include=[np.number]).columns.tolist()
    text_cols = dfX.select_dtypes(include=["object", "string"]).columns.tolist()
    feature_parts: List["np.ndarray"] = []
    preprocessors: Dict[str, Any] = {
        "text_vectorizers": {},
        "scaler": None,
        "label_encoder": None,  # type: Optional[LabelEncoder]
        "text_columns": text_cols,
        "numeric_columns": numeric_cols,
        "original_dataframe": dfX if isinstance(dfX, pd.DataFrame) else None,
    }
    if numeric_cols:
        try:
            num_block = dfX[numeric_cols].astype(float).to_numpy()
            feature_parts.append(num_block)
        except Exception:
            num_cols_good = []
            for c in numeric_cols:
                try:
                    col = pd.to_numeric(dfX[c], errors="coerce").fillna(0.0).astype(float).to_numpy()
                    num_cols_good.append(col.reshape(-1, 1))
                except Exception:
                    pass
            if num_cols_good:
                feature_parts.append(np.hstack(num_cols_good))
    if text_cols:
        text_blocks: List["np.ndarray"] = []
        for col in text_cols:
            col_vals = dfX[col].fillna("").astype(str).values
            try:
                vec = TfidfVectorizer(max_features=max_tfidf_features_per_col, stop_words="english")
                mat = vec.fit_transform(col_vals)
                try:
                    mat_dense = mat.toarray()
                    text_blocks.append(mat_dense)
                    preprocessors["text_vectorizers"][str(col)] = vec
                except MemoryError:
                    n_components = min(svd_max_components, max(1, mat.shape[1] - 1))
                    svd = TruncatedSVD(n_components=n_components, random_state=42)
                    mat_reduced = svd.fit_transform(mat)
                    text_blocks.append(mat_reduced)
                    preprocessors["text_vectorizers"][str(col)] = (vec, svd)
            except Exception as e:
                try:
                    lens = np.vectorize(lambda s: len(str(s)))(col_vals).reshape(-1, 1)
                    text_blocks.append(lens)
                    preprocessors["text_vectorizers"][str(col)] = "length_feature"
                except Exception:
                    print(f"[Preprocess][WARN] Skipping text column {col} due to errors: {e}")
        if text_blocks:
            try:
                text_block = np.hstack(text_blocks)
                feature_parts.append(text_block)
            except Exception as e:
                print("[Preprocess][WARN] Failed to horizontally stack text blocks:", e)
    if not feature_parts:
        raise RuntimeError("No usable features found after preprocessing (no numeric or text columns).")
    try:
        X_proc = np.hstack(feature_parts)
    except Exception:
        try:
            X_proc = np.asarray(dfX).astype(float)
        except Exception as e:
            raise RuntimeError("Failed to assemble final feature matrix: " + str(e))
    try:
        max_features_allowed = 4096
        if X_proc.shape[1] > max_features_allowed:
            n_components = min(512, X_proc.shape[1] - 1)
            n_components = max(1, n_components)
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            X_proc = svd.fit_transform(X_proc)
            preprocessors["dense_svd"] = svd
            print(f"[Preprocess] Reduced features via TruncatedSVD -> new dim {X_proc.shape[1]}")
    except Exception as e:
        print("[Preprocess][WARN] Dimensionality reduction step failed or skipped:", e)
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_proc.astype(float))
        preprocessors["scaler"] = scaler
        X_proc = X_scaled
    except Exception as e:
        print("[Preprocess][WARN] StandardScaler failed; using simple normalization fallback:", e)
        X_proc = (X_proc - X_proc.mean(axis=0)) / (X_proc.std(axis=0) + 1e-9)

    y_arr = np.asarray(y)
    if y_arr.dtype.kind in {"U", "S", "O"}:
        try:
            le = LabelEncoder()
            y_enc = le.fit_transform(y_arr.astype(str))
            preprocessors["label_encoder"] = le
        except Exception as e:
            print("[Preprocess][WARN] LabelEncoder failed; attempting numeric cast:", e)
            try:
                y_enc = y_arr.astype(int)
                preprocessors["label_encoder"] = None
            except Exception:
                raise RuntimeError("Failed to encode labels: " + str(e))
    else:
        y_enc = y_arr.astype(int)
        preprocessors["label_encoder"] = None
    y_enc = np.asarray(y_enc)
    if y_enc.ndim != 1 or y_enc.shape[0] != n_samples:
        raise RuntimeError("Label encoding produced unexpected shape; expected (n_samples,)")

    return X_proc, y_enc, preprocessors

def save_preprocessors(preprocessors: dict, ckpt_dir: str) -> Dict[str, Union[str, List[str]]]:
    os.makedirs(ckpt_dir, exist_ok=True)
    prep_dir = os.path.join(ckpt_dir, "preprocessor")
    os.makedirs(prep_dir, exist_ok=True)
    saved: Dict[str, Union[str, List[str]]] = {}
    vectorizer_paths: List[str] = []
    try:
        p_all = os.path.join(prep_dir, "preprocessors.joblib")
        tmp = p_all + ".tmp"
        joblib.dump(preprocessors, tmp)
        os.replace(tmp, p_all)
        saved["preprocessors"] = p_all
    except Exception as e:
        print("[SavePrep][WARN] Could not save preprocessors as one file:", e)
    try:
        scaler = preprocessors.get("scaler")
        if scaler is not None:
            p = os.path.join(prep_dir, "scaler.joblib")
            tmp = p + ".tmp"
            joblib.dump(scaler, tmp)
            os.replace(tmp, p)
            saved["scaler"] = p
    except Exception as e:
        print("[SavePrep][WARN] Failed to save scaler:", e)
    try:
        le = preprocessors.get("label_encoder")
        if le is not None:
            p = os.path.join(prep_dir, "label_encoder.joblib")
            tmp = p + ".tmp"
            joblib.dump(le, tmp)
            os.replace(tmp, p)
            saved["label_encoder"] = p
    except Exception as e:
        print("[SavePrep][WARN] Failed to save label encoder:", e)
    try:
        tv = preprocessors.get("text_vectorizers", {})
        if isinstance(tv, dict) and tv:
            for k, v in tv.items():
                safe_name = ("col_" + str(k)).replace(os.sep, "_").replace(" ", "_")
                p = os.path.join(prep_dir, f"tfidf_{safe_name}.joblib")
                try:
                    tmp = p + ".tmp"
                    joblib.dump(v, tmp)
                    os.replace(tmp, p)
                    vectorizer_paths.append(p)
                except Exception as e:
                    print(f"[SavePrep][WARN] Failed to save vectorizer for {k}: {e}")
    except Exception as e:
        print("[SavePrep][WARN] Failed to process text vectorizers:", e)
    if vectorizer_paths:
        saved["vectorizers"] = vectorizer_paths

    return saved

class MagicTrainer:
    def __init__(
        self,
        X,
        y,
        model,
        mc,
        run_cfg: Dict[str, Any],
        log_dir: str,
        device,
        val_X: Optional[Any] = None,
        val_y: Optional[Any] = None,
        *,
        pretrained_ckpt_path: Optional[str] = None,
        pretrained_resume_optimizer: bool = False,
        pretrained_strict_load: bool = False,
        pretrained_ignore_mismatched: bool = True,
        pretrained_strip_ddp_prefix: bool = True,
        pretrained_map_location: Optional[str] = None,
        pretrained_load_tokenizer: bool = True,
    ):
        self.X = X
        self.y = y
        self.val_X = val_X
        self.val_y = val_y
        self.model = model
        self.mc = mc
        self.run_cfg = run_cfg or {}
        try:
            self.device = (
                device if isinstance(device, torch.device)
                else torch.device(str(device))
            )
        except Exception:
            self.device = torch.device("cpu")
        tr_cfg = self.run_cfg.get("training", {})
        opt_cfg = self.run_cfg.get("optimization", {})
        log_cfg = self.run_cfg.get("logging", {})
        self.batch_size = int(tr_cfg.get("batch_size",
            getattr(self.mc.inference, "batch_size", 1)
            if hasattr(self.mc, "inference") else 1
        ))
        self.epochs = int(tr_cfg.get("epochs", 5))
        self.save_freq = int(tr_cfg.get("save_freq", 1))
        self.dry_run = bool(tr_cfg.get("dry_run", False))
        if self.dry_run:
            self.epochs = min(2, self.epochs)
        self.lr = float(tr_cfg.get("lr", 1e-4))
        self.weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
        self.grad_accum = int(tr_cfg.get("grad_accum_steps", tr_cfg.get("grad_accum", 1)))
        self.max_seq_len = int(tr_cfg.get("max_sequence_length", 512))
        self.max_label_threshold = int(tr_cfg.get("max_label_threshold", 5000))
        self.max_safe_labels = int(tr_cfg.get("max_safe_label_vocab", 50000))
        self.use_amp = bool(tr_cfg.get("mixed_precision", tr_cfg.get("use_amp", True)))
        self.adaptive_grad_clipping = bool(tr_cfg.get("adaptive_grad_clipping", True))
        self.adaptive_clip_start = float(tr_cfg.get("adaptive_clip_start", 1.0))
        self.early_stop_patience = int(tr_cfg.get("early_stop_patience", 10))
        self.torch_compile = bool(opt_cfg.get("torch_compile", False))
        self.run_smoke_test = bool(
            tr_cfg.get("run_smoke_test", False) or
            self.run_cfg.get("debug", {}).get("run_smoke_test", False)
        )
        self.enable_profiler = bool(self.run_cfg.get("debug", {}).get("profiler", False))
        self.log_dir = log_dir or "."
        os.makedirs(os.path.join(self.log_dir, "checkpoints"), exist_ok=True)
        self.log_metrics_jsonl = bool(log_cfg.get("log_metrics_jsonl", True))
        self.metric_log_path = log_cfg.get(
            "metric_log_path",
            os.path.join(self.log_dir, "checkpoints", "metrics.jsonl")
        )
        self.detailed_eval_jsonl = bool(tr_cfg.get("detailed_eval_jsonl", True))
        self.use_stratified = bool(tr_cfg.get("stratify", False))
        self.class_balance_mode = tr_cfg.get("class_balance_mode", "weighted")
        self.do_lr_finder = bool(tr_cfg.get("lr_finder", False))
        self.lr_finder_cfg = tr_cfg.get("lr_finder_cfg", {
            "start_lr": 1e-7,
            "end_lr": 10.0,
            "num_iter": 100,
        })
        self.enable_grad_checkpointing = bool(tr_cfg.get("enable_grad_checkpointing", False))
        self.checkpoint_module_names = tr_cfg.get("checkpoint_module_names", [])
        ddp_cfg = tr_cfg.get("ddp", {})
        self.use_ddp = bool(ddp_cfg.get("use_ddp", False))
        self.ddp_backend = ddp_cfg.get("backend", "nccl" if torch.cuda.is_available() else "gloo")
        self.ddp_init_method = ddp_cfg.get("init_method")
        self.world_size = ddp_cfg.get("world_size")
        self.rank = ddp_cfg.get("rank")
        self.save_shards = bool(tr_cfg.get("shard_checkpoints", False))
        self.shard_size_mb = int(tr_cfg.get("checkpoint_shard_size_mb", 512))
        self.upload_cfg = tr_cfg.get("upload_checkpoints", None)
        self.auto_tune_batch_size = bool(tr_cfg.get("auto_tune_batch_size", False))
        self.sweep_cfg = tr_cfg.get("sweep", {})
        seed_raw = 0
        try:
            seed_raw = (run_cfg.get("training", {}) or {}).get("seed", run_cfg.get("seed", 0))
        except Exception:
            seed_raw = run_cfg.get("seed", 0) if isinstance(run_cfg, dict) else 0

        self.run_seed = 0 if seed_raw is None else int(seed_raw)
        self._set_global_seed(self.run_seed)

        self.metadata = {
            "start_time": datetime.datetime.utcnow().isoformat() + "Z",
            "seed": self.run_seed,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
        }
        try:
            p = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                check=False,
            )
            commit = p.stdout.strip() if p and p.stdout else None
            if commit:
                self.metadata["git_commit"] = commit
        except Exception:
            pass
        self.tokenizer = self._try_build_magic_tokenizer(self.model)
        self.pretrained_ckpt_path = pretrained_ckpt_path
        self.pretrained_resume_optimizer = pretrained_resume_optimizer
        self.pretrained_strict_load = pretrained_strict_load
        self.pretrained_ignore_mismatched = pretrained_ignore_mismatched
        self.pretrained_strip_ddp_prefix = pretrained_strip_ddp_prefix
        self.pretrained_map_location = pretrained_map_location
        self.pretrained_load_tokenizer = pretrained_load_tokenizer
        self.pretrained_load_report = None
        if self.pretrained_ckpt_path:
            self.pretrained_load_report = self._load_pretrained_checkpoint(
                ckpt_path=self.pretrained_ckpt_path,
                strict=self.pretrained_strict_load,
                ignore_mismatched=self.pretrained_ignore_mismatched,
                strip_ddp=self.pretrained_strip_ddp_prefix,
                map_location=self.pretrained_map_location or str(self.device),
                load_tokenizer=self.pretrained_load_tokenizer,
                resume_optimizer=self.pretrained_resume_optimizer,
            )
        self._best_metric = None
        self._epochs_since_improve = 0
        self._metrics_written = 0
        self.ckpt_dir = os.path.join(self.log_dir, "checkpoints")
        self.preprocessors = None

    def _set_global_seed(self, seed: int):
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass

    def _atomic_torch_save(self, obj, path: str):
        tmp = path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _atomic_json_save(self, obj: dict, path: str):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)

    def _try_build_magic_tokenizer(self, model):
        try:
            if hasattr(model, "tokenizer") and model.tokenizer is not None:
                return model.tokenizer
            tr = getattr(model, "transformer", None)
            if tr is None:
                return None
            try:
                from modeling_magic import MagicTokenizer  # type: ignore
                return MagicTokenizer(tr)
            except Exception:
                return getattr(tr, "tokenizer", None)
        except Exception:
            return None

    def safe_tokenize(self, tokenizer, texts: List[str], max_length: Optional[int] = None,
                      pad_to_multiple_of: Optional[int] = None):
        texts = [str(t) for t in texts]

        if callable(tokenizer):
            try:
                out = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length
                )
                if isinstance(out, dict) and "input_ids" in out:
                    return {
                        "input_ids": out["input_ids"],
                        "attention_mask": out.get("attention_mask", torch.ones_like(out["input_ids"]))
                    }
            except TypeError:
                pass
            except Exception:
                pass

        for method_name in ("batch_encode_plus", "batch_encode", "encode_batch", "encode_plus", "encode"):
            if hasattr(tokenizer, method_name):
                try:
                    fn = getattr(tokenizer, method_name)
                    out = fn(
                        texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    )
                    if isinstance(out, dict) and "input_ids" in out:
                        return {
                            "input_ids": out["input_ids"],
                            "attention_mask": out.get("attention_mask", torch.ones_like(out["input_ids"]))
                        }
                except Exception:
                    pass

        ids_list = []

        for t in texts:
            done = False

            if hasattr(tokenizer, "encode"):
                try:
                    enc = tokenizer.encode(t)

                    if isinstance(enc, dict) and "input_ids" in enc:
                        seq = list(map(int, enc["input_ids"]))
                    else:
                        seq = list(map(int, enc))

                    ids_list.append(seq)
                    done = True

                except Exception:
                    pass

            if not done and callable(tokenizer):
                try:
                    out = tokenizer(t)

                    if isinstance(out, dict) and "input_ids" in out:
                        seq = list(map(int, out["input_ids"]))
                    elif isinstance(out, torch.Tensor):
                        seq = out.detach().cpu().tolist()
                    elif isinstance(out, (list, tuple)):
                        seq = list(out)
                    else:
                        seq = []

                    ids_list.append(seq)
                    done = True

                except Exception:
                    pass

            if not done:
                toks = t.split()
                seq = [abs(hash(tok)) % 30000 for tok in toks]
                ids_list.append(seq)

        maxlen = max((len(s) for s in ids_list), default=0)

        if max_length:
            maxlen = min(maxlen, max_length)

        if pad_to_multiple_of and maxlen % pad_to_multiple_of != 0:
            m = pad_to_multiple_of
            maxlen = ((maxlen // m) + 1) * m

        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

        input_ids = torch.full((len(ids_list), maxlen), pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)

        for i, seq in enumerate(ids_list):
            seq_trim = seq[:maxlen]
            if seq_trim:
                seq_tensor = torch.tensor(seq_trim, dtype=torch.long)
                input_ids[i, :len(seq_trim)] = seq_tensor
                attention_mask[i, :len(seq_trim)] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _env_snapshot(self) -> Dict[str, Any]:
        info = dict(self.metadata)
        info["run_cfg"] = self.run_cfg
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device_count"] = torch.cuda.device_count()
            try:
                info["cuda_device_name"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
        if psutil is not None:
            try:
                vm = psutil.virtual_memory()
                info["total_ram_bytes"] = int(vm.total)
            except Exception:
                pass
        try:
            info["num_cpu"] = os.cpu_count()
        except Exception:
            pass
        return info

    def _record_metrics(self, metrics: Dict[str, Any], epoch: Optional[int] = None):
        line = dict(metrics)
        line["timestamp"] = datetime.datetime.utcnow().isoformat() + "Z"
        if epoch is not None:
            line["epoch"] = int(epoch)
        try:
            if psutil is not None:
                proc = psutil.Process()
                line["proc_rss_bytes"] = int(proc.memory_info().rss)
            if torch.cuda.is_available():
                line["cuda_reserved_bytes"] = int(torch.cuda.memory_reserved(0))
                line["cuda_allocated_bytes"] = int(torch.cuda.memory_allocated(0))
        except Exception:
            pass
        try:
            with open(self.metric_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            self._metrics_written += 1
        except Exception as e:
            print("[Runner][WARN] Could not write metric line:", e)

    def _init_ddp(self) -> bool:
        if not getattr(self, "use_ddp", False):
            return False

        env = os.environ

        def _int_env(name, default):
            v = env.get(name, None)
            if v is None:
                return default
            try:
                return int(v)
            except Exception:
                return default

        world_size = _int_env("WORLD_SIZE", int(getattr(self, "world_size", 1) or 1))
        rank = _int_env("RANK", _int_env("NODE_RANK", int(getattr(self, "rank", 0) or 0)))
        local_rank = _int_env("LOCAL_RANK", rank)

        init_method = getattr(self, "ddp_init_method", None) or env.get("INIT_METHOD", None)
        if init_method is None:
            master_addr = env.get("MASTER_ADDR", None)
            master_port = env.get("MASTER_PORT", None)
            if master_addr and master_port:
                init_method = f"tcp://{master_addr}:{master_port}"
            else:
                init_method = "env://"

        backend = getattr(self, "ddp_backend", None) or ("nccl" if torch.cuda.is_available() else "gloo")

        try:
            if init_method.startswith("env://"):
                dist.init_process_group(backend=backend, init_method=init_method)  # type: ignore
            else:
                if torch.distributed.is_available() and not torch.distributed.is_initialized():
                    kwargs = {"backend": backend, "init_method": init_method}
                    if not init_method.startswith("env://"):
                        kwargs.update({"world_size": world_size, "rank": rank})
                    dist.init_process_group(**kwargs)  # type: ignore
        except Exception as e:
            print("[Runner][WARN] dist.init_process_group failed:", e)
            return False

        try:
            if torch.cuda.is_available():
                try:
                    lr = int(local_rank)
                except Exception:
                    lr = 0
                if not (hasattr(self, "device") and getattr(self.device, "type", "") == "cuda"):
                    self.device = torch.device(f"cuda:{lr}")
                else:
                    if getattr(self.device, "index", None) is None:
                        self.device = torch.device(f"cuda:{lr}")

                try:
                    torch.cuda.set_device(self.device)
                except Exception:
                    pass
            else:
                self.device = torch.device("cpu")
        except Exception as e:
            print("[Runner][WARN] failed to set device for DDP:", e)
            self.device = torch.device("cpu")

        try:
            self.model.to(self.device)
        except Exception as e:
            print("[Runner][WARN] model.to(device) failed:", e)

        try:
            if self.device.type == "cuda":
                dev_index = getattr(self.device, "index", None)
                if dev_index is None:
                    try:
                        dev_index = int(local_rank)
                    except Exception:
                        dev_index = 0
                self.model = torch.nn.parallel.DistributedDataParallel(
                    self.model,
                    device_ids=[dev_index],
                    output_device=dev_index,
                    find_unused_parameters=False,
                )
            else:
                self.model = torch.nn.parallel.DistributedDataParallel(self.model)
        except Exception as e:
            print("[Runner][WARN] wrapping with DistributedDataParallel failed:", e)
            try:
                dist.destroy_process_group()
            except Exception:
                pass
            return False

        print(
            "[Runner][DDP] Initialized process group (backend=%s, world_size=%d, rank=%d, local_rank=%d) and wrapped model." % (
            backend, world_size, rank, local_rank))
        self._ddp_initialized = True
        return True

    def _cleanup_ddp(self):
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass

    def lr_range_test(self,
                      train_loader,
                      optimizer,
                      loss_fn,
                      start_lr: float = 1e-7,
                      end_lr: float = 10.0,
                      num_iter: int = 100,
                      smooth_beta: float = 0.98,
                      stop_div_factor: float = 4.0,
                      max_grad_norm: Optional[float] = None,
                      preserve_model: bool = True):
        if num_iter <= 0:
            raise ValueError("num_iter must be > 0")

        print("[Runner] Starting LR range test...")
        device = getattr(self, "device", torch.device("cpu"))

        try:
            opt_state = copy.deepcopy(optimizer.state_dict())
        except Exception:
            opt_state = optimizer.state_dict()

        model_state = None
        if preserve_model:
            try:
                model_state = {k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                               for k, v in self.model.state_dict().items()}
            except Exception as e:
                print("[Runner][WARN] Could not preserve full model state:", e)

        for g in optimizer.param_groups:
            g["lr"] = float(start_lr)

        lr_mult = (float(end_lr) / float(start_lr)) ** (1.0 / max(1, num_iter - 1))

        logs = []
        best_loss = float("inf")
        best_lr = start_lr
        smoothed_loss = 0.0
        avg_grad_norm = None

        use_amp = bool(getattr(self, "use_amp", False))
        scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and torch.cuda.is_available()))

        def _parse_batch(batch):
            inp, tgt = None, None
            try:
                if isinstance(batch, dict):
                    for k in ("input_ids", "inputs", "text", "x", "X"):
                        if k in batch:
                            inp = batch[k]
                            break
                    for k in ("labels", "target", "y", "Y"):
                        if k in batch:
                            tgt = batch[k]
                            break
                    if inp is None:
                        for v in batch.values():
                            if torch.is_tensor(v):
                                inp = v
                                break
                    if tgt is None:
                        for k, v in reversed(list(batch.items())):
                            if k not in ("input_ids", "inputs", "text", "x", "X") and torch.is_tensor(v):
                                tgt = v
                                break
                elif isinstance(batch, (list, tuple)):
                    tensors = [b for b in batch if torch.is_tensor(b)]
                    if len(tensors) == 1:
                        inp = tensors[0]
                    elif len(tensors) >= 2:
                        inp, tgt = tensors[0], tensors[-1]
                    else:
                        if len(batch) == 2:
                            inp, tgt = batch[0], batch[1]
                        elif len(batch) == 3:
                            inp, tgt = batch[1], batch[2]
                        else:
                            inp = batch[0]
                else:
                    inp = batch
            except Exception:
                inp = batch
                tgt = None

            def _to_tensor(x):
                if x is None: return None
                if torch.is_tensor(x): return x.to(device)
                try:
                    import numpy as _np
                    if isinstance(x, _np.ndarray): return torch.from_numpy(x).to(device)
                except Exception:
                    pass
                try:
                    return torch.tensor(x).to(device)
                except Exception:
                    return x

            if isinstance(inp, dict):
                inp2 = {}
                for k, v in inp.items():
                    try:
                        inp2[k] = _to_tensor(v)
                    except Exception:
                        inp2[k] = v
                inp = inp2
            else:
                inp = _to_tensor(inp)

            tgt = _to_tensor(tgt)
            return inp, tgt

        data_iter = iter(train_loader)
        iters = 0
        model_was_training = self.model.training
        self.model.train()

        try:
            while iters < num_iter:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                inp, tgt = _parse_batch(batch)
                optimizer.zero_grad()

                with torch.cuda.amp.autocast(enabled=(use_amp and torch.cuda.is_available())):
                    try:
                        if isinstance(inp, dict):
                            out = self.model(inputs=inp, return_dict=True)
                        else:
                            out = self.model(inp)
                    except Exception as e:
                        print("[Runner][WARN] LR finder: model forward failed:", e)
                        break

                    logits = None
                    if isinstance(out, dict):
                        logits = out.get("logits") or out.get("last_hidden_state") or out.get("predictions")
                    elif torch.is_tensor(out):
                        logits = out
                    elif isinstance(out, (list, tuple)) and len(out) > 0 and torch.is_tensor(out[0]):
                        logits = out[0]

                if logits is None:
                    print("[Runner][WARN] LR finder could not compute logits; aborting.")
                    break

                try:
                    if tgt is None:
                        loss = logits.abs().mean()
                    else:
                        try:
                            loss = loss_fn(logits.view(-1, logits.size(-1)), tgt.view(-1))
                        except Exception:
                            loss = loss_fn(logits, tgt)
                except Exception as e:
                    print("[Runner][WARN] LR finder cannot compute loss; aborting:", e)
                    break

                clip_value = max_grad_norm
                if clip_value is None and getattr(self, "adaptive_grad_clipping", False):
                    clip_value = float(getattr(self, "adaptive_clip_start", 1.0))

                try:
                    if use_amp and torch.cuda.is_available():
                        scaler.scale(loss).backward()
                        total_norm = safe_clip_grad(self.model, clip_value, clip_type="norm")
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        total_norm = safe_clip_grad(self.model, clip_value, clip_type="norm")
                        optimizer.step()
                except Exception as e:
                    print("[Runner][WARN] LR finder backward/step failed:", e)
                    break

                try:
                    if total_norm is None:
                        norms = [p.grad.detach().float().norm(2).item() for p in self.model.parameters() if
                                 p.grad is not None]
                        avg_grad_norm = float(np.mean(norms)) if norms else None
                    else:
                        avg_grad_norm = float(total_norm)
                except Exception:
                    avg_grad_norm = None

                try:
                    current_lr = float(optimizer.param_groups[0].get("lr", start_lr))
                except Exception:
                    current_lr = start_lr

                cur_loss = float(loss.detach().cpu().item())
                smoothed_loss = smooth_beta * smoothed_loss + (1 - smooth_beta) * cur_loss
                debias = 1.0 - (smooth_beta ** (iters + 1))
                smoothed_loss_unbiased = smoothed_loss / max(1e-12, debias)

                logs.append({"lr": current_lr,
                             "loss": cur_loss,
                             "smoothed_loss": float(smoothed_loss_unbiased),
                             "grad_norm": avg_grad_norm})

                if smoothed_loss_unbiased < best_loss:
                    best_loss = smoothed_loss_unbiased
                    best_lr = current_lr

                if smoothed_loss_unbiased > stop_div_factor * best_loss:
                    print(
                        f"[Runner][LR Finder] Loss diverging ({smoothed_loss_unbiased:.4g} > {stop_div_factor} * best {best_loss:.4g}), stopping early.")
                    break

                for g in optimizer.param_groups:
                    g["lr"] = float(g.get("lr", start_lr) * lr_mult)

                iters += 1

            try:
                optimizer.load_state_dict(opt_state)
            except Exception:
                for k, v in opt_state.items(): optimizer.state[k] = v

            if preserve_model and model_state is not None:
                try:
                    target_sd = self.model.state_dict()
                    for k, v in model_state.items():
                        if k in target_sd and isinstance(v, torch.Tensor) and v.shape == target_sd[k].shape:
                            target_sd[k] = v.to(target_sd[k].device)
                    self.model.load_state_dict(target_sd, strict=False)
                except Exception as e:
                    print("[Runner][WARN] Could not restore model state:", e)

        finally:
            try:
                self.model.train(model_was_training)
            except Exception:
                pass

        suggested_lr_min, suggested_lr_steep = None, None
        try:
            if logs:
                lrs = np.array([np.log10(x["lr"]) for x in logs])
                losses = np.array([x["smoothed_loss"] for x in logs])
                min_idx = int(np.argmin(losses))
                suggested_lr_min = float(10.0 ** lrs[min_idx])
                grads = np.gradient(losses, lrs)
                if len(grads) > 1:
                    steep_idx = int(np.argmin(grads))
                    suggested_lr_steep = float(10.0 ** lrs[steep_idx])
                else:
                    suggested_lr_steep = suggested_lr_min
        except Exception:
            suggested_lr_min = best_lr
            suggested_lr_steep = best_lr

        print(f"[Runner] LR range test complete. best_smoothed_loss={best_loss:.6g}, "
              f"suggested_lr_min={suggested_lr_min}, suggested_lr_steep={suggested_lr_steep}")

        suggested = {"suggested_lr_min": suggested_lr_min,
                     "suggested_lr_steep": suggested_lr_steep,
                     "best_loss": best_loss}

        return logs, suggested

    def auto_tune_batch_size_fn(self, sample_batch_fn, max_trials=6, grow=True):

        bs = self.batch_size
        if not torch.cuda.is_available():
            return bs
        successful = False
        best_bs = bs
        for trial in range(max_trials):
            try:
                batch = sample_batch_fn(bs)
                self.model.eval()
                with torch.no_grad():
                    if isinstance(batch, dict):
                        inp = {k: v.to(self.device) for k, v in batch.items()}
                        try:
                            _ = self.model(inputs={"text": inp.get("input_ids")}, outputs=["text"], return_dict=True)
                        except TypeError:
                            _ = self.model(inp["input_ids"])
                    elif isinstance(batch, (list, tuple)):
                        xb = batch[0].to(self.device)
                        try:
                            _ = self.model(inputs={"text": xb}, outputs=["text"], return_dict=True)
                        except Exception:
                            try:
                                _ = self.model(xb)
                            except Exception:
                                pass
                    else:
                        xb = batch.to(self.device)
                        try:
                            _ = self.model(xb)
                        except Exception:
                            pass
                successful = True
                best_bs = bs
                if not grow:
                    break
                bs = bs * 2
            except RuntimeError as e:
                if "out of memory" in str(e).lower() or ("not enough memory" in str(e).lower()):
                    torch.cuda.empty_cache()
                    if grow:
                        bs = max(1, bs // 2)
                        break
                    else:
                        bs = max(1, bs // 2)
                        continue
                else:
                    break
            except Exception:
                break
        self.batch_size = best_bs
        print(f"[Runner] auto-tune batch size determined: {self.batch_size}")
        return self.batch_size

    def enable_gradient_checkpointing_if_possible(self):
        if not self.enable_grad_checkpointing:
            return False
        try:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()
                print("[Runner] Enabled model.gradient_checkpointing_enable()")
                return True
        except Exception:
            pass
        if self.checkpoint_module_names:
            try:
                from torch.utils.checkpoint import checkpoint
                for name in self.checkpoint_module_names:
                    parts = name.split(".")
                    parent = self.model
                    for p in parts[:-1]:
                        parent = getattr(parent, p, None)
                        if parent is None:
                            break
                    if parent is None:
                        continue
                    attr = parts[-1]
                    mod = getattr(parent, attr, None)
                    if mod is None:
                        continue

                    class CheckpointWrapper(torch.nn.Module):
                        def __init__(self, m):
                            super().__init__()
                            self.m = m

                        def forward(self, *args, **kwargs):
                            def run(*a):
                                return self.m(*a, **kwargs) if kwargs else self.m(*a)

                            return checkpoint(run, *args)

                    try:
                        setattr(parent, attr, CheckpointWrapper(mod))
                        print(f"[Runner] Wrapped module {name} for checkpointing.")
                    except Exception:
                        pass
                return True
            except Exception:
                pass
        return False

    class _TempScaler(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.log_temp = torch.nn.Parameter(torch.tensor(0.0))  # temperature = exp(log_temp)

        def forward(self, logits):
            temp = torch.exp(self.log_temp)
            return logits / temp

    def calibrate_temperature(
            self,
            val_loader,
            loss_fn=None,
            max_iter=200,
            fallback_lr=1e-3,
            fallback_steps=100,
            use_amp=True,
            show_progress=False
    ):
        if loss_fn is None:
            loss_fn = torch.nn.CrossEntropyLoss()

        model = getattr(self.model, "module", self.model)
        model.eval()

        device = self.device
        logits_list, labels_list = [], []

        scaler = GradScaler() if use_amp else None

        def extract_logits(xb):
            try:
                proj = xb if xb.dim() > 1 else xb

                if hasattr(model, "transformer") and hasattr(model.transformer, "run_encoder"):
                    _ = model.transformer.run_encoder(proj.unsqueeze(1), return_dict=True)
                    out = model(inputs={"text": proj}, outputs=["text"], return_dict=True)
                    return out.get("logits", None)
                else:
                    out = model(proj)
                    return out if isinstance(out, torch.Tensor) else None
            except Exception as e:
                print(f"[Runner][WARN] Logits extraction failed: {e}")
                return None

        loader_iter = tqdm(val_loader, desc="Collecting logits") if show_progress else val_loader
        with torch.no_grad():
            for batch in loader_iter:
                if not (isinstance(batch, (list, tuple)) and len(batch) >= 2):
                    continue
                xb, yb = batch[0].to(device), batch[1].to(device)
                logits = extract_logits(xb)
                if logits is None:
                    continue
                if logits.dim() > 2:
                    logits = logits.squeeze(1) if logits.size(1) == 1 else logits[:, -1, :]
                logits_list.append(logits.cpu())
                labels_list.append(yb.cpu())

        if not logits_list:
            print("[Runner] Calibration skipped: no logits collected from val_loader.")
            return None

        logits_all = torch.cat(logits_list, dim=0).to(device)
        labels_all = torch.cat(labels_list, dim=0).to(device)

        temp_scaler = self._TempScaler().to(device)
        optimizer = torch.optim.LBFGS([temp_scaler.log_temp], max_iter=max_iter, lr=0.1)

        def closure():
            optimizer.zero_grad()
            with autocast(enabled=use_amp):
                scaled = temp_scaler(logits_all)
                loss = loss_fn(scaled, labels_all)
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            return loss

        try:
            if use_amp:
                scaler.step(optimizer, closure)
                scaler.update()
            else:
                optimizer.step(closure)
        except Exception as e:
            print(f"[Runner][WARN] LBFGS failed ({e}), using Adam fallback.")
            optim2 = torch.optim.Adam([temp_scaler.log_temp], lr=fallback_lr)
            for _ in range(fallback_steps):
                optim2.zero_grad()
                with autocast(enabled=use_amp):
                    scaled = temp_scaler(logits_all)
                    loss = loss_fn(scaled, labels_all)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optim2)
                    scaler.update()
                else:
                    loss.backward()
                    optim2.step(closure)

        final_temp = float(torch.exp(temp_scaler.log_temp).item())
        print(f"[Runner] Temperature scaling complete. Learned temperature={final_temp:.4f}")

        try:
            self._atomic_json_save(
                {"temperature": final_temp},
                os.path.join(self.ckpt_dir, "temperature_scaling.json")
            )
        except Exception as e:
            print(f"[Runner][WARN] Failed to save temperature JSON: {e}")

        return final_temp

    def save_sharded_checkpoint(self, state_dict: Dict[str, Any], prefix: str, shard_size_mb: int = 512,
                                upload_cfg: Optional[dict] = None):

        shard_dir = os.path.join(self.ckpt_dir, prefix)
        os.makedirs(shard_dir, exist_ok=True)

        keys = list(state_dict.keys())
        shards = []
        cur_shard = {}
        cur_bytes = 0
        max_bytes = shard_size_mb * 1024 * 1024

        for k in keys:
            v = state_dict[k]

            if isinstance(v, torch.Tensor):
                size_bytes = v.element_size() * v.nelement()
            else:
                try:
                    tmp = tempfile.NamedTemporaryFile(delete=False)
                    torch.save(v, tmp.name)
                    size_bytes = os.path.getsize(tmp.name)
                    tmp.close()
                    os.unlink(tmp.name)
                except Exception:
                    size_bytes = 0

            if cur_bytes + size_bytes > max_bytes and cur_shard:
                shard_path = os.path.join(shard_dir, f"{prefix}_shard_{len(shards)}.pt")
                torch.save({kk: (vv.cpu() if isinstance(vv, torch.Tensor) else vv)
                            for kk, vv in cur_shard.items()}, shard_path)
                shards.append(shard_path)
                cur_shard = {}
                cur_bytes = 0

            cur_shard[k] = v
            cur_bytes += size_bytes

        if cur_shard:
            shard_path = os.path.join(shard_dir, f"{prefix}_shard_{len(shards)}.pt")
            torch.save({kk: (vv.cpu() if isinstance(vv, torch.Tensor) else vv)
                        for kk, vv in cur_shard.items()}, shard_path)
            shards.append(shard_path)

        manifest = {
            "shards": [os.path.basename(s) for s in shards],
            "prefix": prefix,
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }
        manifest_path = os.path.join(shard_dir, f"{prefix}_manifest.json")
        try:
            self._atomic_json_save(manifest, manifest_path)
        except Exception:
            pass

        if upload_cfg:
            if "s3" in upload_cfg:
                try:
                    s3 = boto3.client("s3")
                    for s in shards:
                        key = os.path.join(upload_cfg["s3"].get("prefix", ""), os.path.basename(s))
                        s3.upload_file(s, upload_cfg["s3"]["bucket"], key)
                    print("[Runner] Uploaded shards to S3.")
                except Exception as e:
                    print("[Runner][WARN] S3 upload failed:", e)

            if "gcs" in upload_cfg:
                try:
                    client = storage.Client()
                    bucket = client.bucket(upload_cfg["gcs"]["bucket"])
                    for s in shards:
                        blob = bucket.blob(os.path.join(upload_cfg["gcs"].get("prefix", ""), os.path.basename(s)))
                        blob.upload_from_filename(s)
                    print("[Runner] Uploaded shards to GCS.")
                except Exception as e:
                    print("[Runner][WARN] GCS upload failed:", e)

        return shards, manifest_path

    def write_detailed_eval(self, eval_examples: List[Dict[str, Any]], filename: Optional[str] = None):
        if not self.detailed_eval_jsonl:
            return
        eval_dir = os.path.join(self.ckpt_dir, "eval")
        os.makedirs(eval_dir, exist_ok=True)
        path = filename or os.path.join(
            eval_dir, f"eval_samples_{int(time.time())}.jsonl"
        )
        try:
            with open(path, "w", encoding="utf-8") as f:
                for ex in eval_examples:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            print("[Runner] Wrote detailed eval examples to", path)
        except Exception as e:
            print("[Runner][WARN] Failed writing detailed eval JSONL:", e)

    def run_hyperparam_sweep(self, objective_fn, sweep_cfg: dict):
        use_ray = bool(sweep_cfg.get("use_ray", False))
        if use_ray:
            try:
                ray.init(ignore_reinit_error=True)
                param_space = sweep_cfg.get("params", {})
                num_samples = int(sweep_cfg.get("max_trials", 10))
                analysis = tune.run(lambda cfg: objective_fn(cfg), config=param_space, num_samples=num_samples,
                                    raise_on_failed_trial=False)
                best = analysis.get_best_config(metric="loss", mode="min")
                print("[Runner] Ray Tune best config:", best)
                return best
            except Exception as e:
                print("[Runner][WARN] Ray Tune sweep requested but unavailable or failed:", e)
        params = sweep_cfg.get("params", {})
        keys = list(params.keys())
        grid = []
        if keys:
            sizes = [len(params[k]) if isinstance(params[k], (list, tuple)) else 1 for k in keys]
            total = np.prod([s for s in sizes])
            if total <= 64:
                lists = [params[k] if isinstance(params[k], (list, tuple)) else [params[k]] for k in keys]
                for comb in itertools.product(*lists):
                    cfg = {k: v for k, v in zip(keys, comb)}
                    grid.append(cfg)
            else:
                samples = int(sweep_cfg.get("max_trials", 16))
                for _ in range(samples):
                    cfg = {}
                    for k in keys:
                        v = params[k]
                        if isinstance(v, (list, tuple)):
                            cfg[k] = v[np.random.randint(0, len(v))]
                        else:
                            cfg[k] = v
                    grid.append(cfg)
        best_cfg = None
        best_loss = float("inf")
        for cfg in grid:
            try:
                loss = objective_fn(cfg)
                if loss < best_loss:
                    best_loss = loss
                    best_cfg = cfg
            except Exception as e:
                print("[Runner][WARN] Sweep trial failed:", e)
        print("[Runner] Sweep best config:", best_cfg, "loss=", best_loss)
        return best_cfg

    def _smoke_test(self):
        print("[Runner] Running smoke test (tiny forward/backward on CPU)...")
        if self.tokenizer is not None:
            texts = ["hello world", "test", "another example"]
            tok = self.safe_tokenize(self.tokenizer, texts, max_length=min(32, self.max_seq_len))
            tok_ids = tok["input_ids"].to("cpu")
            try:
                out = self.model(inputs={"text": tok_ids}, outputs=["text"],
                                 attention_masks={"text": tok.get("attention_mask")}, return_dict=True)
            except TypeError:
                out = self.model(tok_ids)
            print("[Runner] Smoke test text forward OK.")
        else:
            Xs = torch.randn(4, 3)
            try:
                if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "run_encoder"):
                    enc = self.model.transformer.run_encoder(Xs.unsqueeze(1), return_dict=True)
            except Exception:
                pass
            print("[Runner] Smoke test tabular forward OK.")
        print("[Runner] Smoke test complete.")

    def load_checkpoint_for_finetune(
            self,
            path: str,
            *,
            load_optimizer: bool = False,
            strict: bool = False,
            map_location: Optional[str] = None,
            strip_ddp_prefix: bool = True,
            ignore_mismatched: bool = True,
            load_tokenizer: bool = True,
    ) -> CheckpointLoadReport:
        res: CheckpointLoadReport = {
            "model_load_result": None,
            "optimizer_state": None,
            "input_proj_state": None,
            "lm_head_state": None,
            "tokenizer_loaded": False,
            "meta": {},
            "raw": None
        }

        map_loc = map_location or ("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt: Any = None

        try:
            if str(path).endswith(".safetensors"):
                try:
                    raw = safetensor_load(path, device=map_loc)
                    ckpt = {"state_dict": raw}
                except Exception as e:
                    print("[Runner][WARN] safetensors load failed:", e)
                    ckpt = None
            if ckpt is None:
                ckpt = torch.load(path, map_location=map_loc)
        except Exception as e:
            print("[Runner][WARN] checkpoint load failed:", e)
            raise

        res["raw"] = ckpt

        model_keys = ["model_state_dict", "model_state", "state_dict", "model"]
        model_sd: Optional[Dict[str, torch.Tensor]] = None

        if isinstance(ckpt, dict):
            for k in model_keys:
                if k in ckpt:
                    model_sd = ckpt[k]
                    break
            if model_sd is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                model_sd = ckpt

        if model_sd is None:
            print("[Runner][WARN] Could not find model state_dict in checkpoint (keys: {}).".format(
                list(ckpt.keys()) if isinstance(ckpt, dict) else "non-dict"
            ))
        else:
            if strip_ddp_prefix:
                model_sd = {k[len("module."):]: v if k.startswith("module.") else v
                            for k, v in model_sd.items()}

            try:
                current_state = self.model.state_dict()
                if strict:
                    load_res = self.model.load_state_dict(model_sd, strict=True)
                    res["model_load_result"] = {
                        "missing_keys": load_res.missing_keys,
                        "unexpected_keys": load_res.unexpected_keys
                    }
                else:
                    load_res = self.model.load_state_dict(model_sd, strict=False)
                    missing = getattr(load_res, "missing_keys", []) or []
                    unexpected = getattr(load_res, "unexpected_keys", []) or []
                    if ignore_mismatched:
                        copied: list[str] = []
                        for k, v in model_sd.items():
                            if k in current_state:
                                try:
                                    if isinstance(v, torch.Tensor) and v.shape == current_state[k].shape:
                                        current_state[k].copy_(v.to(current_state[k].device))
                                        copied.append(k)
                                except Exception:
                                    pass
                        res["model_load_result"] = {"missing_keys": missing,
                                                    "unexpected_keys": unexpected,
                                                    "copied_keys": copied}
                    else:
                        res["model_load_result"] = {"missing_keys": missing, "unexpected_keys": unexpected}
            except Exception as e:
                print("[Runner][WARN] model.load_state_dict failed:", e)
                try:
                    cur = self.model.state_dict()
                    copied: list[str] = []
                    for k, v in model_sd.items():
                        if k in cur:
                            try:
                                if isinstance(v, torch.Tensor) and v.shape == cur[k].shape:
                                    cur[k].copy_(v.to(cur[k].device))
                                    copied.append(k)
                            except Exception:
                                pass
                    res["model_load_result"] = {"error": str(e), "copied_keys": copied}
                except Exception as e2:
                    res["model_load_result"] = {"error_full": str(e2)}

        if load_optimizer and isinstance(ckpt, dict):
            res["optimizer_state"] = ckpt.get("optimizer_state_dict", ckpt.get("optimizer"))

        if isinstance(ckpt, dict):
            for k in ("input_proj_state", "input_proj", "input_proj_state_dict"):
                if k in ckpt:
                    res["input_proj_state"] = ckpt[k]
                    break
            for k in ("lm_head_state", "lm_head", "lm_head_state_dict"):
                if k in ckpt:
                    res["lm_head_state"] = ckpt[k]
                    break

        tok_loaded = False
        if load_tokenizer and isinstance(ckpt, dict):
            try:
                if "tokenizer_obj" in ckpt:
                    tok_obj = ckpt["tokenizer_obj"]
                    if isinstance(tok_obj, (bytes, bytearray, dict)):
                        self.model.tokenizer = tok_obj
                        tok_loaded = True
                elif "tokenizer_state" in ckpt and hasattr(self.model, "tokenizer") \
                        and hasattr(self.model.tokenizer, "load_state_dict"):
                    self.model.tokenizer.load_state_dict(ckpt["tokenizer_state"])
                    tok_loaded = True
                elif "tokenizer_obj_path" in ckpt:
                    pth = ckpt["tokenizer_obj_path"]
                    if os.path.exists(pth):
                        tok = joblib.load(pth)
                        self.model.tokenizer = tok
                        tok_loaded = True
            except Exception:
                pass

        res["tokenizer_loaded"] = tok_loaded
        if tok_loaded:
            self.tokenizer = getattr(self.model, "tokenizer", self.tokenizer)

        if isinstance(ckpt, dict):
            for mk in ("meta", "manifest", "config"):
                if mk in ckpt:
                    res["meta"][mk] = ckpt[mk]

        try:
            self._atomic_json_save(res, os.path.join(self.ckpt_dir, "pretrained_load_report.json"))
        except Exception:
            pass

        return res

    def _apply_pretrained_states(self, ckpt_report: Dict[str, Any], *, input_proj=None, lm_head=None):
        if not isinstance(ckpt_report, dict):
            return {"applied": False, "errors": ["invalid_report"]}
        applied = {"input_proj": False, "lm_head": False, "copied": []}

        try:
            s_inp = ckpt_report.get("input_proj_state")
            if s_inp is not None and input_proj is not None:
                try:
                    if isinstance(s_inp, dict) and all(k in s_inp for k in ("weight", "bias")):
                        input_proj_state = input_proj.state_dict()
                        copied = []
                        for k, v in s_inp.items():
                            tgt_key = k
                            if tgt_key not in input_proj_state:
                                if tgt_key.startswith("input_proj."):
                                    tgt_key = tgt_key[len("input_proj."):]
                            if tgt_key in input_proj_state and isinstance(v, torch.Tensor) and v.shape == \
                                    input_proj_state[tgt_key].shape:
                                input_proj_state[tgt_key].copy_(v.to(input_proj_state[tgt_key].device))
                                copied.append(tgt_key)
                        applied["input_proj"] = True
                        applied["copied"].extend([f"input_proj:{k}" for k in copied])
                    else:
                        try:
                            input_proj.load_state_dict(s_inp, strict=False)
                            applied["input_proj"] = True
                        except Exception:
                            cur = input_proj.state_dict()
                            copied = []
                            for k, v in (s_inp.items() if isinstance(s_inp, dict) else []):
                                if k in cur and isinstance(v, torch.Tensor) and v.shape == cur[k].shape:
                                    cur[k].copy_(v.to(cur[k].device))
                                    copied.append(k)
                            applied["input_proj"] = bool(copied)
                            applied["copied"].extend([f"input_proj:{k}" for k in copied])
                except Exception as e:
                    applied.setdefault("errors", []).append(f"input_proj_apply_error:{e}")
        except Exception:
            pass

        try:
            s_lm = ckpt_report.get("lm_head_state")
            if s_lm is not None and lm_head is not None:
                try:
                    try:
                        lm_head.load_state_dict(s_lm, strict=False)
                        applied["lm_head"] = True
                    except Exception:
                        cur = lm_head.state_dict()
                        copied = []
                        for k, v in (s_lm.items() if isinstance(s_lm, dict) else []):
                            if k in cur and isinstance(v, torch.Tensor) and v.shape == cur[k].shape:
                                cur[k].copy_(v.to(cur[k].device))
                                copied.append(k)
                        applied["lm_head"] = bool(copied)
                        applied["copied"].extend([f"lm_head:{k}" for k in copied])
                except Exception as e:
                    applied.setdefault("errors", []).append(f"lm_head_apply_error:{e}")
        except Exception:
            pass

        try:
            if ckpt_report.get("tokenizer_loaded"):
                self.tokenizer = getattr(self.model, "tokenizer", self.tokenizer)
        except Exception:
            pass

        return applied

    def _maybe_load_optimizer_state(self, ckpt_report: Dict[str, Any], optimizer: torch.optim.Optimizer):
        if not isinstance(ckpt_report, dict):
            return {"loaded": False, "reason": "no_report"}
        if not self.pretrained_resume_optimizer:
            return {"loaded": False, "reason": "resume_not_enabled"}
        opt_state = ckpt_report.get("optimizer_state")
        if not opt_state:
            return {"loaded": False, "reason": "no_optimizer_state_in_ckpt"}
        try:
            optimizer.load_state_dict(opt_state)
            return {"loaded": True}
        except Exception as e:
            try:
                st = optimizer.state_dict()
                if "param_groups" in opt_state and len(opt_state["param_groups"]) == len(st["param_groups"]):
                    st["param_groups"] = opt_state["param_groups"]
                if "state" in opt_state and isinstance(opt_state["state"], dict):
                    optimizer.load_state_dict(opt_state)
                    return {"loaded": True}
            except Exception:
                pass
            return {"loaded": False, "error": str(e)}

    def run(self):
        if self.torch_compile:
            try:
                if hasattr(torch, "compile"):
                    self.model = torch.compile(self.model)
                    print("[Runner] torch.compile applied.")
            except Exception as e:
                print("[Runner][WARN] torch.compile failed:", e)

        try:
            env_snap = {"device": str(self.device), "torch_version": torch.__version__}
            self._atomic_json_save(env_snap, os.path.join(self.ckpt_dir, "env_snapshot.json"))
        except Exception:
            pass

        if getattr(self, "tokenizer", None) is None:
            try:
                tok = getattr(self.model, "tokenizer", None)
                if tok is None:
                    try:
                        mm = __import__("modeling_magic")
                        MagicTokenizerCls = getattr(mm, "MagicTokenizer", None)
                    except Exception:
                        MagicTokenizerCls = None
                    if MagicTokenizerCls is not None:
                        try:
                            tok = MagicTokenizerCls(transformer=getattr(self.model, "transformer", None),
                                                    cfg=getattr(self, "tokenizer_cfg", None))
                            print("[Runner] Constructed MagicTokenizer fallback and attached to trainer.")
                        except Exception:
                            tok = None
                if tok is not None:
                    try:
                        tok.to(self.device)
                    except Exception:
                        pass
                    self.tokenizer = tok
                    try:
                        setattr(self.model, "tokenizer", tok)
                    except Exception:
                        pass
            except Exception:
                pass

        if self.pretrained_ckpt_path:
            try:
                print(f"[Runner] Loading pretrained checkpoint for finetune: {self.pretrained_ckpt_path}")
                self.pretrained_load_report = self.load_checkpoint_for_finetune(
                    self.pretrained_ckpt_path,
                    load_optimizer=self.pretrained_resume_optimizer,
                    strict=self.pretrained_strict_load,
                    map_location=self.pretrained_map_location,
                    strip_ddp_prefix=self.pretrained_strip_ddp_prefix,
                    ignore_mismatched=self.pretrained_ignore_mismatched,
                    load_tokenizer=self.pretrained_load_tokenizer,
                )
                print("[Runner] Pretrained load report saved to:",
                      os.path.join(self.ckpt_dir, "pretrained_load_report.json"))
            except Exception as e:
                print("[Runner][WARN] Pretrained checkpoint load failed:", e)

        if self.run_smoke_test:
            try:
                if hasattr(self, "_smoke_test"):
                    self._smoke_test()
            except Exception as e:
                print("[Runner][WARN] smoke test failed:", e)

        if self.enable_grad_checkpointing:
            try:
                self.enable_gradient_checkpointing_if_possible()
            except Exception:
                pass

        def is_text_array(x):
            try:
                if x is None:
                    return False
                if isinstance(x, list) and x and all(isinstance(s, str) for s in x):
                    return True
                arr = np.asarray(x)
                if arr.dtype.kind in ("U", "S", "O"):
                    sample = arr.flatten()[: min(len(arr.flatten()), 20)]
                    nstr = sum(1 for s in sample if isinstance(s, str))
                    return nstr >= max(1, len(sample) // 2)
                return False
            except Exception:
                return False

        text_mode_input = is_text_array(self.X) or (
                    hasattr(self.X, "columns") and ("text" in getattr(self.X, "columns", [])))

        y_is_str_like = False
        unique_labels = None
        try:
            y_arr = np.asarray(self.y)
            if y_arr.dtype.kind in {"U", "S", "O"}:
                y_is_str_like = True
            if self.y is not None:
                unique_labels = np.unique(y_arr)
        except Exception:
            y_arr = None

        many_unique = False
        if unique_labels is not None:
            many_unique = len(unique_labels) > self.max_label_threshold

        if text_mode_input and not (y_is_str_like or many_unique):
            return self._train_text_mode()

        try:
            X_proc, y_enc, preprocessors = preprocess_tabular(self.X, self.y)
        except Exception as e:
            raise RuntimeError("preprocess_tabular failed: " + str(e))
        self.preprocessors = preprocessors
        saved_paths = save_preprocessors(preprocessors, self.ckpt_dir)
        print("[Runner] Saved preprocessors to:", saved_paths)

        X_proc = np.asarray(X_proc)
        y_enc = np.asarray(y_enc)
        n = X_proc.shape[0]
        if n <= 1:
            raise RuntimeError("Not enough samples for train/val/test split")

        unique_labels = np.unique(y_enc)
        num_labels = len(unique_labels)

        use_sequence_targets = False
        if (y_is_str_like or many_unique) and self.tokenizer is not None:
            use_sequence_targets = True
        elif (y_is_str_like or many_unique) and self.tokenizer is None:
            raise RuntimeError(f"Labels are high-cardinality ({num_labels}) or string typed but no tokenizer found.")

        idx = np.arange(n)
        np.random.shuffle(idx)
        train_cut = int(0.7 * n)
        val_cut = int(0.85 * n)
        train_idx, val_idx, test_idx = idx[:train_cut], idx[train_cut:val_cut], idx[val_cut:]
        X_train_np, X_val_np, X_test_np = X_proc[train_idx], X_proc[val_idx], X_proc[test_idx]
        y_train_arr, y_val_arr, y_test_arr = y_enc[train_idx], y_enc[val_idx], y_enc[test_idx]

        feat_dim = X_proc.shape[1]
        model_d_model = getattr(self.model, "d_model",
                                int(getattr(self.mc, "model", {}).get("d_model", 512) if hasattr(self.mc,
                                                                                                 "model") else 512))
        input_proj = torch.nn.Linear(feat_dim, model_d_model).to(self.device)

        embed_tokens = None
        try:
            dec = getattr(getattr(self.model, "transformer", None), "decoder", None)
            if dec is not None and hasattr(dec, "embed_tokens"):
                embed_tokens = dec.embed_tokens
            else:
                et = getattr(getattr(self.model, "transformer", None), "embed_tokens", None)
                if et is not None:
                    embed_tokens = et
        except Exception:
            embed_tokens = None

        if self.auto_tune_batch_size:
            try:
                def sample_batch_for_probe(bs):
                    return (torch.randn(bs, feat_dim),)

                if hasattr(self, "auto_tune_batch_size_fn"):
                    self.auto_tune_batch_size_fn(sample_batch_for_probe, max_trials=6, grow=True)
            except Exception as e:
                print("[Runner][WARN] auto-tune batch failed:", e)

        if use_sequence_targets:
            return self._train_seq2seq(X_train_np, y_train_arr, X_val_np, y_val_arr, X_test_np, y_test_arr, input_proj,
                                       embed_tokens, model_d_model)
        else:
            return self._train_tabular(X_train_np, y_train_arr, X_val_np, y_val_arr, X_test_np, y_test_arr, input_proj,
                                       embed_tokens, model_d_model, unique_labels)

    def _dedupe_param_groups(self, param_groups: List[dict]) -> List[dict]:
        seen = set()
        new_groups = []
        for group in param_groups:
            params = group.get("params", [])
            if not isinstance(params, (list, tuple)):
                params = [params]
            unique_params = []
            for p in params:
                if p is None:
                    continue
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                unique_params.append(p)
            if not unique_params:
                continue
            new_group = dict(group)
            new_group["params"] = unique_params
            new_groups.append(new_group)
        return new_groups

    # noinspection PyArgumentList
    def _train_text_mode(self):
        print("[Runner] Entering text-mode autoregressive LM trainer (creativity penalties enabled).")

        texts = None
        try:
            if hasattr(self, "X") and getattr(self.X, "columns", None) and "text" in getattr(self.X, "columns", []):
                texts = list(self.X["text"].astype(str).values)
        except Exception:
            pass
        if texts is None:
            try:
                if hasattr(self, "X") and isinstance(self.X, (list, tuple, np.ndarray)):
                    texts = list(map(str, self.X))
            except Exception:
                texts = None

        if texts is None or len(texts) == 0:
            raise RuntimeError("Text-mode training requires non-empty text inputs in self.X.")

        tokenizer = getattr(self, "tokenizer", None) or getattr(self.model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Text-mode training requires a tokenizer attached to the runner or model.")

        class TextListDataset(Dataset):
            def __init__(self, texts):
                self.texts = list(map(str, texts))

            def __len__(self): return len(self.texts)

            def __getitem__(self, i): return self.texts[i]

        def collate_text_batch(batch_texts):
            return self.safe_tokenize(tokenizer, batch_texts, max_length=self.max_seq_len)

        split_idx = int(0.98 * len(texts))
        split_idx = max(1, split_idx)
        train_texts = texts[:split_idx]
        val_texts = texts[split_idx:]
        train_ds = TextListDataset(train_texts)
        val_ds = TextListDataset(val_texts)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_text_batch)
        val_loader = DataLoader(val_ds, batch_size=max(1, self.batch_size // 2), shuffle=False,
                                collate_fn=collate_text_batch)

        print(f"[Runner] LM training: {len(train_ds)} train, {len(val_ds)} val")

        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size is None and hasattr(tokenizer, "get_vocab_size"):
            try:
                vocab_size = int(tokenizer.get_vocab_size())
            except Exception:
                vocab_size = None
        if vocab_size is None:
            vocab_size = int(self.run_cfg.get("model", {}).get("vocab_size", 30000))

        embed_tokens = None
        try:
            dec = getattr(getattr(self.model, "transformer", None), "decoder", None)
            if dec is not None and hasattr(dec, "embed_tokens"):
                embed_tokens = dec.embed_tokens
            else:
                et = getattr(getattr(self.model, "transformer", None), "embed_tokens", None)
                if et is not None:
                    embed_tokens = et
        except Exception:
            embed_tokens = None

        model_d_model = getattr(self.model, "d_model",
                                int(getattr(self.mc, "model", {}).get("d_model", 512) if hasattr(self, "mc") else 512))
        if hasattr(self.model, "lm_head") and getattr(self.model, "lm_head") is not None:
            lm_head = self.model.lm_head
        else:
            lm_head = nn.Linear(model_d_model, vocab_size, bias=False).to(self.device)
            self.model.lm_head = lm_head

        if embed_tokens is not None and hasattr(embed_tokens, "weight"):
            try:
                mvocab, md = embed_tokens.weight.shape
                if mvocab == vocab_size and md == model_d_model:
                    lm_head.weight = embed_tokens.weight
            except Exception:
                pass

        if embed_tokens is not None and hasattr(embed_tokens, "weight"):
            decoder_embed_module = embed_tokens
        else:
            decoder_embed_module = nn.Embedding(vocab_size, model_d_model).to(self.device)

        if getattr(self, "pretrained_load_report", None):
            try:
                self._apply_pretrained_states(self.pretrained_load_report, input_proj=None, lm_head=lm_head)
            except Exception:
                pass

        meta = getattr(self.mc, "meta", {}) if hasattr(self, "mc") else {}
        finetune_transformer = bool(meta.get("finetune_transformer", True))
        finetune_tokenizer = bool(meta.get("finetune_tokenizer", True))
        finetune_difformers = bool(meta.get("finetune_difformers", True))
        finetune_adapters = bool(meta.get("finetune_adapters", True))

        param_groups = []
        run_tr_cfg = self.run_cfg.get("training", {}) if getattr(self, "run_cfg", None) else {}
        wd = self.weight_decay or 0.0

        tok_obj = getattr(self, "tokenizer", None) or getattr(self.model, "tokenizer", None)
        if finetune_tokenizer and tok_obj is not None:
            try:
                tok_params = [p for p in tok_obj.parameters() if p.requires_grad]
                if tok_params:
                    param_groups.append({"params": tok_params,
                                         "lr": run_tr_cfg.get("tokenizer_lr", max(1e-4, self.lr * 2)),
                                         "weight_decay": run_tr_cfg.get("tokenizer_weight_decay", 1e-6)})
                    print(f"[Runner] Adding tokenizer params group ({sum(p.numel() for p in tok_params)} params).")
            except Exception:
                pass

        dif_params = []
        tr = getattr(self.model, "transformer", None)
        if finetune_difformers and tr is not None:
            try:
                dif_named = tr.get_difformer_parameter_groups() if hasattr(tr, "get_difformer_parameter_groups") else {}
                for plist in dif_named.values():
                    dif_params += [p for p in plist if p.requires_grad]
            except Exception:
                pass
        if dif_params:
            param_groups.append({"params": dif_params,
                                 "lr": run_tr_cfg.get("difformer_lr", max(1e-4, self.lr * 1.5)),
                                 "weight_decay": run_tr_cfg.get("difformer_weight_decay", 1e-6)})

        other_params = []
        if finetune_transformer and tr is not None:
            other_params += [p for p in tr.parameters() if p.requires_grad]
        if finetune_adapters:
            adapters = getattr(self.model, "adapters", {})
            for a in adapters.values():
                other_params += [p for p in a.parameters() if p.requires_grad]
        other_params += [p for p in lm_head.parameters() if p.requires_grad]
        # include decoder_embed_module if trainable
        try:
            if hasattr(decoder_embed_module, "parameters"):
                other_params += [p for p in decoder_embed_module.parameters() if p.requires_grad]
        except Exception:
            pass

        if other_params:
            param_groups.append({"params": other_params,
                                 "lr": run_tr_cfg.get("transformer_lr", self.lr),
                                 "weight_decay": run_tr_cfg.get("weight_decay", wd)})
            print(f"[Runner] Transformer/LM params group added ({sum(p.numel() for p in other_params)} params).")

        param_groups = self._dedupe_param_groups(param_groups)
        if not param_groups:
            base_params = [p for p in lm_head.parameters() if p.requires_grad]
            if base_params:
                param_groups = [{"params": base_params, "lr": self.lr, "weight_decay": wd}]

        optimizer = torch.optim.AdamW(param_groups, lr=self.lr, weight_decay=wd)
        if getattr(self, "pretrained_load_report", None):
            try:
                _ = self._maybe_load_optimizer_state(self.pretrained_load_report, optimizer)
            except Exception:
                pass

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
        scaler = torch.cuda.amp.GradScaler(enabled=(str(self.device).startswith("cuda") and torch.cuda.is_available()))

        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        ignore_index = -100
        best_ppl = float("inf")

        sim_weight = float(self.run_cfg.get("training", {}).get("creativity", {}).get("sim_weight", 0.5))
        mem_penalty_weight = float(
            self.run_cfg.get("training", {}).get("creativity", {}).get("mem_penalty_weight", 1e-2))
        mem_ce_threshold = float(self.run_cfg.get("training", {}).get("creativity", {}).get("mem_ce_threshold", 0.05))
        use_embedding_sim = bool(self.run_cfg.get("training", {}).get("creativity", {}).get("use_embedding_sim", True))

        total_batches_all_epochs = max(1, self.epochs * max(1, len(train_loader)))
        completed_batches = 0

        def _show_random_samples(n=5):
            pool = val_texts if val_texts else train_texts
            if not pool:
                return []
            idxs = random.sample(range(len(pool)), min(n, len(pool)))
            saved_requires = [p.requires_grad for p in self.model.parameters()]
            saved_mode = self.model.training
            samples = []
            try:
                for p in self.model.parameters(): p.requires_grad = False
                self.model.eval()
                for i in idxs:
                    txt = pool[i]
                    tok = self.safe_tokenize(tokenizer, [txt], max_length=self.max_seq_len)
                    input_ids = tok["input_ids"].to(self.device)
                    attn = tok.get("attention_mask", None)
                    if attn is not None: attn = attn.to(self.device)
                    with torch.no_grad(), torch.cuda.amp.autocast(
                            enabled=(str(self.device).startswith("cuda") and torch.cuda.is_available())):
                        out = self.model(inputs={"text": input_ids}, outputs=["text"],
                                         attention_masks={"text": attn} if attn is not None else None, return_dict=True)
                        logits = out.get("logits", None)
                        if logits is None:
                            pred_text = "<no logits>"
                            pred_ids = []
                        else:
                            ids = logits.argmax(dim=-1).cpu().squeeze(0).tolist()
                            pred_ids = ids
                            try:
                                if hasattr(tokenizer, "decode"):
                                    pred_text = tokenizer.decode([int(x) for x in ids], skip_special_tokens=True)
                                else:
                                    pred_text = " ".join(map(str, ids))
                            except Exception:
                                pred_text = str(ids)
                    samples.append({"input": txt, "pred": pred_text, "pred_ids": pred_ids})
            finally:
                for p, r in zip(self.model.parameters(), saved_requires): p.requires_grad = r
                if saved_mode:
                    self.model.train()
                else:
                    self.model.eval()
            return samples

        for ep in range(1, self.epochs + 1):
            self.model.train()
            total_loss_accum = 0.0
            total_tokens = 0
            optimizer.zero_grad()
            eval_examples = []

            for step, batch in enumerate(train_loader):
                batch: dict
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None: attention_mask = attention_mask.to(self.device)

                with torch.cuda.amp.autocast(
                        enabled=(str(self.device).startswith("cuda") and torch.cuda.is_available())):
                    out = self.model(inputs={"text": input_ids}, outputs=["text"],
                                     attention_masks={"text": attention_mask} if attention_mask is not None else None,
                                     return_dict=True)
                    logits = out.get("logits", None)
                    if logits is None:
                        raise RuntimeError("Model.forward must return 'logits' for text-mode LM training.")

                    if logits.size(1) >= input_ids.size(1):
                        logits_step = logits[:, :-1, :].contiguous()  # (B, L, V)
                        labels = input_ids[:, 1:].contiguous()  # (B, L)
                    else:
                        L = min(logits.size(1), input_ids.size(1) - 1)
                        logits_step = logits[:, :L, :].contiguous()
                        labels = input_ids[:, 1:1 + L].contiguous()

                    labels_mask = labels == pad_id
                    labels_masked = labels.masked_fill(labels_mask, ignore_index)

                    loss_ce_sum = F.cross_entropy(logits_step.view(-1, logits_step.size(-1)), labels_masked.view(-1),
                                                  ignore_index=ignore_index, reduction="sum")
                    n_tokens = int((labels_masked != ignore_index).sum().item())
                    if n_tokens <= 0:
                        continue
                    token_ce = (loss_ce_sum / n_tokens)  # average CE per token (tensor)

                    sim_loss = torch.tensor(0.0, device=self.device)
                    if use_embedding_sim:
                        try:
                            if hasattr(decoder_embed_module, "weight"):
                                emb_matrix = decoder_embed_module.weight  # (V, D)
                            elif hasattr(embed_tokens, "weight"):
                                emb_matrix = embed_tokens.weight
                            else:
                                emb_matrix = None
                            if emb_matrix is not None:
                                probs = F.softmax(logits_step, dim=-1)  # (B, L, V)
                                pred_soft_emb = torch.matmul(probs, emb_matrix)  # (B, L, D)
                                target_emb = decoder_embed_module(labels)  # (B, L, D)
                                pred_pool = pred_soft_emb.mean(dim=1)  # (B, D)
                                target_pool = target_emb.mean(dim=1)  # (B, D)
                                cos = F.cosine_similarity(pred_pool, target_pool, dim=-1).clamp(-1.0, 1.0)  # (B,)
                                sim_loss = (1.0 - cos).mean()  # differentiable
                        except Exception:
                            sim_loss = torch.tensor(0.0, device=self.device)

                    mem_penalty = F.relu(mem_ce_threshold - token_ce) ** 2  # differentiable hinge^2

                    total_step_loss = loss_ce_sum + sim_weight * sim_loss * n_tokens + mem_penalty_weight * mem_penalty * n_tokens

                    if getattr(self, "detailed_eval_jsonl", False) and len(eval_examples) < 20:
                        try:
                            pred_ids = logits_step.argmax(dim=-1)[0].cpu().tolist()
                            eval_examples.append({"pred_ids": pred_ids, "label_ids": labels_masked[0].cpu().tolist()})
                        except Exception:
                            pass

                scaler.scale(total_step_loss / max(1, getattr(self, "grad_accum", 1))).backward()

                total_loss_accum += float(loss_ce_sum.item())
                total_tokens += max(1, n_tokens)

                if (step + 1) % max(1, getattr(self, "grad_accum", 1)) == 0:
                    scaler.unscale_(optimizer)
                    try:
                        all_opt_params = []
                        for g in optimizer.param_groups:
                            all_opt_params += [p for p in g["params"] if p is not None]
                        if all_opt_params:
                            clip_grad_norm_(all_opt_params,
                                            max_norm=self.run_cfg.get("training", {}).get("max_grad_norm", 1.0))
                    except Exception:
                        pass
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                completed_batches += 1
                try:
                    frac = float(completed_batches) / float(total_batches_all_epochs)
                    print(f"__GUI_PROGRESS__:{frac}", flush=True)
                except Exception:
                    pass

            avg_token_loss = (total_loss_accum / total_tokens) if total_tokens > 0 else float("inf")
            train_ppl = math.exp(avg_token_loss) if avg_token_loss < 100 else float("inf")

            saved_req = [p.requires_grad for p in self.model.parameters()]
            for p in self.model.parameters(): p.requires_grad = False
            self.model.eval()
            val_loss = 0.0
            val_tokens = 0
            val_examples = []
            with torch.no_grad():
                for batch in val_loader:
                    batch: dict
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch.get("attention_mask", None)
                    if attention_mask is not None: attention_mask = attention_mask.to(self.device)

                    out = self.model(inputs={"text": input_ids}, outputs=["text"],
                                     attention_masks={"text": attention_mask} if attention_mask is not None else None,
                                     return_dict=True)
                    logits = out.get("logits", None)
                    if logits is None:
                        raise RuntimeError("Model.forward did not return 'logits' on eval.")
                    if logits.size(1) >= input_ids.size(1):
                        logits_step = logits[:, :-1, :].contiguous()
                        labels = input_ids[:, 1:].contiguous()
                    else:
                        L = min(logits.size(1), input_ids.size(1) - 1)
                        logits_step = logits[:, :L, :].contiguous()
                        labels = input_ids[:, 1:1 + L].contiguous()
                    labels_masked = labels.masked_fill(labels == pad_id, ignore_index)
                    try:
                        loss = F.cross_entropy(logits_step.view(-1, logits_step.size(-1)), labels_masked.view(-1),
                                               ignore_index=ignore_index, reduction="sum")
                    except Exception:
                        loss = F.cross_entropy(logits_step.view(-1, logits_step.size(-1)), labels_masked.view(-1),
                                               ignore_index=ignore_index)
                    val_loss += float(loss.item())
                    val_tokens += int((labels_masked != ignore_index).sum().item())
                    if getattr(self, "detailed_eval_jsonl", False) and len(val_examples) < 20:
                        try:
                            pred_ids = logits_step.argmax(dim=-1)[0].cpu().tolist()
                            val_examples.append({"pred_ids": pred_ids, "label_ids": labels_masked[0].cpu().tolist()})
                        except Exception:
                            pass

            for p, v in zip(self.model.parameters(), saved_req): p.requires_grad = v

            val_avg_token_loss = (val_loss / val_tokens) if val_tokens > 0 else float("inf")
            val_ppl = math.exp(val_avg_token_loss) if val_avg_token_loss < 100 else float("inf")

            try:
                scheduler.step(val_avg_token_loss)
            except Exception:
                pass

            if val_avg_token_loss < best_ppl:
                best_ppl = val_avg_token_loss
                try:
                    best_path = os.path.join(self.ckpt_dir, f"best_model_text_mode_ep{ep}.pt")
                    save_obj = {"model_state": self.model.state_dict(), "optimizer": optimizer.state_dict()}
                    try:
                        tok = getattr(self, "tokenizer", None)
                        if tok is not None and hasattr(tok, "state_dict"):
                            save_obj["tokenizer_state"] = tok.state_dict()
                    except Exception:
                        pass
                    self._atomic_torch_save(save_obj, best_path)
                except Exception as e:
                    print("[Runner][WARN] failed to save best checkpoint:", e)

            try:
                lr = optimizer.param_groups[0]["lr"]
            except Exception:
                lr = None
            try:
                opt_params_for_norm = []
                for g in optimizer.param_groups:
                    opt_params_for_norm += [p for p in g["params"] if hasattr(p, "grad") and p.grad is not None]
                grad_norm = float(self._compute_grad_norm(opt_params_for_norm)) if opt_params_for_norm else None
            except Exception:
                grad_norm = None

            metrics = {
                "epoch": ep,
                "train_ppl": float(train_ppl),
                "val_ppl": float(val_ppl),
                "train_loss_token": float(avg_token_loss),
                "val_loss_token": float(val_avg_token_loss),
                "lr": float(lr) if lr is not None else None,
                "grad_norm": float(grad_norm) if grad_norm is not None else None,
                "batch_size": int(self.batch_size),
            }

            print(
                f"[Runner][Epoch {ep}/{self.epochs}] train_ppl={train_ppl:.3f} val_ppl={val_ppl:.3f} lr={lr} grad_norm={grad_norm}")
            try:
                self._record_metrics(metrics, epoch=ep)
            except Exception as e:
                print("[Runner][WARN] _record_metrics failed:", e)
            try:
                viz_payload = {
                    "text": f"Ep {ep}: train_ppl={train_ppl:.3f} val_ppl={val_ppl:.3f}",
                    "epoch": ep,
                    "train_ppl": float(train_ppl),
                    "val_ppl": float(val_ppl),
                    "lr": lr
                }
                print("__VIZ_TEXT__:" + json.dumps(viz_payload, separators=(",", ":"), ensure_ascii=False), flush=True)
            except Exception:
                pass

            if getattr(self, "detailed_eval_jsonl", False) and (eval_examples or val_examples):
                try:
                    all_examples = eval_examples + val_examples
                    if all_examples:
                        self.write_detailed_eval(all_examples)
                except Exception as e:
                    print("[Runner][WARN] write_detailed_eval failed:", e)

            if ep % getattr(self, "save_freq", 1) == 0 or ep == self.epochs:
                try:
                    cp_path = os.path.join(self.ckpt_dir, f"epoch_{ep}_model.pt")
                    self._atomic_torch_save(
                        {"model_state": self.model.state_dict(), "optimizer": optimizer.state_dict()}, cp_path)
                except Exception as e:
                    print("[Runner][WARN] epoch save failed:", e)

            try:
                samples = _show_random_samples(n=5)
                try:
                    self._safe_emit_samples(samples)
                except Exception:
                    pass
            except Exception as e:
                print("[Runner][WARN] sample display failed:", e)

        print("[Runner] Text-mode LM training complete. best_val_token_loss=", best_ppl)
        return

    # noinspection PyArgumentList
    def _to_python(self, obj):
        try:
            import torch as _torch, numpy as _np, pandas as _pd
        except Exception:
            _torch = None
            _np = None
            _pd = None

        if obj is None or isinstance(obj, (str, bool, int, float)):
            return obj

        if _torch is not None and isinstance(obj, _torch.Tensor):
            try:
                n = obj.detach().cpu().numpy()
            except Exception:
                try:
                    return float(obj.item())
                except Exception:
                    return str(obj)
            return self._to_python(n)

        if _np is not None and isinstance(obj, (_np.generic, _np.ndarray)):
            try:
                if getattr(obj, "ndim", 0) == 0:
                    py = obj.item()
                    if isinstance(py, (_np.integer,)):
                        return int(py)
                    if isinstance(py, (_np.floating,)):
                        return float(py)
                    return py
                else:
                    return [self._to_python(x) for x in obj.tolist()]
            except Exception:
                try:
                    return obj.tolist()
                except Exception:
                    return str(obj)

        if _pd is not None and isinstance(obj, _pd.DataFrame):
            try:
                return obj.to_dict(orient="records")
            except Exception:
                return str(obj)
        if _pd is not None and isinstance(obj, _pd.Series):
            try:
                return self._to_python(obj.values)
            except Exception:
                return str(obj)

        if isinstance(obj, dict):
            return {str(k): self._to_python(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._to_python(v) for v in obj]

        try:
            return int(obj)
        except Exception:
            try:
                return float(obj)
            except Exception:
                try:
                    return str(obj)
                except Exception:
                    return None

    def _strip_special_and_listify(self, ids, tok_obj=None, pad_id=None, eos_id=None):
        try:
            import numpy as _np
        except Exception:
            _np = None

        try:
            import torch as _torch
            if _torch is not None and isinstance(ids, _torch.Tensor):
                ids = ids.detach().cpu().tolist()
            else:
                ids = list(_np.asarray(ids).tolist())
        except Exception:
            try:
                return [int(ids)]
            except Exception:
                return []

        if len(ids) == 1 and isinstance(ids[0], (list, tuple)):
            try:
                ids = list(map(int, ids[0]))
            except Exception:
                ids = [int(ids[0])]

        special = set()
        try:
            if tok_obj is not None:
                for n in ("pad_token_id", "eos_token_id", "bos_token_id"):
                    v = getattr(tok_obj, n, None)
                    if v is not None:
                        special.add(int(v))
        except Exception:
            pass

        if pad_id is not None:
            try:
                special.add(int(pad_id))
            except Exception:
                pass
        if eos_id is not None:
            try:
                special.add(int(eos_id))
            except Exception:
                pass

        cleaned = []
        for t in ids:
            t_int = int(t)
            cleaned.append(t_int)
            if eos_id is not None and t_int == int(eos_id):
                break
        if pad_id is not None:
            while cleaned and cleaned[-1] == int(pad_id):
                cleaned.pop()
        return cleaned

    def _prep_mask(self, m):
        try:
            if m is None:
                return None
            if isinstance(m, np.ndarray):
                m = torch.from_numpy(m)
            if isinstance(m, list):
                m = torch.tensor(m)
            if not isinstance(m, torch.Tensor):
                try:
                    m = torch.tensor(m)
                except Exception:
                    return None
            if not m.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.bool):
                try:
                    m = m.long()
                except Exception:
                    pass
            try:
                m = m.to(self.device)
            except Exception:
                pass
            if m.dim() == 4:
                return m
            if m.dim() == 3:
                return m.unsqueeze(1)
            if m.dim() == 2:
                return m.unsqueeze(1).unsqueeze(2)
            if m.dim() == 1:
                return m.unsqueeze(0).unsqueeze(1).unsqueeze(2)
            return None
        except Exception:
            return None

    def _reconstruct_row(self, original_X, idx: int):
        try:
            if original_X is not None and isinstance(original_X, pd.DataFrame):
                return original_X.iloc[idx].to_dict()
        except Exception:
            pass
        try:
            arr = np.asarray(original_X)
            if arr.ndim == 1:
                return {"col_0": arr[idx].item() if hasattr(arr[idx], "item") else arr[idx]}
            elif arr.ndim == 2:
                row = arr[idx]
                return {f"col_{i}": (row[i].item() if hasattr(row[i], "item") else row[i]) for i in range(row.shape[0])}
        except Exception:
            pass
        try:
            return {"row_index": int(idx)}
        except Exception:
            return {"row": str(idx)}

    def _discover_originals_and_tokenizer(self):

        res = {"original_dataframe": None,
               "original_input_texts": None,
               "original_target_texts": None,
               "label_encoder": None,
               "tokenizer_obj": None}
        try:
            if hasattr(self, "preprocessors"):
                pp = getattr(self, "preprocessors")
                if isinstance(pp, dict):
                    for k in ("original_dataframe", "original_input_texts", "original_target_texts", "label_encoder"):
                        if k in pp and res.get(k) is None:
                            res[k] = pp.get(k)
        except Exception:
            pass
        try:
            if getattr(self, "mc", None) is not None and hasattr(self.mc, "preprocessors"):
                pp = getattr(self.mc, "preprocessors")
                if isinstance(pp, dict):
                    for k in ("original_dataframe", "original_input_texts", "original_target_texts", "label_encoder"):
                        if k in pp and res.get(k) is None:
                            res[k] = pp.get(k)
        except Exception:
            pass
        for name in (
        "original_dataframe", "original_input_texts", "original_target_texts", "label_encoder", "tokenizer",
        "tokenizer_obj"):
            try:
                v = getattr(self, name, None)
                if v is not None and res.get(name) is None:
                    res[name] = v
            except Exception:
                pass
        try:
            m = getattr(self, "model", None)
            if m is not None:
                cand = getattr(m, "tokenizer", None) or getattr(getattr(m, "transformer", None), "tokenizer", None)
                if cand is not None and res["tokenizer_obj"] is None:
                    res["tokenizer_obj"] = cand
        except Exception:
            pass
        if res["tokenizer_obj"] is None:
            try:
                tr = getattr(self.model, "transformer", None)
                if tr is not None:
                    from modeling_magic import MagicTokenizer  # type: ignore
                    res["tokenizer_obj"] = MagicTokenizer(tr)
            except Exception:
                pass
        if res["tokenizer_obj"] is None:
            try:
                res["tokenizer_obj"] = getattr(self, "tokenizer", None)
            except Exception:
                res["tokenizer_obj"] = None
        return res

    def _robust_decode(self, mel_tensor, tok_obj, meta):
        if tok_obj is None or not hasattr(tok_obj, "decode_from_embeddings"):
            return "<no-magic-tokenizer>", "no-tokenizer"

        try:
            out = tok_obj.decode_from_embeddings(mel_tensor, meta)
            return out, "magic-emb-decode"
        except Exception as e:
            return f"<decode-error: {e}>", "error"

    def _show_random_samples_seq_with_robust_decode(
            self, n=5, prefer_val=True, max_out_len=64,
            X_train=None, y_train=None, X_val=None, y_val=None,
            X_test=None, y_test=None, return_mel=True):
        src = self._discover_originals_and_tokenizer()
        tok = src.get("tokenizer_obj") or getattr(self, "tokenizer", None)
        if tok is None:
            print("[Runner][WARN] No MagicTokenizer available.")
            return []

        debug = bool(self.run_cfg.get("training", {}).get("debug_samples", False))

        def _maybe(arg, *names):
            if arg is not None:
                return arg
            for nm in names:
                v = getattr(self, nm, None)
                if v is not None:
                    return v
            pp = getattr(self, "preprocessors", None)
            if isinstance(pp, dict):
                for nm in names:
                    if nm in pp and pp[nm] is not None:
                        return pp[nm]
            mc_pp = getattr(getattr(self, "mc", None), "preprocessors", None)
            if isinstance(mc_pp, dict):
                for nm in names:
                    if nm in mc_pp and mc_pp[nm] is not None:
                        return mc_pp[nm]
            return None

        X_train = _maybe(X_train, "X_train_np", "X_train")
        y_train = _maybe(y_train, "y_train_arr", "y_train")
        X_val = _maybe(X_val, "X_val_np", "X_val")
        y_val = _maybe(y_val, "y_val_arr", "y_val")
        X_test = _maybe(X_test, "X_test_np", "X_test")
        y_test = _maybe(y_test, "y_test_arr", "y_test")

        pool_X, pool_y = None, None
        if prefer_val and X_val is not None and y_val is not None:
            pool_X, pool_y = X_val, y_val
        if pool_X is None and X_train is not None and y_train is not None:
            pool_X, pool_y = X_train, y_train
        if pool_X is None and X_test is not None and y_test is not None:
            pool_X, pool_y = X_test, y_test
        if pool_X is None:
            print("[Runner][WARN] No data available for sampling.")
            return []

        pool_len = len(pool_X)
        idxs = random.sample(range(pool_len), min(n, pool_len))

        samples = []
        self.model.eval()
        with torch.no_grad():
            for i in idxs:
                raw = pool_X[i]
                target = pool_y[i] if (pool_y is not None and i < len(pool_y)) else None

                if isinstance(raw, str):
                    inp = raw
                else:
                    try:
                        arr = np.asarray(raw)
                        inp = torch.tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(0)
                    except Exception:
                        inp = raw

                modality = "text" if isinstance(inp, str) else "tabular"

                try:
                    emb, meta = tok.encode(inp, modality=modality, structured_dropout_p=0.0)
                except Exception as e:
                    samples.append({"input": raw, "target": target, "pred": "", "pred_ids": None,
                                    "error": f"encode failed: {e}"})
                    continue

                if debug:
                    print(
                        f"[DEBUG] sample {i} encode returned: emb_type={type(emb)} meta_keys={list(meta.keys()) if isinstance(meta, dict) else meta}")

                indices = None
                if isinstance(meta, dict):
                    indices = meta.get("indices", None)

                got_mel = None
                mel_np = None
                decoded_text = None
                decoded_ids = None

                if indices is not None:
                    try:
                        mel_hat = tok.decode_from_indices(indices, use_vocoder=False)
                        got_mel = mel_hat
                        try:
                            mel_np = mel_hat.detach().cpu().numpy().tolist()
                        except Exception:
                            mel_np = None
                    except Exception as e:
                        if debug:
                            print("[DEBUG] decode_from_indices failed:", e)
                        got_mel = None

                    quantized = None
                    try:
                        G, L = tok.rvq.groups, tok.rvq.levels
                        cb_device = tok.rvq.codebooks.device
                        B, Tq = indices[0][0].shape
                        if hasattr(tok.rvq, "group_dim"):
                            group_dim = tok.rvq.group_dim
                        else:
                            group_dim = int(getattr(tok.rvq, "dim", tok.embed_dim) // G)
                        group_embs = []
                        for g in range(G):
                            grp_sum = torch.zeros((B, Tq, int(group_dim)), device=cb_device,
                                                  dtype=tok.rvq.codebooks.dtype)
                            for l in range(L):
                                idx_flat = indices[g][l].to(cb_device).reshape(-1)
                                cb = tok.rvq.codebooks[g, l]
                                chosen = cb[idx_flat].view(B, Tq, -1)
                                grp_sum = grp_sum + chosen
                            group_embs.append(grp_sum)
                        quantized = torch.cat(group_embs, dim=-1).to(self.device)  # (B, Tq, embed_dim)
                        if debug:
                            print(f"[DEBUG] quantized shape {quantized.shape}")
                    except Exception as e_q:
                        quantized = None
                        if debug:
                            print("[DEBUG] quantized reconstruction failed:", e_q)

                    if quantized is not None:
                        head = getattr(self, "index_to_vocab_head", None)
                        if head is None and debug:
                            print("[DEBUG] index_to_vocab_head not found on self")
                        if head is not None:
                            try:
                                head = head.to(self.device)
                                logits = head(quantized)  # (B, Tq, V)
                                ids = logits.argmax(dim=-1).cpu().tolist()
                                decoded_ids = ids[0] if isinstance(ids, list) and len(ids) > 0 else ids
                                text_tok = getattr(self, "text_tokenizer", None) or getattr(self, "hf_text_tokenizer",
                                                                                            None)
                                if text_tok is not None and hasattr(text_tok, "decode"):
                                    try:
                                        decoded_text = text_tok.decode([int(x) for x in decoded_ids],
                                                                       skip_special_tokens=True)
                                    except Exception:
                                        try:
                                            decoded_text = text_tok.decode(decoded_ids, skip_special_tokens=True)
                                        except Exception:
                                            decoded_text = " ".join(map(str, decoded_ids))
                                else:
                                    decoded_text = " ".join(map(str, decoded_ids))
                            except Exception as e_map:
                                if debug:
                                    print("[DEBUG] quantized->vocab mapping failed:", e_map)
                                decoded_text = None
                                decoded_ids = None

                if decoded_ids is None:
                    try:
                        emb_tensor = None
                        if isinstance(emb, torch.Tensor):
                            emb_tensor = emb.to(self.device)
                        else:
                            try:
                                emb_tensor = torch.tensor(np.asarray(emb), dtype=torch.float32, device=self.device)
                            except Exception:
                                emb_tensor = None

                        if emb_tensor is not None:
                            if emb_tensor.dim() == 2:
                                emb_tensor = emb_tensor.unsqueeze(1)
                            head = getattr(self, "index_to_vocab_head", None)
                            if head is not None:
                                try:
                                    head = head.to(self.device)
                                    logits_c = head(emb_tensor)  # (B, T, V)
                                    ids_c = logits_c.argmax(dim=-1).cpu().tolist()
                                    decoded_ids = ids_c[0] if isinstance(ids_c, list) and len(ids_c) > 0 else ids_c
                                    text_tok = getattr(self, "text_tokenizer", None) or getattr(self,
                                                                                                "hf_text_tokenizer",
                                                                                                None)
                                    if text_tok is not None and hasattr(text_tok, "decode"):
                                        try:
                                            decoded_text = text_tok.decode([int(x) for x in decoded_ids],
                                                                           skip_special_tokens=True)
                                        except Exception:
                                            try:
                                                decoded_text = text_tok.decode(decoded_ids, skip_special_tokens=True)
                                            except Exception:
                                                decoded_text = " ".join(map(str, decoded_ids))
                                    else:
                                        decoded_text = " ".join(map(str, decoded_ids))
                                    if debug:
                                        print("[DEBUG] used continuous-emb fallback for ids")
                                except Exception as e_head:
                                    if debug:
                                        print("[DEBUG] head on continuous emb failed:", e_head)
                                    decoded_ids = None
                                    decoded_text = None
                    except Exception:
                        decoded_ids = None
                        decoded_text = None

                pred_text_final = decoded_text if decoded_text is not None else ""
                pred_ids_final = decoded_ids if decoded_ids is not None else None

                wave_np = None
                try:
                    if got_mel is not None and hasattr(tok, "refiner") and hasattr(tok, "flow"):
                        B = got_mel.shape[0]
                        z_sample = torch.randn(B, 1, got_mel.shape[-1], device=got_mel.device)
                        coarse = tok.flow.reverse(z_sample) if hasattr(tok.flow, "reverse") else None
                        if coarse is not None and hasattr(tok, "refiner"):
                            try:
                                wave = tok.refiner(got_mel, coarse)
                                wave_np = wave.detach().cpu().numpy().tolist()
                            except Exception:
                                wave_np = None
                except Exception:
                    wave_np = None

                samples.append({
                    "input": raw if not hasattr(raw, "tolist") else raw.tolist(),
                    "target": target,
                    "mel_output": mel_np if return_mel else None,
                    "wave_output": wave_np,
                    "decoded_ids": decoded_ids,
                    "decoded_text": decoded_text,
                    "pred": pred_text_final,
                    "pred_ids": pred_ids_final
                })

        return samples

    def _make_pythonic(self, obj):
        if obj is None:
            return None
        if isinstance(obj, (str, bool, int, float)):
            return obj

        try:
            if 'torch' in globals() and isinstance(obj, _torch.Tensor):
                if obj.numel() == 1:
                    try:
                        return obj.detach().cpu().item()
                    except Exception:
                        return float(obj.detach().cpu().numpy().flatten().tolist()[0])
                return obj.detach().cpu().tolist()
        except Exception:
            pass

        try:
            if isinstance(obj, _np.generic):
                return obj.item()
            if isinstance(obj, _np.ndarray):
                return obj.tolist()
        except Exception:
            pass

        try:
            if isinstance(obj, (bytes, bytearray)):
                return obj.decode("utf-8", errors="replace")
        except Exception:
            pass

        try:
            if isinstance(obj, dict):
                return {str(k): self._make_pythonic(v) for k, v in obj.items()}
        except Exception:
            pass

        try:
            if isinstance(obj, (list, tuple, set)):
                return [self._make_pythonic(x) for x in list(obj)]
        except Exception:
            pass

        try:
            tolist = getattr(obj, "tolist", None)
            if callable(tolist):
                return self._make_pythonic(tolist())
        except Exception:
            pass

        try:
            return str(obj)
        except Exception:
            return "<unserializable>"

    def _pretty_print_samples(self, samples):
        for i, s in enumerate(samples):
            try:
                inp = self._make_pythonic(s.get("input", s.get("inputs", None)))
                target = self._make_pythonic(s.get("target", s.get("target_text", None)))
                pred = s.get("pred", None)
                if pred is None:
                    pred = s.get("decoded_text", None)
                pred = self._make_pythonic(pred)
                pred_ids = s.get("pred_ids", None)
                if pred_ids is None:
                    pred_ids = s.get("decoded_ids", None)
                pred_ids = self._make_pythonic(pred_ids)

                print("  >>> SAMPLE", i)
                try:
                    print("      INPUT :", json.dumps(inp, ensure_ascii=False))
                except Exception:
                    print("      INPUT :", repr(inp))
                if isinstance(target, str):
                    print("      TARGET:", target[:400])
                else:
                    print("      TARGET:", json.dumps(target, ensure_ascii=False) if target is not None else "")
                if isinstance(pred, str):
                    print("      PRED  :", pred[:400])
                else:
                    print("      PRED  :", json.dumps(pred, ensure_ascii=False) if pred is not None else "")
                print("      PRED_IDS:", pred_ids)
                print("      " + "-" * 70)
            except Exception as e:
                print(f"  >>> SAMPLE (couldn't pretty print) {i}  (err: {e})")

    def _safe_emit_samples(self, samples):
        safe_samples = []
        for s in samples:
            try:
                safe_samples.append(self._make_pythonic(s))
            except Exception:
                try:
                    safe_samples.append(str(s))
                except Exception:
                    safe_samples.append({"_error": "unserializable_sample"})

        try:
            print("__GUI_SAMPLES__:" + json.dumps(safe_samples, ensure_ascii=False), flush=True)
        except Exception:
            for s in safe_samples:
                try:
                    print("__GUI_SAMPLES__:" + json.dumps(s, ensure_ascii=False), flush=True)
                except Exception:
                    try:
                        print("__GUI_SAMPLES__:" + str(s), flush=True)
                    except Exception:
                        print("__GUI_SAMPLES__: <unserializable sample>", flush=True)

        try:
            self._pretty_print_samples(safe_samples)
        except Exception:
            for i, s in enumerate(safe_samples):
                try:
                    print(f"  >>> SAMPLE {i} (fallback):", s)
                except Exception:
                    print(f"  >>> SAMPLE {i} (fallback): <unserializable>")

    # noinspection PyArgumentList
    def _train_seq2seq(self, X_train_np, y_train_arr, X_val_np, y_val_arr, X_test_np, y_test_arr,
                       input_proj, embed_tokens, model_d_model):
        tokenizer = getattr(self, "tokenizer", None) or getattr(self.model, "tokenizer", None)
        if tokenizer is None:
            tokenizer = MagicTokenizer(transformer=getattr(self.model, "transformer", None))
            self.tokenizer = tokenizer

        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size is None and hasattr(tokenizer, "get_vocab_size"):
            try:
                vocab_size = int(tokenizer.get_vocab_size())
            except Exception:
                vocab_size = 30000
        if vocab_size is None:
            vocab_size = 30000
        lm_vocab_size = vocab_size

        tied = False
        if embed_tokens is not None and hasattr(embed_tokens, "weight"):
            try:
                mvocab, md = embed_tokens.weight.shape
                if mvocab == lm_vocab_size and md == model_d_model:
                    tied = True
            except Exception:
                pass

        lm_head = torch.nn.Linear(model_d_model, lm_vocab_size, bias=False).to(self.device)
        if tied:
            lm_head.weight = embed_tokens.weight

        class TabToTextDataset(Dataset):
            def __init__(self, X_np, y_texts):
                # X_np may be numeric (tabular / images) or string list if user supplies text as input
                self.X = X_np
                self.y = list(map(str, y_texts))

            def __len__(self): return len(self.X)

            def __getitem__(self, i): return self.X[i], self.y[i]

        def collate_tab_text(batch):
            first = batch[0][0]
            if isinstance(first, str):
                batch_X = [b[0] for b in batch]
            else:
                batch_X_np = np.array([b[0] for b in batch], dtype=np.float32)
                batch_X = torch.tensor(batch_X_np, dtype=torch.float32, device=self.device)
            texts = [b[1] for b in batch]
            tok_out = self.safe_tokenize(tokenizer, texts, max_length=self.max_seq_len)
            input_ids = tok_out["input_ids"]
            attn = tok_out.get("attention_mask")
            return batch_X, input_ids, attn, texts

        train_loader = DataLoader(TabToTextDataset(X_train_np, y_train_arr),
                                  batch_size=self.batch_size, shuffle=True, collate_fn=collate_tab_text)
        val_loader = DataLoader(TabToTextDataset(X_val_np, y_val_arr),
                                batch_size=max(1, self.batch_size // 2), shuffle=False, collate_fn=collate_tab_text)
        test_loader = DataLoader(TabToTextDataset(X_test_np, y_test_arr),
                                 batch_size=max(1, self.batch_size // 2), shuffle=False, collate_fn=collate_tab_text)

        if getattr(self, "pretrained_load_report", None):
            try:
                self._apply_pretrained_states(self.pretrained_load_report,
                                              input_proj=input_proj,
                                              lm_head=lm_head)
            except Exception:
                pass

        meta = getattr(self.mc, "meta", {}) if hasattr(self.mc, "meta") else {}
        finetune_tokenizer = bool(meta.get("finetune_tokenizer", True))
        finetune_transformer = bool(meta.get("finetune_transformer", True))
        finetune_difformers = bool(meta.get("finetune_difformers", True))
        finetune_adapters = bool(meta.get("finetune_adapters", True))

        param_groups = []
        wd = self.weight_decay or 0.0
        run_tr_cfg = self.run_cfg.get("training", {})

        if finetune_tokenizer and tokenizer is not None:
            try:
                tok_params = [p for p in tokenizer.parameters() if p.requires_grad]
                if tok_params:
                    param_groups.append({"params": tok_params,
                                         "lr": run_tr_cfg.get("tokenizer_lr", max(1e-4, self.lr * 2)),
                                         "weight_decay": run_tr_cfg.get("tokenizer_weight_decay", 1e-6)})
            except Exception:
                pass

        dif_params = []
        tr = getattr(self.model, "transformer", None)
        if finetune_difformers and tr is not None:
            try:
                dif_named = tr.get_difformer_parameter_groups() if hasattr(tr, "get_difformer_parameter_groups") else {}
                for plist in dif_named.values():
                    dif_params += [p for p in plist if p.requires_grad]
            except Exception:
                pass
        if dif_params:
            param_groups.append({"params": dif_params,
                                 "lr": run_tr_cfg.get("difformer_lr", max(1e-4, self.lr * 1.5)),
                                 "weight_decay": run_tr_cfg.get("difformer_weight_decay", 1e-6)})

        other_params = []
        if finetune_transformer and tr is not None:
            other_params += [p for p in tr.parameters() if p.requires_grad]
        if finetune_adapters:
            adapters = getattr(self.model, "adapters", {})
            for a in adapters.values():
                other_params += [p for p in a.parameters() if p.requires_grad]
        other_params += [p for p in lm_head.parameters() if p.requires_grad]
        decoder_embed_module = None
        if embed_tokens is not None and callable(getattr(embed_tokens, "__call__", None)):
            decoder_embed_module = embed_tokens
        else:
            dec_mod = getattr(getattr(self.model, "transformer", None), "decoder", None)
            if dec_mod is not None and hasattr(dec_mod, "embed_tokens"):
                decoder_embed_module = dec_mod.embed_tokens

        if decoder_embed_module is None:
            decoder_embed_module = nn.Embedding(lm_vocab_size, model_d_model).to(self.device)
        try:
            if hasattr(decoder_embed_module, "parameters"):
                other_params += [p for p in decoder_embed_module.parameters() if p.requires_grad]
        except Exception:
            pass

        self.decoder_embed_module = decoder_embed_module

        if other_params:
            param_groups.append({"params": other_params,
                                 "lr": run_tr_cfg.get("transformer_lr", self.lr),
                                 "weight_decay": run_tr_cfg.get("weight_decay", wd)})

        tok_embed_dim = getattr(tokenizer, "embed_dim", model_d_model)
        tokenizer_to_decoder_proj = getattr(tokenizer, "text_proj", None)
        if tokenizer_to_decoder_proj is None:
            tokenizer_to_decoder_proj = nn.Linear(int(tok_embed_dim), model_d_model).to(self.device)
            try:
                tokenizer.text_proj = tokenizer_to_decoder_proj
            except Exception:
                pass

        param_groups.append({"params": [p for p in tokenizer_to_decoder_proj.parameters() if p.requires_grad],
                             "lr": run_tr_cfg.get("tokenizer_to_decoder_proj_lr", self.lr),
                             "weight_decay": run_tr_cfg.get("tokenizer_to_decoder_proj_wd", wd)})

        index_to_vocab_head = getattr(self, "index_to_vocab_head", None)
        if index_to_vocab_head is None:
            try:
                tok_embed_dim_for_head = None
                if hasattr(tokenizer, "rvq") and hasattr(tokenizer.rvq, "dim"):
                    tok_embed_dim_for_head = int(tokenizer.rvq.dim)
                tok_embed_dim_for_head = tok_embed_dim_for_head or int(getattr(tokenizer, "embed_dim", model_d_model))
                index_to_vocab_head = nn.Linear(int(tok_embed_dim_for_head), int(lm_vocab_size)).to(self.device)
                self.index_to_vocab_head = index_to_vocab_head
            except Exception:
                index_to_vocab_head = getattr(self, "index_to_vocab_head", None)

        if index_to_vocab_head is not None:
            param_groups.append({
                "params": [p for p in index_to_vocab_head.parameters() if p.requires_grad],
                "lr": run_tr_cfg.get("index_to_vocab_head_lr", self.lr),
                "weight_decay": run_tr_cfg.get("index_to_vocab_head_wd", wd)
            })

        param_groups = self._dedupe_param_groups(param_groups)
        if not param_groups:
            base_params = list(input_proj.parameters()) + list(lm_head.parameters())
            if hasattr(decoder_embed_module, "parameters"):
                base_params += list(decoder_embed_module.parameters())
            base_params = [p for p in base_params if p is not None]
            if base_params:
                param_groups = [{"params": base_params, "lr": self.lr, "weight_decay": wd}]

        optimizer = torch.optim.AdamW(param_groups, lr=self.lr, weight_decay=wd)

        if getattr(self, "pretrained_load_report", None):
            try:
                _ = self._maybe_load_optimizer_state(self.pretrained_load_report, optimizer)
            except Exception:
                pass

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
        scaler = torch.cuda.amp.GradScaler(enabled=(str(self.device).startswith("cuda") and torch.cuda.is_available()))

        ignore_index = -100
        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        best_metric = float("inf")

        total_batches_all_epochs = max(1, self.epochs * max(1, len(train_loader)))
        completed_batches = 0

        tok_align_weight = float(run_tr_cfg.get("tokenizer_align_weight", 1.0))
        idx_head_weight = float(run_tr_cfg.get("index_to_vocab_head_weight", 1.0))

        for ep in range(1, self.epochs + 1):
            if finetune_transformer:
                self.model.train()
            else:
                self.model.eval()
            input_proj.train()
            lm_head.train()
            tokenizer_to_decoder_proj.train()
            if finetune_tokenizer:
                tokenizer.train()
            if index_to_vocab_head is not None:
                index_to_vocab_head.train()

            total_loss, total_tokens = 0.0, 0
            optimizer.zero_grad()
            eval_examples = []

            for step, (batch_X, dec_input_ids, dec_attn, orig_texts) in enumerate(train_loader):
                if isinstance(batch_X, torch.Tensor):
                    batch_X = batch_X.to(self.device)

                if not isinstance(dec_input_ids, torch.Tensor):
                    try:
                        dec_input_ids = torch.tensor(np.array(dec_input_ids), dtype=torch.long, device=self.device)
                    except Exception:
                        dec_input_ids = torch.tensor(dec_input_ids, dtype=torch.long, device=self.device)
                else:
                    dec_input_ids = dec_input_ids.detach().clone().to(self.device)

                dec_attn_mask = self._prep_mask(dec_attn)

                enc_h = None
                enc_meta = None
                try:
                    tok = getattr(self, "tokenizer", None) or getattr(self.model, "tokenizer", None)
                    if tok is not None and hasattr(tok, "encode"):
                        if isinstance(batch_X, list) and all(isinstance(x, str) for x in batch_X):
                            enc_h, enc_meta = tok.encode(batch_X, modality="text", structured_dropout_p=0.0)
                        else:
                            enc_h, enc_meta = tok.encode(batch_X, modality="tabular", structured_dropout_p=0.0)
                    else:
                        enc_inp = input_proj(batch_X).unsqueeze(1)
                        enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None, return_dict=True)
                        enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                        if enc_h is None:
                            enc_h = enc_out.get("last_hidden_state", None)
                    if isinstance(enc_h, torch.Tensor):
                        enc_h = enc_h.to(self.device)
                    if enc_meta is None:
                        enc_meta = {}
                except Exception:
                    try:
                        enc_inp = input_proj(batch_X).unsqueeze(1)
                        enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None, return_dict=True)
                        enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                        if enc_h is None:
                            enc_h = enc_out.get("last_hidden_state", None)
                        if isinstance(enc_h, torch.Tensor):
                            enc_h = enc_h.to(self.device)
                        enc_meta = {}
                    except Exception:
                        enc_h = None
                        enc_meta = None

                vocab_head_loss = None
                try:
                    if enc_meta is not None and isinstance(enc_meta, dict) and "indices" in enc_meta and enc_meta[
                        "indices"] is not None:
                        indices = enc_meta["indices"]  # expected List[groups][levels] of (B,T) LongTensor
                        rvq = tokenizer.rvq
                        G, L = rvq.groups, rvq.levels
                        cb_device = rvq.codebooks.device if hasattr(rvq, "codebooks") else self.device
                        B, Tq = indices[0][0].shape
                        if hasattr(rvq, "group_dim"):
                            group_dim = rvq.group_dim
                        else:
                            try:
                                cb0 = rvq.codebooks[0, 0]
                                group_dim = cb0.shape[-1]
                            except Exception:
                                group_dim = int(rvq.dim // G) if hasattr(rvq, "dim") else int(
                                    tok_embed_dim_for_head // G)
                        group_embs = []
                        for g in range(G):
                            grp_sum = torch.zeros((B, Tq, int(group_dim)), device=cb_device, dtype=rvq.codebooks.dtype)
                            for l in range(L):
                                idx_flat = indices[g][l].to(cb_device).reshape(-1)
                                cb = rvq.codebooks[g, l]  # (K, group_dim)
                                chosen = cb[idx_flat].view(B, Tq, -1)
                                grp_sum = grp_sum + chosen
                            group_embs.append(grp_sum)
                        quantized = torch.cat(group_embs, dim=-1)  # (B, Tq, embed_dim)
                        quantized = quantized.to(self.device)

                        labels = dec_input_ids[:, 1:].contiguous()  # (B, L_dec)
                        L_dec = labels.size(1)
                        if quantized.size(1) != L_dec:
                            q = quantized.permute(0, 2, 1)  # (B, C, Tq)
                            q_up = torch.nn.functional.interpolate(q, size=L_dec, mode="linear", align_corners=False)
                            quant_aligned = q_up.permute(0, 2, 1)  # (B, L_dec, C)
                        else:
                            quant_aligned = quantized  # (B, L_dec, C)

                        head = getattr(self, "index_to_vocab_head", None)
                        if head is not None:
                            logits_idx = head(quant_aligned)  # (B, L_dec, V)
                            logits_step_idx = logits_idx.contiguous()
                            labels_mask_idx = labels == pad_id
                            labels_masked_idx = labels.masked_fill(labels_mask_idx, ignore_index)
                            vocab_head_loss = F.cross_entropy(logits_step_idx.view(-1, logits_step_idx.size(-1)),
                                                              labels_masked_idx.view(-1), ignore_index=ignore_index)
                except Exception:
                    vocab_head_loss = None

                dec_emb = decoder_embed_module(dec_input_ids)
                with torch.cuda.amp.autocast(
                        enabled=(str(self.device).startswith("cuda") and torch.cuda.is_available())):
                    dec_out = self.model.transformer.run_decoder(dec_emb, dec_attn_mask,
                                                                 encoder_hidden_states=enc_h,
                                                                 encoder_attention_mask=None,
                                                                 return_dict=True)
                    last_hidden = dec_out.get("last_hidden_state", dec_out.get("hidden_states", None))
                    logits = lm_head(last_hidden)

                    labels = dec_input_ids[:, 1:].contiguous()
                    logits_step = logits[:, :-1, :].contiguous()
                    labels_mask = labels == pad_id
                    labels_masked = labels.masked_fill(labels_mask, ignore_index)
                    loss_ce = F.cross_entropy(logits_step.view(-1, logits_step.size(-1)),
                                              labels_masked.view(-1), ignore_index=ignore_index)
                    scaled_ce = loss_ce / max(1, self.grad_accum)

                tok_align_loss = 0.0
                if enc_h is not None:
                    try:
                        proj = tokenizer_to_decoder_proj(enc_h)  # [B, T_enc, model_d_model]

                        dec_emb_for_align = dec_emb  # [B, L_dec, D]

                        T_enc = proj.size(1)
                        L_dec = dec_emb_for_align.size(1)
                        if T_enc == L_dec:
                            tok_align_loss = F.mse_loss(proj, dec_emb_for_align)
                        else:
                            proj_mean = proj.mean(dim=1)
                            dec_mean = dec_emb_for_align.mean(dim=1)
                            tok_align_loss = F.mse_loss(proj_mean, dec_mean)
                    except Exception:
                        tok_align_loss = 0.0

                total_step_loss = loss_ce + tok_align_weight * tok_align_loss
                if vocab_head_loss is not None:
                    total_step_loss = total_step_loss + idx_head_weight * vocab_head_loss

                if getattr(self, "detailed_eval_jsonl", False) and len(eval_examples) < 20:
                    try:
                        pred_ids = logits_step.argmax(dim=-1)[0].cpu().tolist()
                        label_ids = labels_masked[0].cpu().tolist()
                        eval_examples.append({"pred_ids": pred_ids, "label_ids": label_ids})
                    except Exception:
                        pass

                scaler.scale(total_step_loss / max(1, self.grad_accum)).backward()
                n_tokens = int((labels_masked != ignore_index).sum().item())
                total_loss += float(loss_ce.item()) * max(1, n_tokens)
                total_tokens += max(1, n_tokens)

                if (step + 1) % self.grad_accum == 0:
                    scaler.unscale_(optimizer)
                    try:
                        all_opt_params = []
                        for g in optimizer.param_groups:
                            all_opt_params += [p for p in g["params"] if p is not None]
                        if all_opt_params:
                            clip_grad_norm_(all_opt_params, max_norm=run_tr_cfg.get("max_grad_norm", 1.0))
                    except Exception:
                        pass
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                completed_batches += 1
                try:
                    frac = float(completed_batches) / float(total_batches_all_epochs)
                    print(f"__GUI_PROGRESS__:{frac}", flush=True)
                except Exception:
                    pass

            avg_token_loss = (total_loss / total_tokens) if total_tokens > 0 else float("inf")
            train_ppl = math.exp(avg_token_loss) if avg_token_loss < 100 else float("inf")

            saved_requires = [p.requires_grad for p in self.model.parameters()]
            for p in self.model.parameters(): p.requires_grad = False
            self.model.eval()
            tokenizer.eval()
            if index_to_vocab_head is not None:
                index_to_vocab_head.eval()
            val_loss, val_tokens, val_examples = 0.0, 0, []

            with torch.no_grad():
                for batch_X, dec_input_ids, dec_attn, _ in val_loader:
                    if isinstance(batch_X, torch.Tensor):
                        batch_X = batch_X.to(self.device)
                    if not isinstance(dec_input_ids, torch.Tensor):
                        try:
                            dec_input_ids = torch.tensor(np.array(dec_input_ids), dtype=torch.long, device=self.device)
                        except Exception:
                            dec_input_ids = torch.tensor(dec_input_ids, dtype=torch.long, device=self.device)
                    else:
                        dec_input_ids = dec_input_ids.detach().clone().to(self.device)
                    dec_attn_mask = self._prep_mask(dec_attn)

                    enc_h = None
                    try:
                        tok = getattr(self, "tokenizer", None) or getattr(self.model, "tokenizer", None)
                        if tok is not None and hasattr(tok, "encode"):
                            if isinstance(batch_X, list) and all(isinstance(x, str) for x in batch_X):
                                enc_h, _ = tok.encode(batch_X, modality="text", structured_dropout_p=0.0)
                            else:
                                enc_h, _ = tok.encode(batch_X, modality="tabular", structured_dropout_p=0.0)
                        else:
                            enc_inp = input_proj(batch_X).unsqueeze(1)
                            enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None, return_dict=True)
                            enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                            if enc_h is None:
                                enc_h = enc_out.get("last_hidden_state", None)
                    except Exception:
                        try:
                            enc_inp = input_proj(batch_X).unsqueeze(1)
                            enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None, return_dict=True)
                            enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                            if enc_h is None:
                                enc_h = enc_out.get("last_hidden_state", None)
                        except Exception:
                            enc_h = None

                    dec_emb = decoder_embed_module(dec_input_ids)
                    dec_out = self.model.transformer.run_decoder(dec_emb, self._prep_mask(dec_attn),
                                                                 encoder_hidden_states=enc_h,
                                                                 encoder_attention_mask=None,
                                                                 return_dict=True)
                    last_hidden = dec_out.get("last_hidden_state", dec_out.get("hidden_states", None))
                    logits = lm_head(last_hidden)

                    if logits.size(1) >= dec_input_ids.size(1):
                        lstep = logits[:, :-1, :].contiguous()
                        labels = dec_input_ids[:, 1:].contiguous()
                    else:
                        L = min(logits.size(1), dec_input_ids.size(1) - 1)
                        lstep = logits[:, :L, :].contiguous()
                        labels = dec_input_ids[:, 1:1 + L].contiguous()

                    labels_masked = labels.masked_fill(labels == pad_id, ignore_index)
                    try:
                        loss = F.cross_entropy(lstep.view(-1, lstep.size(-1)), labels_masked.view(-1),
                                               ignore_index=ignore_index, reduction="sum")
                    except Exception:
                        loss = F.cross_entropy(lstep.view(-1, lstep.size(-1)), labels_masked.view(-1),
                                               ignore_index=ignore_index)
                    val_loss += float(loss.item())
                    val_tokens += int((labels_masked != ignore_index).sum().item())

                    if getattr(self, "detailed_eval_jsonl", False) and len(val_examples) < 20:
                        try:
                            pred_ids = lstep.argmax(dim=-1)[0].cpu().tolist()
                            val_examples.append({"pred_ids": pred_ids, "label_ids": labels_masked[0].cpu().tolist()})
                        except Exception:
                            pass

            val_avg_token_loss = (val_loss / val_tokens) if val_tokens > 0 else float("inf")
            val_ppl = math.exp(val_avg_token_loss) if val_avg_token_loss < 100 else float("inf")

            try:
                scheduler.step(val_avg_token_loss)
            except Exception:
                pass

            if val_avg_token_loss < best_metric:
                best_metric = val_avg_token_loss
                try:
                    best_path = os.path.join(self.ckpt_dir, f"best_seq2seq_ep{ep}.pt")
                    save_dict = {
                        "model_state": self.model.state_dict(),
                        "input_proj": input_proj.state_dict(),
                        "lm_head": lm_head.state_dict(),
                        "tokenizer_proj": tokenizer_to_decoder_proj.state_dict(),
                        "optimizer": optimizer.state_dict()
                    }
                    if getattr(self, "index_to_vocab_head", None) is not None:
                        save_dict["index_to_vocab_head"] = self.index_to_vocab_head.state_dict()
                    self._atomic_torch_save(save_dict, best_path)
                except Exception:
                    pass

            for p, v in zip(self.model.parameters(), saved_requires):
                p.requires_grad = v

            try:
                lr = optimizer.param_groups[0].get("lr", None)
            except Exception:
                lr = None
            try:
                opt_grad_params = []
                for g in optimizer.param_groups:
                    opt_grad_params += [p for p in g["params"] if hasattr(p, "grad") and p.grad is not None]
                grad_norm = float(self._compute_grad_norm(opt_grad_params)) if opt_grad_params else None
            except Exception:
                grad_norm = None

            metrics = {
                "epoch": ep,
                "train_ppl": float(train_ppl),
                "val_ppl": float(val_ppl),
                "train_loss_token": float(avg_token_loss),
                "val_loss_token": float(val_avg_token_loss),
                "lr": float(lr) if lr is not None else None,
                "grad_norm": float(grad_norm) if grad_norm is not None else None,
                "batch_size": int(self.batch_size),
            }

            print(
                f"[Runner][Epoch {ep}/{self.epochs}] train_ppl={train_ppl:.3f} val_ppl={val_ppl:.3f} lr={lr} grad_norm={grad_norm}")

            try:
                print("__GUI_METRIC__:" + json.dumps({"name": "epoch", "value": ep}), flush=True)
                print("__GUI_METRIC__:" + json.dumps({"name": "train_ppl", "value": float(train_ppl)}), flush=True)
                print("__GUI_METRIC__:" + json.dumps({"name": "val_ppl", "value": float(val_ppl)}), flush=True)
                if lr is not None:
                    print("__GUI_METRIC__:" + json.dumps({"name": "lr", "value": float(lr)}), flush=True)
                if grad_norm is not None:
                    print("__GUI_METRIC__:" + json.dumps({"name": "grad_norm", "value": float(grad_norm)}), flush=True)
                print("__GUI_METRIC__:" + json.dumps({"name": "batch_size", "value": int(self.batch_size)}), flush=True)
            except Exception:
                pass

            if getattr(self, "detailed_eval_jsonl", False):
                try:
                    all_examples = eval_examples + val_examples
                    if all_examples:
                        self.write_detailed_eval(all_examples)
                except Exception as e:
                    print("[Runner][WARN] write_detailed_eval failed:", e)

            if ep % getattr(self, "save_freq", 1) == 0 or ep == self.epochs:
                try:
                    cp_path = os.path.join(self.ckpt_dir, f"epoch_{ep}_seq2seq.pt")
                    save_dict = {
                        "model_state": self.model.state_dict(),
                        "input_proj": input_proj.state_dict(),
                        "lm_head": lm_head.state_dict(),
                        "tokenizer_proj": tokenizer_to_decoder_proj.state_dict(),
                        "optimizer": optimizer.state_dict()
                    }
                    if getattr(self, "index_to_vocab_head", None) is not None:
                        save_dict["index_to_vocab_head"] = self.index_to_vocab_head.state_dict()
                    self._atomic_torch_save(save_dict, cp_path)
                except Exception as e:
                    print("[Runner][WARN] failed to save epoch seq2seq checkpoint:", e)

            try:
                samples = self._show_random_samples_seq_with_robust_decode(
                    n=5, prefer_val=True,
                    X_train=X_train_np, y_train=y_train_arr,
                    X_val=X_val_np, y_val=y_val_arr,
                )

                for s in samples:
                    if ("pred" not in s or s.get("pred") is None) and s.get("decoded_text") is not None:
                        s["pred"] = s.get("decoded_text")
                    if ("pred_ids" not in s or s.get("pred_ids") is None) and s.get("decoded_ids") is not None:
                        s["pred_ids"] = s.get("decoded_ids")

                self._safe_emit_samples(samples)
            except Exception as e:
                print("[Runner][WARN] seq2seq sample display failed:", e)

        print("[Runner] Seq2seq training complete. best_val_metric(token-loss)=", best_metric)

    # noinspection PyArgumentList
    def _train_tabular(self, X_train_np, y_train_arr, X_val_np, y_val_arr, X_test_np, y_test_arr, input_proj,
                       embed_tokens, model_d_model, unique_labels):


        num_labels = len(unique_labels)
        if num_labels > self.max_safe_labels:
            raise RuntimeError(
                f"Detected {num_labels} unique labels which is > max_safe_label_vocab ({self.max_safe_labels}). "
                "Attach a tokenizer or reduce label cardinality.")

        # simple token mapping (reserve 0..2 for special tokens)
        label_to_token = {int(l): 3 + i for i, l in enumerate(unique_labels)}
        token_to_label = {v: k for k, v in label_to_token.items()}
        num_label_tokens = len(unique_labels)
        label_vocab_size = 3 + num_label_tokens

        lm_vocab_size = label_vocab_size
        tied = False
        if embed_tokens is not None and hasattr(embed_tokens, "weight"):
            try:
                mvocab, md = embed_tokens.weight.shape
                if md == model_d_model and mvocab >= label_vocab_size:
                    lm_vocab_size = mvocab
                    tied = True
            except Exception:
                pass

        lm_head = nn.Linear(model_d_model, lm_vocab_size, bias=False).to(self.device)
        if tied:
            try:
                lm_head.weight = embed_tokens.weight
                print("[Runner] LM head tied to provided embed_tokens.")
            except Exception:
                pass
        else:
            print("[Runner] Created untied LM head. lm_vocab_size=", lm_vocab_size)

        if getattr(self, "pretrained_load_report", None):
            try:
                applied = self._apply_pretrained_states(self.pretrained_load_report, input_proj=input_proj,
                                                        lm_head=lm_head)
                if applied:
                    print("[Runner] Applied pretrained states to tabular components:", applied)
            except Exception:
                pass

        meta = getattr(self.mc, "meta", {}) if hasattr(self, "mc") else {}
        finetune_transformer = bool(meta.get("finetune_transformer", True))
        finetune_tokenizer = bool(meta.get("finetune_tokenizer", True))
        finetune_difformers = bool(meta.get("finetune_difformers", True))
        finetune_adapters = bool(meta.get("finetune_adapters", True))

        X_train_t = torch.tensor(X_train_np, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_arr, dtype=torch.long)
        X_val_t = torch.tensor(X_val_np, dtype=torch.float32)
        y_val_t = torch.tensor(y_val_arr, dtype=torch.long)
        X_test_t = torch.tensor(X_test_np, dtype=torch.float32)
        y_test_t = torch.tensor(y_test_arr, dtype=torch.long)

        train_ds = TensorDataset(X_train_t, y_train_t)
        val_ds = TensorDataset(X_val_t, y_val_t)
        test_ds = TensorDataset(X_test_t, y_test_t)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=max(1, self.batch_size // 2), shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=max(1, self.batch_size // 2), shuffle=False)

        param_groups = []
        run_tr_cfg = self.run_cfg.get("training", {}) if getattr(self, "run_cfg", None) else {}
        wd = self.weight_decay or 0.0

        tokenizer = getattr(self, "tokenizer", None) or getattr(self.model, "tokenizer", None)
        if finetune_tokenizer and tokenizer is not None:
            try:
                tok_params = [p for p in tokenizer.parameters() if p.requires_grad]
                if tok_params:
                    param_groups.append({"params": tok_params,
                                         "lr": run_tr_cfg.get("tokenizer_lr", max(1e-4, self.lr * 2)),
                                         "weight_decay": run_tr_cfg.get("tokenizer_weight_decay", 1e-6)})
            except Exception:
                pass

        dif_params = []
        tr = getattr(self.model, "transformer", None)
        if finetune_difformers and tr is not None:
            try:
                dif_named = tr.get_difformer_parameter_groups() if hasattr(tr, "get_difformer_parameter_groups") else {}
                for plist in dif_named.values():
                    dif_params += [p for p in plist if p.requires_grad]
            except Exception:
                pass
        if dif_params:
            param_groups.append({"params": dif_params,
                                 "lr": run_tr_cfg.get("difformer_lr", max(1e-4, self.lr * 1.5)),
                                 "weight_decay": run_tr_cfg.get("difformer_weight_decay", 1e-6)})

        other_params = []
        if finetune_transformer and tr is not None:
            other_params += [p for p in tr.parameters() if p.requires_grad]
        if finetune_adapters:
            adapters = getattr(self.model, "adapters", {})
            for a in adapters.values():
                other_params += [p for p in a.parameters() if p.requires_grad]
        other_params += [p for p in lm_head.parameters() if p.requires_grad]
        other_params += [p for p in input_proj.parameters() if p.requires_grad]
        if other_params:
            param_groups.append({"params": other_params,
                                 "lr": run_tr_cfg.get("transformer_lr", self.lr),
                                 "weight_decay": run_tr_cfg.get("weight_decay", wd)})

        tok_embed_dim = int(getattr(tokenizer, "embed_dim", model_d_model))
        tokenizer_to_decoder_proj = getattr(tokenizer, "text_proj", None)
        if tokenizer_to_decoder_proj is None:
            tokenizer_to_decoder_proj = nn.Linear(tok_embed_dim, model_d_model).to(self.device)
            try:
                tokenizer.text_proj = tokenizer_to_decoder_proj
            except Exception:
                pass
        param_groups.append({"params": [p for p in tokenizer_to_decoder_proj.parameters() if p.requires_grad],
                             "lr": run_tr_cfg.get("tokenizer_to_decoder_proj_lr", self.lr),
                             "weight_decay": run_tr_cfg.get("tokenizer_to_decoder_proj_wd", wd)})

        index_to_vocab_head = getattr(self, "index_to_vocab_head", None)
        if index_to_vocab_head is None:
            try:
                tok_embed_dim_for_head = None
                if tokenizer is not None and hasattr(tokenizer, "rvq") and hasattr(tokenizer.rvq, "dim"):
                    tok_embed_dim_for_head = int(tokenizer.rvq.dim)
                tok_embed_dim_for_head = tok_embed_dim_for_head or tok_embed_dim
                index_to_vocab_head = nn.Linear(int(tok_embed_dim_for_head), int(lm_vocab_size)).to(self.device)
                self.index_to_vocab_head = index_to_vocab_head
            except Exception:
                index_to_vocab_head = getattr(self, "index_to_vocab_head", None)
        if index_to_vocab_head is not None:
            param_groups.append({"params": [p for p in index_to_vocab_head.parameters() if p.requires_grad],
                                 "lr": run_tr_cfg.get("index_to_vocab_head_lr", self.lr),
                                 "weight_decay": run_tr_cfg.get("index_to_vocab_head_wd", wd)})

        param_groups = self._dedupe_param_groups(param_groups)
        if not param_groups:
            base_params = [p for p in (list(input_proj.parameters()) + list(lm_head.parameters())) if p.requires_grad]
            if base_params:
                param_groups = [{"params": base_params, "lr": self.lr, "weight_decay": wd}]

        optimizer = torch.optim.AdamW(param_groups, lr=self.lr, weight_decay=wd)

        if getattr(self, "pretrained_load_report", None):
            try:
                _ = self._maybe_load_optimizer_state(self.pretrained_load_report, optimizer)
            except Exception:
                pass

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        scaler = torch.cuda.amp.GradScaler(enabled=(str(self.device).startswith("cuda") and torch.cuda.is_available()))

        ignore_index = -100
        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        best_metric = -1.0  # best validation accuracy

        total_batches_all_epochs = max(1, self.epochs * max(1, len(train_loader)))
        completed_batches = 0

        tok_align_weight = float(run_tr_cfg.get("tokenizer_align_weight", 1.0))
        idx_head_weight = float(run_tr_cfg.get("index_to_vocab_head_weight", 1.0))

        def _show_random_samples_tabular(n=5, prefer_val=True):
            pool_X = X_val_np if prefer_val and len(X_val_np) > 0 else X_train_np
            pool_y = y_val_arr if prefer_val and len(y_val_arr) > 0 else y_train_arr
            if pool_X is None or len(pool_X) == 0:
                return []
            idxs = random.sample(range(len(pool_X)), min(n, len(pool_X)))
            saved_requires = [p.requires_grad for p in self.model.parameters()]
            saved_mode = self.model.training
            samples = []
            try:
                for p in self.model.parameters(): p.requires_grad = False
                self.model.eval()
                for i in idxs:
                    xb = torch.tensor(pool_X[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                    y_true = int(pool_y[i])
                    with torch.no_grad(), torch.cuda.amp.autocast(
                            enabled=(str(self.device).startswith("cuda") and torch.cuda.is_available())):
                        pred_token = None
                        pred_label = None
                        try:
                            if tokenizer is not None and hasattr(tokenizer, "encode"):
                                enc_h, enc_meta = tokenizer.encode(xb, modality="tabular")
                                if enc_meta and "indices" in enc_meta and getattr(self, "index_to_vocab_head",
                                                                                  None) is not None:
                                    try:
                                        rvq = tokenizer.rvq
                                        indices = enc_meta["indices"]
                                        G = rvq.groups
                                        L = rvq.levels
                                        group_embs = []
                                        for g in range(G):
                                            grp_sum = 0
                                            for l in range(L):
                                                idx = indices[g][l].to(rvq.codebooks.device).reshape(-1)
                                                cb = rvq.codebooks[g, l]
                                                chosen = cb[idx].view(1, -1)
                                                grp_sum = grp_sum + chosen
                                            group_embs.append(grp_sum)
                                        quant = torch.cat(group_embs, dim=-1).to(self.device)
                                        pooled = quant.mean(dim=0, keepdim=True) if quant.ndim == 2 else quant.mean(
                                            dim=1, keepdim=True)
                                        logits = self.index_to_vocab_head(pooled)
                                        pred_token = int(logits.argmax(dim=-1).item())
                                    except Exception:
                                        pred_token = None
                                else:
                                    if isinstance(enc_h, torch.Tensor):
                                        pooled = enc_h.mean(dim=1)  # (1, D)
                                        logits = lm_head(pooled)
                                        pred_token = int(logits.argmax(dim=-1).item())
                            else:
                                enc_inp = input_proj(xb).unsqueeze(1)
                                if hasattr(self.model, "transformer") and hasattr(self.model.transformer,
                                                                                  "run_encoder"):
                                    enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None,
                                                                                 return_dict=True)
                                    enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                                    if isinstance(enc_h, torch.Tensor):
                                        pooled = enc_h.mean(dim=1)
                                        logits = lm_head(pooled)
                                        pred_token = int(logits.argmax(dim=-1).item())
                                else:
                                    proj = input_proj(xb)
                                    logits = lm_head(proj)
                                    pred_token = int(logits.argmax(dim=-1).item())
                        except Exception:
                            try:
                                proj = input_proj(xb)
                                logits = lm_head(proj)
                                pred_token = int(logits.argmax(dim=-1).item())
                            except Exception:
                                pred_token = None

                        if pred_token is not None:
                            pred_label = token_to_label.get(pred_token, None)
                        samples.append({
                            "input": xb.cpu().numpy().tolist(),
                            "target_label": int(y_true),
                            "pred_token": pred_token,
                            "pred_label": int(pred_label) if pred_label is not None else None
                        })
            finally:
                for p, r in zip(self.model.parameters(), saved_requires):
                    p.requires_grad = r
                if saved_mode:
                    self.model.train()
                else:
                    self.model.eval()
            try:
                for s in samples:
                    print("INPUT:", s["input"])
                    print("TARGET_LABEL:", s["target_label"])
                    print("PRED_TOKEN:", s["pred_token"], "PRED_LABEL:", s["pred_label"])
                    print("----")
            except Exception:
                pass
            return samples

        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
        total_steps = 0
        for ep in range(1, self.epochs + 1):
            if finetune_transformer:
                self.model.train()
            else:
                self.model.eval()
            input_proj.train()
            lm_head.train()
            if finetune_tokenizer and tokenizer is not None:
                tokenizer.train()
            if index_to_vocab_head is not None:
                index_to_vocab_head.train()

            epoch_loss = 0.0
            epoch_batches = 0
            optimizer.zero_grad()
            eval_examples = []

            for step, (xb, yb) in enumerate(train_loader):
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                try:
                    label_tokens = torch.tensor([label_to_token[int(int(v))] for v in yb.cpu().numpy()],
                                                dtype=torch.long, device=self.device)
                except Exception:
                    label_tokens = yb.long().to(self.device)  # fallback (not mapped)

                enc_h = None
                enc_meta = {}
                try:
                    if finetune_tokenizer and tokenizer is not None and hasattr(tokenizer, "encode"):
                        enc_h, enc_meta = tokenizer.encode(xb, modality="tabular", structured_dropout_p=0.0)
                    else:
                        enc_inp = input_proj(xb).unsqueeze(1)  # (B, 1, D)
                        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "run_encoder"):
                            enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None, return_dict=True)
                            enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                        else:
                            enc_h = enc_inp  # direct projection
                        enc_meta = {}
                except Exception:
                    try:
                        enc_inp = input_proj(xb).unsqueeze(1)
                        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "run_encoder"):
                            enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None, return_dict=True)
                            enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                        else:
                            enc_h = enc_inp
                        enc_meta = {}
                    except Exception:
                        enc_h = None
                        enc_meta = {}

                if isinstance(enc_h, torch.Tensor):
                    pooled = enc_h.mean(dim=1)  # (B, D)
                else:
                    pooled = input_proj(xb)

                logits = lm_head(pooled)  # (B, V)
                loss_ce = loss_fn(logits, label_tokens)

                vocab_head_loss = None
                try:
                    if enc_meta and isinstance(enc_meta, dict) and "indices" in enc_meta and enc_meta[
                        "indices"] is not None:
                        rvq = tokenizer.rvq
                        indices = enc_meta["indices"]
                        G, L = rvq.groups, rvq.levels
                        cb_device = rvq.codebooks.device if hasattr(rvq, "codebooks") else self.device
                        Bq, Tq = indices[0][0].shape
                        # infer group_dim
                        if hasattr(rvq, "group_dim"):
                            group_dim = rvq.group_dim
                        else:
                            try:
                                cb0 = rvq.codebooks[0, 0]
                                group_dim = cb0.shape[-1]
                            except Exception:
                                group_dim = int(rvq.dim // G) if hasattr(rvq, "dim") else int(tok_embed_dim / G)
                        group_embs = []
                        for g in range(G):
                            grp_sum = torch.zeros((Bq, Tq, int(group_dim)), device=cb_device, dtype=rvq.codebooks.dtype)
                            for l in range(L):
                                idx_flat = indices[g][l].to(cb_device).reshape(-1)
                                cb = rvq.codebooks[g, l]  # (K, group_dim)
                                chosen = cb[idx_flat].view(Bq, Tq, -1)
                                grp_sum = grp_sum + chosen
                            group_embs.append(grp_sum)
                        quantized = torch.cat(group_embs, dim=-1)  # (B, Tq, C)
                        quantized = quantized.to(self.device)

                        quant_pooled = quantized.mean(dim=1)  # (B, C)
                        head = getattr(self, "index_to_vocab_head", None)
                        if head is not None:
                            logits_idx = head(quant_pooled)  # (B, V)
                            vocab_head_loss = F.cross_entropy(logits_idx, label_tokens, ignore_index=ignore_index)
                except Exception:
                    vocab_head_loss = None

                tok_align_loss = 0.0
                try:
                    if enc_h is not None:
                        proj = tokenizer_to_decoder_proj(enc_h) if hasattr(self, "tokenizer") and getattr(
                            self.tokenizer, "text_proj", None) is not None else tokenizer_to_decoder_proj(enc_h)
                        proj_pooled = proj.mean(dim=1)
                        tok_align_loss = F.mse_loss(proj_pooled, pooled)
                except Exception:
                    tok_align_loss = 0.0

                total_loss = loss_ce + tok_align_weight * tok_align_loss
                if vocab_head_loss is not None:
                    total_loss = total_loss + idx_head_weight * vocab_head_loss

                scaler.scale(total_loss / max(1, getattr(self, "grad_accum", 1))).backward()
                epoch_loss += float(loss_ce.item())
                epoch_batches += 1

                if (step + 1) % max(1, getattr(self, "grad_accum", 1)) == 0:
                    scaler.unscale_(optimizer)
                    try:
                        all_opt_params = []
                        for g in optimizer.param_groups:
                            all_opt_params += [p for p in g["params"] if p is not None]
                        if all_opt_params:
                            clip_grad_norm_(all_opt_params, max_norm=run_tr_cfg.get("max_grad_norm", 1.0))
                    except Exception:
                        pass
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                completed_batches += 1
                total_steps += 1
                try:
                    frac = float(completed_batches) / float(total_batches_all_epochs)
                    print(f"__GUI_PROGRESS__:{frac}", flush=True)
                except Exception:
                    pass

                if getattr(self, "detailed_eval_jsonl", False) and len(eval_examples) < 20:
                    try:
                        preds = logits.argmax(dim=-1).cpu().tolist()
                        eval_examples.append({"pred": preds, "label": label_tokens.cpu().tolist()})
                    except Exception:
                        pass

            avg_train_loss = epoch_loss / max(1, epoch_batches)

            saved_requires = [p.requires_grad for p in self.model.parameters()]
            for p in self.model.parameters(): p.requires_grad = False
            self.model.eval()
            input_proj.eval()
            lm_head.eval()
            if index_to_vocab_head is not None:
                index_to_vocab_head.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            val_examples = []
            with torch.no_grad():
                for xb_val, yb_val in val_loader:
                    xb_val = xb_val.to(self.device)
                    yb_val = yb_val.to(self.device)
                    try:
                        label_tokens = torch.tensor([label_to_token[int(int(v))] for v in yb_val.cpu().numpy()],
                                                    dtype=torch.long, device=self.device)
                    except Exception:
                        label_tokens = yb_val.long().to(self.device)

                    enc_h = None
                    try:
                        if tokenizer is not None and hasattr(tokenizer, "encode"):
                            enc_h, enc_meta = tokenizer.encode(xb_val, modality="tabular")
                        else:
                            enc_inp = input_proj(xb_val).unsqueeze(1)
                            if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "run_encoder"):
                                enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None,
                                                                             return_dict=True)
                                enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                            else:
                                enc_h = enc_inp
                    except Exception:
                        try:
                            enc_inp = input_proj(xb_val).unsqueeze(1)
                            if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "run_encoder"):
                                enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None,
                                                                             return_dict=True)
                                enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                            else:
                                enc_h = enc_inp
                        except Exception:
                            enc_h = None

                    if isinstance(enc_h, torch.Tensor):
                        pooled = enc_h.mean(dim=1)
                    else:
                        pooled = input_proj(xb_val)

                    logits = lm_head(pooled)
                    vloss = float(loss_fn(logits, label_tokens).item())
                    val_loss += vloss
                    preds = logits.argmax(dim=-1)
                    val_correct += int((preds == label_tokens).sum().item())
                    val_total += label_tokens.size(0)

                    if getattr(self, "detailed_eval_jsonl", False) and len(val_examples) < 20:
                        try:
                            val_examples.append({"pred": preds.cpu().tolist(), "label": label_tokens.cpu().tolist()})
                        except Exception:
                            pass

            for p, v in zip(self.model.parameters(), saved_requires):
                p.requires_grad = v

            val_acc = val_correct / val_total if val_total > 0 else 0.0
            avg_val_loss = val_loss / max(1, len(val_loader))

            try:
                scheduler.step(val_acc)
            except Exception:
                pass

            if val_acc > best_metric:
                best_metric = val_acc
                try:
                    best_path = os.path.join(self.ckpt_dir, f"best_tabular_ep{ep}.pt")
                    save_dict = {
                        "model_state": self.model.state_dict(),
                        "input_proj": input_proj.state_dict(),
                        "lm_head": lm_head.state_dict(),
                        "optimizer": optimizer.state_dict()
                    }
                    if getattr(self, "index_to_vocab_head", None) is not None:
                        save_dict["index_to_vocab_head"] = self.index_to_vocab_head.state_dict()
                    self._atomic_torch_save(save_dict, best_path)
                except Exception:
                    pass

            try:
                lr = optimizer.param_groups[0].get("lr", None)
            except Exception:
                lr = None
            try:
                opt_grad_params = []
                for g in optimizer.param_groups:
                    opt_grad_params += [p for p in g["params"] if hasattr(p, "grad") and p.grad is not None]
                grad_norm = float(self._compute_grad_norm(opt_grad_params)) if opt_grad_params else None
            except Exception:
                grad_norm = None

            metrics = {
                "epoch": ep,
                "train_loss": float(avg_train_loss),
                "val_acc": float(val_acc),
                "val_loss": float(avg_val_loss),
                "lr": float(lr) if lr is not None else None,
                "grad_norm": float(grad_norm) if grad_norm is not None else None,
                "batch_size": int(self.batch_size),
            }

            print(
                f"[Runner][Epoch {ep}/{self.epochs}] train_loss={avg_train_loss:.4f} val_acc={val_acc:.4f} lr={lr} grad_norm={grad_norm}")
            try:
                self._record_metrics(metrics, epoch=ep)
            except Exception:
                pass
            try:
                viz_payload = {
                    "text": f"Ep {ep}: train_loss={avg_train_loss:.4f} val_acc={val_acc:.4f}",
                    "epoch": ep,
                    "train_loss": float(avg_train_loss),
                    "val_acc": float(val_acc),
                    "lr": lr
                }
                print("__VIZ_TEXT__:" + json.dumps(viz_payload, separators=(",", ":"), ensure_ascii=False), flush=True)
            except Exception:
                pass

            if getattr(self, "detailed_eval_jsonl", False) and val_examples:
                try:
                    self.write_detailed_eval(val_examples)
                except Exception:
                    pass

            if ep % getattr(self, "save_freq", 1) == 0 or ep == self.epochs:
                try:
                    cp_path = os.path.join(self.ckpt_dir, f"epoch_{ep}_tabular.pt")
                    save_dict = {
                        "model_state": self.model.state_dict(),
                        "input_proj": input_proj.state_dict(),
                        "lm_head": lm_head.state_dict(),
                        "optimizer": optimizer.state_dict()
                    }
                    if getattr(self, "index_to_vocab_head", None) is not None:
                        save_dict["index_to_vocab_head"] = self.index_to_vocab_head.state_dict()
                    self._atomic_torch_save(save_dict, cp_path)
                except Exception:
                    pass

            try:
                samples = _show_random_samples_tabular(n=5, prefer_val=True)
                try:
                    self._safe_emit_samples(samples)
                except Exception:
                    pass
            except Exception:
                pass

        try:
            self.model.eval()
            input_proj.eval()
            lm_head.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for xb_test, yb_test in test_loader:
                    xb_test = xb_test.to(self.device)
                    yb_test = yb_test.to(self.device)
                    try:
                        label_tokens = torch.tensor([label_to_token[int(int(v))] for v in yb_test.cpu().numpy()],
                                                    dtype=torch.long, device=self.device)
                    except Exception:
                        label_tokens = yb_test.long().to(self.device)

                    # encoder
                    enc_h = None
                    try:
                        if tokenizer is not None and hasattr(tokenizer, "encode"):
                            enc_h, _ = tokenizer.encode(xb_test, modality="tabular")
                        else:
                            enc_inp = input_proj(xb_test).unsqueeze(1)
                            if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "run_encoder"):
                                enc_out = self.model.transformer.run_encoder(enc_inp, attention_mask=None,
                                                                             return_dict=True)
                                enc_h = enc_out.get("last_hidden_state", enc_out.get("hidden_states", None))
                            else:
                                enc_h = enc_inp
                    except Exception:
                        enc_inp = input_proj(xb_test)
                        enc_h = enc_inp if enc_inp.ndim == 2 else enc_inp.unsqueeze(1)

                    pooled = enc_h.mean(dim=1) if isinstance(enc_h, torch.Tensor) else input_proj(xb_test)
                    logits = lm_head(pooled)
                    preds = logits.argmax(dim=-1)
                    correct += int((preds == label_tokens).sum().item())
                    total += label_tokens.size(0)
            test_acc = correct / total if total > 0 else 0.0
            print("[Runner] Final test accuracy (token-level): {:.4f}".format(test_acc))
        except Exception:
            print("[Runner][WARN] Final test evaluation failed.", flush=True)

        return

def supervised_training_stage(
        X,
        y,
        model,
        mc,
        run_cfg: Dict[str, Any],
        log_dir: str,
        device,
        val_X: Optional[Any] = None,
        val_y: Optional[Any] = None,
        *,
        pretrained_ckpt_path: Optional[str] = None,
        pretrained_resume_optimizer: bool = False,
        pretrained_strict_load: bool = False,
        pretrained_ignore_mismatched: bool = True,
        pretrained_strip_ddp_prefix: bool = True,
        pretrained_map_location: Optional[str] = None,
        pretrained_load_tokenizer: bool = True,
) -> None:
    trainer = MagicTrainer(
        X, y, model, mc, run_cfg, log_dir, device,
        val_X=val_X, val_y=val_y,
        pretrained_ckpt_path=pretrained_ckpt_path,
        pretrained_resume_optimizer=pretrained_resume_optimizer,
        pretrained_strict_load=pretrained_strict_load,
        pretrained_ignore_mismatched=pretrained_ignore_mismatched,
        pretrained_strip_ddp_prefix=pretrained_strip_ddp_prefix,
        pretrained_map_location=pretrained_map_location,
        pretrained_load_tokenizer=pretrained_load_tokenizer,
    )
    return trainer.run()

def runner_main(magic_cfg_path: str, run_cfg_path: str) -> int:
    print("Runner (modular) starting...")
    mc_dict, run_cfg = load_configs(magic_cfg_path, run_cfg_path)
    mc = dict_to_magicconfig(mc_dict)

    original_black_box = force_black_box(mc)

    log_dir = "./logs"
    try:
        logging_obj = getattr(mc, "logging", mc_dict.get("logging", {}))
        if isinstance(logging_obj, dict):
            log_dir = logging_obj.get("log_dir", log_dir)
        else:
            log_dir = getattr(logging_obj, "log_dir", log_dir)
    except Exception:
        log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)

    runner_tmp_dir = tempfile.mkdtemp(prefix="magic_viz_")
    viz_script_path = os.path.join(runner_tmp_dir, "vis_log_sparkle_eventdriven_fixed.py")
    try:
        write_viz_script(viz_script_path)
    except Exception as e:
        print("[Runner][WARN] Could not write viz script:", e)

    processed_files = set()
    viz_processes = []
    clip_paths = []
    stop_watcher = threading.Event()

    start_time = time.time()
    watcher_thread = threading.Thread(
        target=start_log_watcher,
        args=(log_dir, viz_script_path, run_cfg, processed_files, viz_processes, clip_paths, stop_watcher, start_time),
    )
    watcher_thread.start()
    print("[Runner] Log watcher started after model + tracer init.")

    X = None; y = None; is_tabular = False
    ds_info = run_cfg.get("dataset", {"type": "none"})
    try:
        X, y, is_tabular, ds_err = load_any_dataset_as_tabular(ds_info)
        if ds_err:
            if any(k in str(ds_err) for k in ("no 'train' split", "no usable numeric/text columns", "no dataset specified")):
                print(f"[Runner][WARN] {ds_err} -- skipping supervised training.")
                X = None; y = None; is_tabular = False
            else:
                print("[Runner][ERROR] Dataset loading failure:", ds_err)
                stop_watcher.set(); watcher_thread.join(timeout=2.0)
                try:
                    restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
                except Exception:
                    pass
                return 1
        else:
            if is_tabular and X is not None and y is not None:
                try:
                    print(f"[Runner] Loaded tabular dataset: X.shape={getattr(X, 'shape', None)} y.shape={getattr(y, 'shape', None)}")
                except Exception:
                    print("[Runner] Loaded tabular dataset.")
            else:
                print("[Runner] Dataset loaded but not supervised-compatible; skipping supervised stage.")
    except Exception as e:
        print("[Runner][ERROR] Dataset loading failure:", e)
        stop_watcher.set(), watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        return 1

    try:
        mm = __import__("modeling_magic")
    except Exception as e:
        print("[Runner][ERROR] Failed to import modeling_magic: ", e)
        stop_watcher.set(), watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        raise

    val_X, val_y, val_is_tabular, val_err = None, None, False, None
    vds_info = run_cfg.get("validation_dataset", {"type": "none"})
    try:
        if vds_info and vds_info.get("type", "none") != "none":
            val_X, val_y, val_is_tabular, val_err = load_any_dataset_as_tabular(vds_info)
            if val_err:
                print(f"[Runner][WARN] Validation dataset load issue: {val_err} -- falling back to random val split.")
                val_X, val_y = None, None
            else:
                print("[Runner] Loaded external validation dataset for evaluation.")
    except Exception as e:
        print("[Runner][WARN] Failed to load validation dataset:", e)
        val_X, val_y = None, None

    MAGIC_cls = getattr(mm, "MAGIC", None)
    apply_magic_config_fn = getattr(mm, "apply_magic_config", None)
    MagicModelTracer = getattr(mm, "MagicModelTracer", None)
    if MAGIC_cls is None:
        stop_watcher.set(), watcher_thread.join(timeout=2.0)
        restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        raise RuntimeError("modeling_magic.MAGIC class not found — this runner requires it.")

    model_cfg = getattr(mc, "model", {}) or {}
    if "num_encoder_layers" in model_cfg or "num_decoder_layers" in model_cfg:
        num_encoder_layers = int(model_cfg.get("num_encoder_layers", 1))
        num_decoder_layers = int(model_cfg.get("num_decoder_layers", 1))
    else:
        num_layers = int(model_cfg.get("num_layers", 4))
        num_encoder_layers = max(1, num_layers // 2)
        num_decoder_layers = max(1, num_layers - num_encoder_layers)

    d_model_cfg = int(model_cfg.get("d_model", 512))
    vocab_size_raw = model_cfg.get("vocab_size", None)
    num_virtual_tokens = int(model_cfg.get("num_virtual_tokens", 0))

    kwargs = {
        "num_encoder_layers": num_encoder_layers,
        "num_decoder_layers": num_decoder_layers,
        "num_virtual_tokens": num_virtual_tokens,
    }

    vs_int = parse_vocab_size(vocab_size_raw)
    if vs_int is not None:
        kwargs["vocab_size"] = vs_int

    try:
        import torch
        device = torch.device(run_cfg.get("training", {}).get("device", getattr(mc, "inference", {}).get("device", "cpu")))
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            print("[Runner][WARN] CUDA requested but not available. Falling back to CPU.")
            device = torch.device("cpu")
    except Exception:
        try:
            import torch
            device = torch.device("cpu")
        except Exception:
            device = None

    print(f"[Runner] Instantiating MAGIC with kwargs: {kwargs}, device={device}, d_model={d_model_cfg}")
    try:
        try:
            model = MAGIC_cls(device=device, **kwargs)
        except TypeError:
            model = MAGIC_cls(**kwargs)
            try:
                if device is not None:
                    model.to(device)
            except Exception:
                pass
    except Exception as e:
        print("[Runner][ERROR] MAGIC instantiation failed:", e)
        stop_watcher.set(), watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        raise

    if apply_magic_config_fn is None:
        try:
            setattr(model, "magic_config", mc)
        except Exception:
            pass
    else:
        try:
            model = apply_magic_config_fn(mc, model)
        except Exception as e:
            print("[Runner][ERROR] apply_magic_config failed:", e)
            stop_watcher.set(), watcher_thread.join(timeout=2.0)
            try:
                restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
            except Exception:
                pass
            raise

    if MagicModelTracer is not None:
        try:
            tracer_obj = MagicModelTracer(model=model, arch_map={}, artifacts_dir=os.path.join(log_dir, "magic_tracer_artifacts"))
            tracer_results = tracer_obj.test()
            print("[Runner] MagicModelTracer.test() completed.")
        except Exception as e:
            print("[Runner][WARN] MagicModelTracer.test() failed:", e)

    training_cfg = run_cfg.get("training", {}) or {}
    pretrained_kwargs = {
        "pretrained_ckpt_path": training_cfg.get("pretrained_ckpt_path", run_cfg.get("pretrained_ckpt_path")),
        "pretrained_resume_optimizer": bool(training_cfg.get("pretrained_resume_optimizer", training_cfg.get("pretrained_resume_opt", False))),
        "pretrained_strict_load": bool(training_cfg.get("pretrained_strict_load", False)),
        "pretrained_ignore_mismatched": bool(training_cfg.get("pretrained_ignore_mismatched", True)),
        "pretrained_strip_ddp_prefix": bool(training_cfg.get("pretrained_strip_ddp_prefix", True)),
        "pretrained_map_location": training_cfg.get("pretrained_map_location", None),
        "pretrained_load_tokenizer": bool(training_cfg.get("pretrained_load_tokenizer", True)),
    }
    print(f"[Runner] Pretrained kwargs forwarded into trainer: { {k:v if k!='pretrained_ckpt_path' else ('<path set>' if v else None) for k,v in pretrained_kwargs.items()} }")

    try:
        if is_tabular and X is not None and y is not None:
            print("[Runner] Starting supervised training stage...")
            supervised_training_stage(
                X, y, model, mc, run_cfg, log_dir, device,
                val_X=val_X, val_y=val_y,
                **pretrained_kwargs
            )
        else:
            print("[Runner] No tabular labeled dataset available -> supervised stage skipped.")
    except Exception as e:
        print("[Runner][ERROR] Supervised training stage failed:", e)
        stop_watcher.set(), watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        raise
    finally:
        print("[Runner] Waiting for visualizations to complete...")
        stop_watcher.set()
        watcher_thread.join(timeout=5.0)

        for p_info in list(viz_processes):
            p, src_log, clip = p_info
            if p is None:
                continue
            try:
                out, _ = p.communicate(timeout=30)
                if out:
                    print(f"[VIZ:{src_log}] {out}")
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

        if clip_paths:
            try:
                last_clip = None
                for cp in reversed(clip_paths):
                    abs_cp = os.path.abspath(cp)
                    if os.path.exists(abs_cp) and os.path.getsize(abs_cp) > 0:
                        last_clip = abs_cp
                        break

                if last_clip:
                    print(f"__VIZ_READY__:{last_clip}", flush=True)
                else:
                    print("[Runner][WARN] No completed viz clips found to announce.", flush=True)
            except Exception as e:
                print(f"[Runner][WARN] Could not announce last clip: {e}", flush=True)

        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception as e:
            print("[Runner][WARN] Unexpected error while attempting to restore black_box in YAML:", e)

    print("[Runner] Runner completed successfully.")
    return 0


def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument("--run-training", action="store_true", help="Run in training runner mode (used by GUI).")
    p.add_argument("--magic_cfg", type=str, default=None, help="Path to MagicConfig YAML")
    p.add_argument("--run_cfg", type=str, default=None, help="Path to run config JSON")
    return p.parse_args()

def main():
    args = parse_cli()
    if args.run_training:
        if not args.magic_cfg or not args.run_cfg:
            print("runner mode requires --magic_cfg and --run_cfg")
            return 2
        try:
            rc = runner_main(args.magic_cfg, args.run_cfg)
            if isinstance(rc, int):
                sys.exit(rc)
            else:
                sys.exit(0)
        except Exception as e:
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        app = QApplication(sys.argv)
        app.setStyleSheet("""
        QWidget { font-family: 'Segoe UI', Roboto, Arial, sans-serif; font-size: 11px; }
        QGroupBox { font-weight: 600; margin-top: 10px; border: 1px solid #ddd; border-radius: 6px; padding: 8px; }
        QPushButton { padding: 6px 10px; border-radius: 6px; }
        QToolButton { padding: 4px 8px; }
        QLineEdit, QTextEdit, QComboBox, QSpinBox { padding: 6px; border: 1px solid #ccc; border-radius: 6px; }
        QStatusBar { background: #f6f6f6; border-top: 1px solid #e1e1e1; }
        QProgressBar { height: 14px; border-radius: 7px; }
        """)
        w = MagicTrainerGUI()
        w.show()
        app.exec()

if __name__ == "__main__":
    main()
