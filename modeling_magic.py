'''
Modeling MAGIC - Memory Augmented Generally Intelligent Cognition, By: Chance Brownfield
'''
from __future__ import annotations
import math
import unicodedata
import re
import json
import heapq
import random
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Iterable, Optional
import warnings
from typing import Optional, Tuple, List, Sequence, Dict, Any, Callable, cast, Union
from types import SimpleNamespace
import numpy as np
import chromadb
from chromadb.config import Settings
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import torch.nn.utils.prune as prune
from dataclasses import dataclass, field
import os
import re
import uuid
import logging
import logging.handlers
import copy
import threading
import queue
import hashlib
import functools
import traceback
import inspect
from datetime import datetime, timezone
from contextvars import ContextVar
import geocoder
from chromadb.config import Settings
import tkinter as tk
from tkinter import simpledialog, messagebox
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import json
import yaml
import subprocess
import importlib.util
from transformers import AutoModel, AutoTokenizer, pipeline, AutoModelForSeq2SeqLM
import pyautogui
import keyboard
import mouse
import ctypes
import psutil
import win32gui
import pygetwindow as gw
from pywinauto import application
import time
import concurrent.futures
from multiprocessing import freeze_support, Pipe, Process
import multiprocessing as mp
import scrapy
from lxml import html as lxml_html
from goose3 import Goose
from boilerpy3 import extractors
from inscriptis import get_text as inscriptis_text
import trafilatura
import tempfile
import fitz
from playwright.sync_api import sync_playwright
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote, urlparse, parse_qs, unquote
import nltk
from nltk.data import find
from sentence_transformers import SentenceTransformer, util
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
import spacy
from spacy.util import is_package
from readability import Document
from newspaper import Article
from scrapy.linkextractors import LinkExtractor
from nltk.tokenize import sent_tokenize
from scrapy.crawler import CrawlerProcess
from scrapy.utils.project import get_project_settings
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
import sys
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM, AutoModelForQuestionAnswering,
    AutoModelForCausalLM, AutoModelForTokenClassification
)
import timm

from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
try:
    import faiss
    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False
try:
    from opentelemetry import trace as otel_trace
    OTEL_AVAILABLE = True
except Exception:
    otel_trace = None
    OTEL_AVAILABLE = False
try:
    import jsonschema
    JSONSCHEMA_AVAILABLE = True
except Exception:
    jsonschema = None
    JSONSCHEMA_AVAILABLE = False
if sys.platform.startswith("win"):
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from twisted.internet import asyncioreactor
from twisted.python.failure import Failure
try:
    asyncioreactor.install()
except Exception:
    pass
_HAS_TRITON = False
Cache = Any
TransformersKwargs = Dict[str, Any]
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False
SUMMARIZER_PATH = "models/distilbart-cnn-12-6"
NLTK_DATA_PATH = "models/nltk"
os.makedirs(NLTK_DATA_PATH, exist_ok=True)
nltk.data.path.insert(0, NLTK_DATA_PATH)
try:
    find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", download_dir=NLTK_DATA_PATH)
if os.path.exists(SUMMARIZER_PATH):
    summarizer_tokenizer = AutoTokenizer.from_pretrained(SUMMARIZER_PATH)
else:
    summarizer_tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    summarizer_tokenizer.save_pretrained(SUMMARIZER_PATH)
TOKENIZER = summarizer_tokenizer
SPACY_MODEL_PATH = "NLP/spacy/en_core_web_sm"
SPACY_MODEL_NAME = "en_core_web_sm"
_EPS = 1e-300
try:
    if os.path.exists(SPACY_MODEL_PATH):
        NLP = spacy.load(SPACY_MODEL_PATH)
    elif is_package(SPACY_MODEL_NAME):
        NLP = spacy.load(SPACY_MODEL_NAME)
    else:
        from spacy.cli import download
        download(SPACY_MODEL_NAME)
        NLP = spacy.load(SPACY_MODEL_NAME)
except Exception as e:
    raise RuntimeError(f"Failed to load spaCy model: {e}")
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BACKBONE_MODEL = 'resnetv2_50'
PATCH_SIZE = 96
MAX_PATCHES = 300
NETVLAD_CLUSTERS = 64
N_MELS = 128
SPEC_T_GLOB = 32
SPEC_T_LOCAL = 64
SPEC_T_HAND = 32


OPEN_WINDOW: bool = False
def enable_open_window():
    global OPEN_WINDOW
    OPEN_WINDOW = True
def disable_open_window():
    global OPEN_WINDOW
    OPEN_WINDOW = False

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

def load_magic_config(path: str) -> MagicConfig:
    if not os.path.exists(path):
        raise FileNotFoundError(f"MagicConfig file not found: {path}")
    with open(path, "rt", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg = MagicConfig(
        black_box = bool(data.get("black_box", False)),
        model = data.get("model", {}),
        max_total_params = data.get("max_total_params"),
        inference_param_budget = data.get("inference_param_budget"),
        per_weight_max_params = data.get("per_weight_max_params", {}) or {},
        enforce_prune = bool(data.get("enforce_prune", False)),
        prune_method = data.get("prune_method", "l1"),
        inference = data.get("inference", {}),
        logging = data.get("logging", {}),
        meta = data.get("meta", {}),
    )
    return cfg

def model_total_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def _match_modules_by_pattern(model: torch.nn.Module, pattern: str):
    regex = "^" + re.escape(pattern).replace("\\*", ".*") + "$"
    pat = re.compile(regex)
    results = []
    for name, module in model.named_modules():
        if pat.match(name):
            results.append((name, module))
    return results

def prune_model_to_budget(model: torch.nn.Module, budget: int, method: str = "l1"):
    total = model_total_params(model)
    if total <= budget:
        return 0

    prune_targets = []
    for name, param in model.named_parameters():
        if param.requires_grad and param.ndim >= 1:

            prune_targets.append((name, param))

    frac = max(0.0, min(0.999, 1.0 - float(budget) / float(total)))
    if frac <= 0.0:
        return 0

    pruned_count = 0
    for name, param in model.named_parameters():
        if param.requires_grad and param.ndim >= 1 and param.numel() > 16:
            module_name, param_name = name.rsplit(".", 1)
            try:
                module = dict(model.named_modules())[module_name]
            except KeyError:
                continue
            if method == "l1":
                try:
                    prune.l1_unstructured(module, name=param_name, amount=frac)
                except Exception:
                    continue
            elif method == "random":
                try:
                    prune.random_unstructured(module, name=param_name, amount=frac)
                except Exception:
                    continue
            else:
                raise ValueError("Unknown prune method: " + str(method))
            pruned_count += int(param.numel() * frac)
    return pruned_count

def apply_magic_config(cfg: MagicConfig, model: torch.nn.Module, *, enforce_prune: Optional[bool] = None):
    import builtins
    try:
        if cfg.black_box:
            if "disable_open_window" in globals():
                globals()["disable_open_window"]()
            else:
                globals()["OPEN_WINDOW"] = False
        else:
            if "enable_open_window" in globals():
                globals()["enable_open_window"]()
            else:
                globals()["OPEN_WINDOW"] = True
    except Exception:
        pass

    setattr(model, "magic_config", cfg)

    if cfg.max_total_params is not None:
        setattr(model, "max_total_params", int(cfg.max_total_params))
    if cfg.inference_param_budget is not None:
        setattr(model, "inference_param_budget", int(cfg.inference_param_budget))
    setattr(model, "per_weight_max_params", dict(cfg.per_weight_max_params or {}))

    actual = model_total_params(model)
    if getattr(model, "max_total_params", None) is not None:
        if model.max_total_params < actual:
            warnings.warn(
                f"Configured max_total_params ({model.max_total_params}) < actual model param count ({actual})."
            )
    budget = getattr(model, "inference_param_budget", None)
    if budget is not None and budget < actual:
        msg = f"inference_param_budget {budget} < actual param count {actual}."
        if (cfg.enforce_prune or (enforce_prune is True)):
            pruned = prune_model_to_budget(model, budget, method=cfg.prune_method)
            warnings.warn(f"{msg} Pruning applied (approx pruned params: {pruned}). Model modified.")
        else:
            warnings.warn(f"{msg} No pruning applied. Set enforce_prune=True in config to prune weights to budget.")

    return model

_request_id_ctx: ContextVar[Optional[str]] = ContextVar("_request_id", default=None)
_trace_id_ctx: ContextVar[Optional[str]] = ContextVar("_trace_id", default=None)

def set_request_id(rid: Optional[str]):
    _request_id_ctx.set(rid)

def get_request_id() -> str:
    val = _request_id_ctx.get()
    return val if val is not None else str(uuid.uuid4())

def set_trace_id(tid: Optional[str]):
    _trace_id_ctx.set(tid)

def get_trace_id() -> Optional[str]:
    tid = _trace_id_ctx.get()
    if tid:
        return tid
    if OTEL_AVAILABLE:
        try:
            span = otel_trace.get_current_span()
            if span and span.get_span_context().trace_id:
                return format(span.get_span_context().trace_id, '032x')
        except Exception:
            pass
    return None

DEFAULT_MAX_FIELD_LENGTH = 1024
DEFAULT_MAX_LOG_SIZE = 10 * 1024

def _safe_json_dumps(obj: Any, max_length: int = DEFAULT_MAX_FIELD_LENGTH) -> str:
    try:
        s = json.dumps(obj, default=_repr_fallback, ensure_ascii=False)
        if len(s) > max_length:
            return s[:max_length] + "...(truncated)"
        return s
    except Exception:
        return _repr_fallback(obj)

def _repr_fallback(x):
    try:
        return repr(x)
    except Exception:
        return "<unserializable>"

def _hash_payload(obj: Any) -> str:
    try:
        s = json.dumps(obj, default=_repr_fallback, sort_keys=True)
    except Exception:
        s = repr(obj)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

def _maybe_store_artifact(obj: Any, artifacts_dir: str, prefix: str = "artifact", max_size_bytes: int = DEFAULT_MAX_LOG_SIZE) -> Dict[str, Any]:
    try:
        s = json.dumps(obj, default=_repr_fallback, ensure_ascii=False)
    except Exception:
        s = repr(obj)
    b = s.encode('utf-8')
    size = len(b)
    if size <= max_size_bytes:
        return {"inline": s}
    os.makedirs(artifacts_dir, exist_ok=True)
    h = hashlib.sha256(b).hexdigest()
    filename = f"{prefix}_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}_{h}.json"
    path = os.path.join(artifacts_dir, filename)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(b)
    return {"ref": path, "hash": h, "size": size}

SENSITIVE_FIELD_NAMES = {"password", "passwd", "secret", "ssn", "credit_card", "card_number", "token", "api_key", "access_key"}

def redact(obj: Any, redaction_fields: Optional[set] = None, max_depth: int = 3) -> Any:
    if redaction_fields is None:
        redaction_fields = SENSITIVE_FIELD_NAMES

    def _rec(o, depth):
        if depth < 0:
            return "<redacted-depth>"
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                key_lower = str(k).lower()
                if key_lower in redaction_fields:
                    out[k] = "<REDACTED>"
                else:
                    out[k] = _rec(v, depth - 1)
            return out
        elif isinstance(o, (list, tuple)):
            return [_rec(i, depth - 1) for i in o]
        else:
            return o
    try:
        return _rec(obj, max_depth)
    except Exception:
        return "<unredactable>"

def summarize(obj: Any, max_items: int = 10) -> Any:
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None

    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        s = str(obj)
        if len(s) > DEFAULT_MAX_FIELD_LENGTH:
            return s[:DEFAULT_MAX_FIELD_LENGTH] + "...(truncated)"
        return obj
    if np is not None and isinstance(obj, np.ndarray):
        try:
            return {"ndarray": {"shape": obj.shape, "dtype": str(obj.dtype), "sample": obj.flatten()[:min(5, obj.size)].tolist()}}
        except Exception:
            return {"ndarray": {"shape": getattr(obj, "shape", None), "dtype": getattr(obj, "dtype", None)}}
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            out[k] = _safe_json_dumps(v, max_length=200)
            if i >= max_items - 1:
                out["_truncated"] = True
                break
        return out
    if isinstance(obj, (list, tuple)):
        length = len(obj)
        sample = []
        for i, v in enumerate(obj):
            sample.append(_safe_json_dumps(v, max_length=200))
            if i >= max_items - 1:
                break
        return {"list_len": length, "sample": sample}
    return _safe_json_dumps(obj, max_length=200)

BASE_SCHEMA = {
    "schema_version": "ml_log_v1",
    "fields": [
        "timestamp", "level", "schema_version", "service", "model", "model_version",
        "function", "request_id", "trace_id", "input", "output", "latency_s",
        "metrics", "exception", "artifacts", "tags", "raw"
    ]
}

def validate_schema(record: dict) -> bool:
    if not JSONSCHEMA_AVAILABLE:
        return True
    return "timestamp" in record and "function" in record

class BaseExporter:
    def export(self, record: Dict[str, Any]):
        raise NotImplementedError()

class FileJSONLinesExporter(BaseExporter):
    def __init__(self, log_dir: str = "logs", prefix: str = "arch_log"):
        self.log_dir = log_dir
        self.prefix = prefix
        os.makedirs(self.log_dir, exist_ok=True)
        self._lock = threading.Lock()

    def _current_path(self):
        fn = f"{self.prefix}{datetime.utcnow().strftime('%Y%m%d_%H')}.jsonl"
        return os.path.join(self.log_dir, fn)

    def export(self, record: Dict[str, Any]):
        path = self._current_path()
        text = json.dumps(record, default=_repr_fallback, ensure_ascii=False)
        with self._lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(text + "\n")

class HTTPExporter(BaseExporter):
    def __init__(self, endpoint: str, headers: Optional[Dict[str,str]]=None):
        self.endpoint = endpoint
        self.headers = headers or {}
    def export(self, record: Dict[str, Any]):
        raise NotImplementedError("HTTPExporter.export must be implemented by integrator.")

class LogManager:
    def __init__(self,
                 service: str = "ml_service",
                 model: Optional[str] = None,
                 model_version: Optional[str] = None,
                 artifacts_dir: str = "artifacts",
                 exporters: Optional[List[BaseExporter]] = None,
                 redaction_fields: Optional[set] = None,
                 max_inline_size: int = DEFAULT_MAX_LOG_SIZE,
                 queue_maxsize: int = 10000,
                 batch_size: int = 50,
                 flush_interval_s: int = 2):
        self.service = service
        self.model = model
        self.model_version = model_version
        self.artifacts_dir = artifacts_dir
        self.exporters = exporters or [FileJSONLinesExporter(log_dir="logs")]
        self.redaction_fields = redaction_fields or SENSITIVE_FIELD_NAMES
        self.max_inline_size = max_inline_size
        self.batch_size = batch_size
        self.flush_interval_s = flush_interval_s

        self._queue: "queue.Queue[Dict[str,Any]]" = queue.Queue(maxsize=queue_maxsize)
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

        self._logger = logging.getLogger("ml_logging.manager")
        self._logger.setLevel(logging.INFO)
        self.pre_enrich_hooks: List[Callable[[Dict[str, Any]], Dict[str, Any]]] = []
        self.post_hooks: List[Callable[[Dict[str, Any]], None]] = []

    def register_exporter(self, exporter: BaseExporter):
        self.exporters.append(exporter)

    def add_pre_enrich_hook(self, fn: Callable[[Dict[str, Any]], Dict[str, Any]]):
        self.pre_enrich_hooks.append(fn)

    def add_post_hook(self, fn: Callable[[Dict[str, Any]], None]):
        self.post_hooks.append(fn)

    def shutdown(self, wait: bool = True):
        self._stop_event.set()
        if wait:
            self._worker_thread.join(timeout=5)

    def _worker_loop(self):
        batch = []
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=self.flush_interval_s)
                batch.append(item)
                if len(batch) >= self.batch_size:
                    self._flush_batch(batch)
                    batch = []
            except queue.Empty:
                if batch:
                    self._flush_batch(batch)
                    batch = []
                continue
            except Exception:
                self._logger.exception("Log worker error", exc_info=True)
        if batch:
            self._flush_batch(batch)

    def _flush_batch(self, batch: List[Dict[str,Any]]):
        for record in batch:
            for exporter in self.exporters:
                try:
                    exporter.export(record)
                except Exception:
                    self._logger.exception("Exporter failed", exc_info=True)
            for h in self.post_hooks:
                try:
                    h(record)
                except Exception:
                    self._logger.exception("Post hook failed", exc_info=True)

    def _emit(self, record: Dict[str, Any]):
        if not validate_schema(record):
            self._logger.warning("Log record schema validation failed", extra={"record_keys": list(record.keys())})
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            try:
                _ = self._queue.get_nowait()
                self._queue.put_nowait(record)
                #self._logger.warning("Log queue full; dropped oldest record")
            except Exception:
                self._logger.error("Unable to enqueue log; dropping record")

    def make_record(self,
                    function: str,
                    inputs: Any = None,
                    outputs: Any = None,
                    level: str = "INFO",
                    tags: Optional[List[str]] = None,
                    extra: Optional[Dict[str,Any]] = None,
                    exception: Optional[Dict[str,Any]] = None,
                    metrics: Optional[Dict[str,Any]] = None,
                    artifacts: Optional[Dict[str,Any]] = None) -> Dict[str, Any]:

        ts = datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()
        request_id = get_request_id()
        trace_id = get_trace_id()

        record = {
            "timestamp": ts,
            "level": level,
            "schema_version": BASE_SCHEMA["schema_version"],
            "service": self.service,
            "model": self.model,
            "model_version": self.model_version,
            "function": function,
            "request_id": request_id,
            "trace_id": trace_id,
            "input": inputs,
            "output": outputs,
            "latency_s": metrics.get("latency_s") if metrics else None,
            "metrics": metrics or {},
            "exception": exception,
            "artifacts": artifacts or {},
            "tags": tags or [],
            "raw": extra or {}
        }

        for h in self.pre_enrich_hooks:
            try:
                rec = h(record)
                if isinstance(rec, dict):
                    record.update(rec)
            except Exception:
                self._logger.exception("Pre-enrich hook failed", exc_info=True)

        return record

    def log(self, record: Dict[str, Any]):
        self._emit(record)

GLOBAL_LOG_MANAGER = LogManager()

def configure_global_logger(**kwargs):
    global GLOBAL_LOG_MANAGER
    try:
        GLOBAL_LOG_MANAGER.shutdown(wait=False)
    except Exception:
        pass
    GLOBAL_LOG_MANAGER = LogManager(**kwargs)
    return GLOBAL_LOG_MANAGER

def _collect_resource_metrics() -> Dict[str, Any]:
    m = {}
    if psutil is not None:
        try:
            proc = psutil.Process()
            m['rss_bytes'] = proc.memory_info().rss
            m['vms_bytes'] = proc.memory_info().vms
            m['cpu_percent'] = proc.cpu_percent(interval=None)
        except Exception:
            pass
    return m


def MagicWindow(obj=None, func_name: Optional[str]=None, inputs: Any=None, outputs: Any=None, *,
                level: str="INFO", tags: Optional[List[str]]=None, extra: Optional[Dict[str,Any]]=None):
    if not OPEN_WINDOW:
        return

    if obj is not None and hasattr(obj, "logging") and not getattr(obj, "logging"):
        return

    try:
        redacted_input = redact(inputs, redaction_fields=GLOBAL_LOG_MANAGER.redaction_fields) if inputs is not None else None
        redacted_output = redact(outputs, redaction_fields=GLOBAL_LOG_MANAGER.redaction_fields) if outputs is not None else None

        input_summary = summarize(redacted_input)
        output_summary = summarize(redacted_output)

        artifacts = {}
        if inputs is not None:
            art = _maybe_store_artifact(inputs, GLOBAL_LOG_MANAGER.artifacts_dir, prefix="input", max_size_bytes=GLOBAL_LOG_MANAGER.max_inline_size)
            artifacts['input'] = art
        if outputs is not None:
            art = _maybe_store_artifact(outputs, GLOBAL_LOG_MANAGER.artifacts_dir, prefix="output", max_size_bytes=GLOBAL_LOG_MANAGER.max_inline_size)
            artifacts['output'] = art

        metrics = _collect_resource_metrics()

        record = GLOBAL_LOG_MANAGER.make_record(
            function = func_name or (getattr(obj, "__name__", None) or "<unknown>"),
            inputs = input_summary,
            outputs = output_summary,
            level = level,
            tags = tags,
            extra = extra,
            metrics = metrics,
            artifacts = artifacts
        )
        GLOBAL_LOG_MANAGER.log(record)
    except Exception:
        logging.getLogger("ml_logging").exception("Failed to emit MagicWindow log")

def MagicWindow_decorator(name: Optional[str]=None, *, tags: Optional[List[str]]=None, redact_fields: Optional[set]=None, capture_artifacts: bool=True):
    def decorator(fn: Callable):
        if not OPEN_WINDOW:
            return fn

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            global call_inputs, redaction_fields
            start = time.time()
            func_name = name or f"{fn.__module__}.{fn.__qualname__}"
            try:
                try:
                    sig = inspect.signature(fn)
                    bound = sig.bind_partial(*args, **kwargs)
                    call_inputs = {k: v for k, v in bound.arguments.items()}
                except Exception:
                    call_inputs = {"args": args, "kwargs": kwargs}
                redaction_fields = redact_fields or GLOBAL_LOG_MANAGER.redaction_fields
                redacted_inputs = redact(call_inputs, redaction_fields=redaction_fields)
                input_summary = summarize(redacted_inputs)
            except Exception:
                input_summary = "<input-summary-failed>"

            exception_info = None
            outputs_summary = None
            artifacts = {}
            metrics = {}

            try:
                result = fn(*args, **kwargs)
                try:
                    redacted_out = redact(result, redaction_fields=redaction_fields)
                    outputs_summary = summarize(redacted_out)
                except Exception:
                    outputs_summary = "<output-summary-failed>"
                if capture_artifacts:
                    try:
                        art_out = _maybe_store_artifact(result, GLOBAL_LOG_MANAGER.artifacts_dir, prefix="output", max_size_bytes=GLOBAL_LOG_MANAGER.max_inline_size)
                        artifacts['output'] = art_out
                    except Exception:
                        pass
                return result
            except Exception as e:
                tb = traceback.format_exc()
                exception_info = {"type": type(e).__name__, "message": str(e), "traceback": tb}
                raise
            finally:
                latency = time.time() - start
                metrics = _collect_resource_metrics()
                metrics['latency_s'] = latency

                try:
                    if capture_artifacts and 'input' not in artifacts:
                        try:
                            art_in = _maybe_store_artifact(call_inputs if 'call_inputs' in locals() else args, GLOBAL_LOG_MANAGER.artifacts_dir, prefix="input", max_size_bytes=GLOBAL_LOG_MANAGER.max_inline_size)
                            artifacts['input'] = art_in
                        except Exception:
                            pass
                except Exception:
                    pass

                rec = GLOBAL_LOG_MANAGER.make_record(
                    function=func_name,
                    inputs=input_summary,
                    outputs=outputs_summary,
                    level="ERROR" if exception_info else "INFO",
                    tags=tags,
                    extra={"args_repr": _safe_json_dumps(args), "kwargs_repr": _safe_json_dumps(kwargs)},
                    exception=exception_info,
                    metrics=metrics,
                    artifacts=artifacts
                )
                GLOBAL_LOG_MANAGER.log(rec)
        return wrapper
    return decorator

def magicwindow_log(fn: Callable):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        func_name = f"{self.__class__.__name__}.{fn.__name__}"
        try:
            MagicWindow(self, f"{func_name}:entry", inputs={"args": args, "kwargs": kwargs})
        except Exception:
            pass
        try:
            result = fn(self, *args, **kwargs)
            try:
                MagicWindow(self, f"{func_name}:exit", outputs=result)
            except Exception:
                pass
            return result
        except Exception as e:
            try:
                MagicWindow(self, f"{func_name}:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    return wrapper

def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    try:
        MagicWindow(None, "mean_pooling:entry", inputs={
            "last_hidden_state_shape": getattr(last_hidden_state, "shape", None),
            "attention_mask_shape": getattr(attention_mask, "shape", None),
        })
    except Exception:
        pass

    try:
        mask = attention_mask.unsqueeze(-1).float()
        s = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        result = s / denom

        try:
            MagicWindow(None, "mean_pooling:exit", inputs=None, outputs={
                "result_shape": getattr(result, "shape", None)
            })
        except Exception:
            pass

        return result
    except Exception as e:
        try:
            MagicWindow(None, "mean_pooling:error", inputs=None, outputs=None, extra={"exception": str(e)})
        except Exception:
            pass
        raise


class AdapterBase:
    def to(self, device: torch.device):
        try:
            MagicWindow(self, "AdapterBase.to:entry", inputs={"device": str(device)})
        except Exception:
            pass

        res = self

        try:
            MagicWindow(self, "AdapterBase.to:exit", inputs={"device": str(device)}, outputs={"result": "self"})
        except Exception:
            pass

        return res

    def eval(self):
        try:
            MagicWindow(self, "AdapterBase.eval:entry", inputs=None)
        except Exception:
            pass

        res = self

        try:
            MagicWindow(self, "AdapterBase.eval:exit", outputs={"result": "self"})
        except Exception:
            pass

        return res

    def train(self, mode: bool = True):
        try:
            MagicWindow(self, "AdapterBase.train:entry", inputs={"mode": mode})
        except Exception:
            pass

        res = self

        try:
            MagicWindow(self, "AdapterBase.train:exit", inputs={"mode": mode}, outputs={"result": "self"})
        except Exception:
            pass

        return res


@dataclass
class SubModuleMeta:
    name: str
    task: str
    desc: str = ""
    version: Optional[str] = None


class TransformersEmbedder(AdapterBase, nn.Module):
    def __init__(self, model_name_or_path: str, device: str = "cpu", pooling: str = "mean"):
        try:
            MagicWindow(None, "TransformersEmbedder.__init__:entry", inputs={
                "model_name_or_path": model_name_or_path,
                "device": device,
                "pooling": pooling
            })
        except Exception:
            pass

        super().__init__()
        nn.Module.__init__(self)
        self.device = torch.device(device)
        self.model_name = model_name_or_path
        self.pooling = pooling
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=os.path.exists(model_name_or_path)
        )
        self.model = AutoModel.from_pretrained(
            model_name_or_path, local_files_only=os.path.exists(model_name_or_path)
        ).to(self.device)

        try:
            MagicWindow(self, "TransformersEmbedder.__init__:exit", inputs=None, outputs={
                "model_name": self.model_name,
                "device": str(self.device),
                "pooling": self.pooling
            })
        except Exception:
            pass

    def to(self, device: torch.device):
        try:
            MagicWindow(self, "TransformersEmbedder.to:entry", inputs={"device": str(device)})
        except Exception:
            pass

        self.device = device
        self.model.to(device)

        try:
            MagicWindow(self, "TransformersEmbedder.to:exit", inputs={"device": str(device)}, outputs={"result": "self"})
        except Exception:
            pass

        return self

    def embed(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        try:
            MagicWindow(self, "TransformersEmbedder.embed:entry", inputs={
                "n_texts": len(texts),
                "batch_size": batch_size
            })
        except Exception:
            pass

        self.model.eval()
        out_list = []
        try:
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    toks = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(self.device)
                    out = self.model(**toks, output_hidden_states=False, return_dict=True)
                    last = out.last_hidden_state  # (B, T, H)
                    emb = mean_pooling(last, toks["attention_mask"])
                    out_list.append(emb.cpu())

                    try:
                        MagicWindow(self, "TransformersEmbedder.embed:batch", inputs={
                            "batch_index": i // batch_size,
                            "batch_len": len(batch),
                            "last_hidden_state_shape": getattr(last, "shape", None),
                            "embedding_shape": getattr(emb, "shape", None)
                        })
                    except Exception:
                        pass

            result = torch.cat(out_list, dim=0)  # (N, H)

            try:
                MagicWindow(self, "TransformersEmbedder.embed:exit", inputs=None, outputs={
                    "result_shape": getattr(result, "shape", None)
                })
            except Exception:
                pass

            return result
        except Exception as e:
            try:
                MagicWindow(self, "TransformersEmbedder.embed:error", inputs={"n_texts": len(texts)}, extra={"exception": str(e)})
            except Exception:
                pass
            raise

class Seq2SeqSummarizer(AdapterBase, nn.Module):
    def __init__(self, model_name_or_path: str, device: str = "cpu"):
        try:
            MagicWindow(None, "Seq2SeqSummarizer.__init__:entry", inputs={
                "model_name_or_path": model_name_or_path,
                "device": device
            })
        except Exception:
            pass

        super().__init__()
        nn.Module.__init__(self)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=os.path.exists(model_name_or_path))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path, local_files_only=os.path.exists(model_name_or_path)).to(self.device)

        try:
            MagicWindow(self, "Seq2SeqSummarizer.__init__:exit", outputs={
                "device": str(self.device)
            })
        except Exception:
            pass

    def to(self, device: torch.device):
        try:
            MagicWindow(self, "Seq2SeqSummarizer.to:entry", inputs={"device": str(device)})
        except Exception:
            pass

        self.device = device
        self.model.to(device)
        try:
            MagicWindow(self, "Seq2SeqSummarizer.to:exit", outputs={"device": str(device)})
        except Exception:
            pass
        return self

    def summarize(self, texts: List[str], max_length: int = 256, min_length: int = 32, batch_size: int = 4) -> List[str]:
        try:
            MagicWindow(self, "Seq2SeqSummarizer.summarize:entry", inputs={
                "n_texts": len(texts),
                "batch_size": batch_size,
                "max_length": max_length,
                "min_length": min_length
            })
        except Exception:
            pass

        self.model.eval()
        outs = []
        try:
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i+batch_size]
                    toks = self.tokenizer(batch, truncation=True, padding=True, return_tensors="pt").to(self.device)
                    summary_ids = self.model.generate(
                        input_ids=toks["input_ids"],
                        attention_mask=toks["attention_mask"],
                        max_length=max_length,
                        min_length=min_length,
                        do_sample=False,
                        num_beams=2
                    )
                    summaries = [self.tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True) for g in summary_ids]
                    outs.extend(summaries)

                    # per-batch log
                    try:
                        MagicWindow(self, "Seq2SeqSummarizer.summarize:batch", inputs={
                            "batch_index": i // batch_size,
                            "batch_len": len(batch),
                            "summary_count": len(summaries)
                        })
                    except Exception:
                        pass
        except Exception as e:
            try:
                MagicWindow(self, "Seq2SeqSummarizer.summarize:error", inputs={"n_texts": len(texts)}, extra={"exception": str(e)})
            except Exception:
                pass
            raise

        try:
            MagicWindow(self, "Seq2SeqSummarizer.summarize:exit", outputs={"n_outs": len(outs)})
        except Exception:
            pass

        return outs


class QAAdapter(AdapterBase, nn.Module):
    def __init__(self, model_name_or_path: str, device: str = "cpu"):
        try:
            MagicWindow(None, "QAAdapter.__init__:entry", inputs={"model_name_or_path": model_name_or_path, "device": device})
        except Exception:
            pass

        super().__init__()
        nn.Module.__init__(self)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=os.path.exists(model_name_or_path))
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name_or_path, local_files_only=os.path.exists(model_name_or_path)).to(self.device)

        try:
            MagicWindow(self, "QAAdapter.__init__:exit", outputs={"device": str(self.device)})
        except Exception:
            pass

    def answer(self, question: str, context: str) -> Dict[str, Any]:
        try:
            MagicWindow(self, "QAAdapter.answer:entry", inputs={"question_len": len(question), "context_len": len(context)})
        except Exception:
            pass

        self.model.eval()
        try:
            with torch.no_grad():
                toks = self.tokenizer(question, context, return_tensors="pt", truncation=True, padding=True).to(self.device)
                out = self.model(**toks)
                start_scores = out.start_logits
                end_scores = out.end_logits
                start_idx = torch.argmax(start_scores, dim=-1).item()
                end_idx = torch.argmax(end_scores, dim=-1).item()
                all_tokens = toks["input_ids"][0]
                answer = self.tokenizer.decode(all_tokens[start_idx:(end_idx+1)], skip_special_tokens=True, clean_up_tokenization_spaces=True)

                result = {
                    "answer": answer,
                    "start": start_idx,
                    "end": end_idx,
                    # avoid huge tensors in logs; just shapes
                    "start_scores_shape": getattr(start_scores, "shape", None),
                    "end_scores_shape": getattr(end_scores, "shape", None)
                }

                try:
                    MagicWindow(self, "QAAdapter.answer:exit", inputs=None, outputs={"answer_len": len(answer)})
                except Exception:
                    pass

                return {"answer": answer, "start": start_idx, "end": end_idx, "start_scores": start_scores.cpu(), "end_scores": end_scores.cpu()}
        except Exception as e:
            try:
                MagicWindow(self, "QAAdapter.answer:error", inputs={"question_len": len(question)}, extra={"exception": str(e)})
            except Exception:
                pass
            raise


class LlamaAdapter(AdapterBase, nn.Module):
    def __init__(self, model_name_or_path: str, device: str = "cpu", tokenizer_name: Optional[str] = None):
        try:
            MagicWindow(None, "LlamaAdapter.__init__:entry", inputs={"model": model_name_or_path, "tokenizer_name": tokenizer_name, "device": device})
        except Exception:
            pass

        super().__init__()
        nn.Module.__init__(self)
        self.device = torch.device(device)
        tk = tokenizer_name or model_name_or_path
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tk, local_files_only=os.path.exists(tk))
        except Exception:
            # fallback
            try:
                self.tokenizer = AutoTokenizer.from_pretrained("facebook/opt-350m")
            except Exception:
                self.tokenizer = None
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, local_files_only=os.path.exists(model_name_or_path)).to(self.device)
        self.gen_defaults = {"max_new_tokens": 256, "temperature": 0.7, "top_p": 0.95}

        try:
            MagicWindow(self, "LlamaAdapter.__init__:exit", outputs={"device": str(self.device)})
        except Exception:
            pass

    def to(self, device: torch.device):
        try:
            MagicWindow(self, "LlamaAdapter.to:entry", inputs={"device": str(device)})
        except Exception:
            pass

        self.device = device
        self.model.to(device)

        try:
            MagicWindow(self, "LlamaAdapter.to:exit", outputs={"device": str(device)})
        except Exception:
            pass
        return self

    def generate(self, prompt: str, **gen_kwargs) -> str:
        try:
            MagicWindow(self, "LlamaAdapter.generate:entry", inputs={"prompt_len": len(prompt)})
        except Exception:
            pass

        self.model.eval()
        gkw = self.gen_defaults.copy()
        gkw.update(gen_kwargs)
        toks = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        try:
            with torch.no_grad():
                gen_ids = self.model.generate(**toks, **gkw)
            out = self.tokenizer.decode(gen_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)

            try:
                MagicWindow(self, "LlamaAdapter.generate:exit", outputs={"out_len": len(out)})
            except Exception:
                pass

            return out
        except Exception as e:
            try:
                MagicWindow(self, "LlamaAdapter.generate:error", inputs={"prompt_len": len(prompt)}, extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def generate_with_timeout(self, prompt: str, timeout: float = 10.0, **gen_kwargs) -> Optional[str]:
        try:
            MagicWindow(self, "LlamaAdapter.generate_with_timeout:entry", inputs={"prompt_len": len(prompt), "timeout": timeout})
        except Exception:
            pass

        q = Queue()

        def _worker(q, tok, mod, prompt, gen_kwargs):
            try:
                toks = tok(prompt, return_tensors="pt", truncation=True).to(next(mod.parameters()).device)
                with torch.no_grad():
                    gen_ids = mod.generate(**toks, **gen_kwargs)
                out = tok.decode(gen_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
                q.put(out)
            except Exception as e:
                q.put(None)

        p = Process(target=_worker, args=(q, self.tokenizer, self.model, prompt, gen_kwargs))
        p.start()
        p.join(timeout)
        if p.is_alive():
            p.terminate()
            p.join()
            try:
                MagicWindow(self, "LlamaAdapter.generate_with_timeout:timeout", inputs={"prompt_len": len(prompt), "timeout": timeout})
            except Exception:
                pass
            return None
        try:
            out = q.get_nowait()
            try:
                MagicWindow(self, "LlamaAdapter.generate_with_timeout:exit", outputs={"out_present": out is not None})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(self, "LlamaAdapter.generate_with_timeout:error", extra={"exception": str(e)})
            except Exception:
                pass
            return None


class SubGator(nn.Module):
    def __init__(self, device: str = "cpu"):
        try:
            MagicWindow(None, "SubGator.__init__:entry", inputs={"device": device})
        except Exception:
            pass

        super().__init__()
        self.device = torch.device(device)
        self.model_dict: dict[str, nn.Module] = cast(dict[str, nn.Module], nn.ModuleDict())
        self.tokenizers: Dict[str, Any] = {}
        self.meta: Dict[str, SubModuleMeta] = {}
        self.lazy_factories: Dict[str, Callable[[], Tuple[nn.Module, Any]]] = {}
        self.to(self.device)

        try:
            MagicWindow(self, "SubGator.__init__:exit", outputs={"device": str(self.device)})
        except Exception:
            pass

    def register(self, name: str, module: Optional[nn.Module] = None, tokenizer: Optional[Any] = None, meta: Optional[SubModuleMeta] = None, replace: bool = False):
        try:
            MagicWindow(self, "SubGator.register:entry", inputs={"name": name, "replace": replace})
        except Exception:
            pass

        if name in self.model_dict and not replace:
            try:
                MagicWindow(self, "SubGator.register:exists", inputs={"name": name})
            except Exception:
                pass
            raise ValueError(f"Submodule '{name}' already registered. Use replace=True to overwrite.")
        if module is not None:
            self.model_dict[name] = module.to(self.device) if hasattr(module, "to") else module
        if tokenizer is not None:
            self.tokenizers[name] = tokenizer
        if meta is not None:
            self.meta[name] = meta

        try:
            MagicWindow(self, "SubGator.register:exit", inputs={"name": name})
        except Exception:
            pass

    def register_factory(self, name: str, factory: Callable[[], Tuple[nn.Module, Any]]):
        try:
            MagicWindow(self, "SubGator.register_factory:entry", inputs={"name": name})
        except Exception:
            pass
        self.lazy_factories[name] = factory
        try:
            MagicWindow(self, "SubGator.register_factory:exit", inputs={"name": name})
        except Exception:
            pass

    def _ensure_loaded(self, name: str):
        try:
            MagicWindow(self, "_ensure_loaded:entry", inputs={"name": name})
        except Exception:
            pass

        if name in self.model_dict:
            try:
                MagicWindow(self, "_ensure_loaded:already", inputs={"name": name})
            except Exception:
                pass
            return
        if name in self.lazy_factories:
            try:
                MagicWindow(self, "_ensure_loaded:loading_factory", inputs={"name": name})
            except Exception:
                pass
            mod, tok = self.lazy_factories[name]()
            self.register(name, module=mod, tokenizer=tok, meta=self.meta.get(name, None), replace=True)
            del self.lazy_factories[name]
            try:
                MagicWindow(self, "_ensure_loaded:loaded", inputs={"name": name})
            except Exception:
                pass
        else:
            try:
                MagicWindow(self, "_ensure_loaded:not_found", inputs={"name": name})
            except Exception:
                pass
            raise KeyError(f"Unknown submodule '{name}'")

    def get(self, name: str) -> nn.Module:
        try:
            MagicWindow(self, "SubGator.get:entry", inputs={"name": name})
        except Exception:
            pass
        self._ensure_loaded(name)
        mod = self.model_dict[name]
        try:
            MagicWindow(self, "SubGator.get:exit", inputs={"name": name, "has_params": any(p.requires_grad for p in mod.parameters()) if hasattr(mod, "parameters") else False})
        except Exception:
            pass
        return mod

    def tokenizer(self, name: str):
        try:
            MagicWindow(self, "SubGator.tokenizer:entry", inputs={"name": name})
        except Exception:
            pass
        self._ensure_loaded(name)
        tok = self.tokenizers.get(name, None)
        try:
            MagicWindow(self, "SubGator.tokenizer:exit", inputs={"name": name, "tok_present": tok is not None})
        except Exception:
            pass
        return tok

    def swap_submodule(self, name: str, new_module: nn.Module, new_tokenizer: Optional[Any] = None, new_meta: Optional[SubModuleMeta] = None):
        try:
            MagicWindow(self, "SubGator.swap_submodule:entry", inputs={"name": name})
        except Exception:
            pass
        if name not in self.model_dict:
            try:
                MagicWindow(self, "SubGator.swap_submodule:not_found", inputs={"name": name})
            except Exception:
                pass
            raise KeyError(f"{name} not registered")
        self.model_dict[name] = new_module.to(self.device)
        if new_tokenizer is not None:
            self.tokenizers[name] = new_tokenizer
        if new_meta is not None:
            self.meta[name] = new_meta
        try:
            MagicWindow(self, "SubGator.swap_submodule:exit", inputs={"name": name})
        except Exception:
            pass

    def load_weights(self, name: str, path: str, from_transformers: bool = True, map_location: Optional[str] = None):
        try:
            MagicWindow(self, "SubGator.load_weights:entry", inputs={"name": name, "path": path, "from_transformers": from_transformers})
        except Exception:
            pass

        self._ensure_loaded(name)
        mod = self.model_dict[name]
        try:
            if hasattr(mod, "from_pretrained") and from_transformers:
                if hasattr(mod, "model") and hasattr(mod.model, "from_pretrained"):
                    mod.model = mod.model.from_pretrained(path, local_files_only=True).to(self.device)
                else:
                    new_mod = type(mod).from_pretrained(path, local_files_only=True)
                    self.model_dict[name] = new_mod.to(self.device)
                try:
                    MagicWindow(self, "SubGator.load_weights:exit", inputs={"name": name, "method": "from_pretrained"})
                except Exception:
                    pass
                return
        except Exception:
            pass

        sd = torch.load(path, map_location=map_location or self.device)
        try:
            mod.load_state_dict(sd)
            try:
                MagicWindow(self, "SubGator.load_weights:exit", inputs={"name": name, "method": "state_dict"})
            except Exception:
                pass
        except Exception:
            if hasattr(mod, "model"):
                mod.model.load_state_dict(sd)
                try:
                    MagicWindow(self, "SubGator.load_weights:exit", inputs={"name": name, "method": "nested_state_dict"})
                except Exception:
                    pass
            else:
                try:
                    MagicWindow(self, "SubGator.load_weights:error", inputs={"name": name}, extra={"exception": "load failed"})
                except Exception:
                    pass
                raise

    def train_submodule(self, name: str, dataloader, optimizer, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], epochs: int = 1, device: Optional[str] = None):
        try:
            MagicWindow(self, "SubGator.train_submodule:entry", inputs={"name": name, "epochs": epochs})
        except Exception:
            pass

        device = torch.device(device) if device is not None else self.device
        self._ensure_loaded(name)
        mod = self.model_dict[name]
        mod.train()
        mod.to(device)
        for ep in range(epochs):
            for batch_idx, batch in enumerate(dataloader):
                try:
                    inputs, targets = batch
                except Exception:
                    inputs = batch
                    targets = None
                optimizer.zero_grad()
                out = None
                try:
                    if hasattr(mod, "embed"):
                        out = mod.embed(inputs)
                    elif hasattr(mod, "summarize"):
                        out = mod.summarize(inputs)
                    else:
                        out = mod(inputs)
                    loss = loss_fn(out, targets)
                    loss_val = float(loss.detach().cpu().item()) if hasattr(loss, "item") else None
                    loss.backward()
                    optimizer.step()
                    try:
                        MagicWindow(self, "SubGator.train_submodule:batch", inputs={"name": name, "epoch": ep, "batch_idx": batch_idx}, extra={"loss": loss_val})
                    except Exception:
                        pass
                except Exception as e:
                    try:
                        MagicWindow(self, "SubGator.train_submodule:error", inputs={"name": name, "epoch": ep, "batch_idx": batch_idx}, extra={"exception": str(e)})
                    except Exception:
                        pass
                    raise

        try:
            MagicWindow(self, "SubGator.train_submodule:exit", inputs={"name": name})
        except Exception:
            pass

    def get_param_groups(self, names: Optional[List[str]] = None) -> Dict[str, List[nn.Parameter]]:
        try:
            MagicWindow(self, "SubGator.get_param_groups:entry", inputs={"names": names})
        except Exception:
            pass

        groups = {}
        target = names or list(self.model_dict.keys())
        for n in target:
            if n in self.model_dict:
                groups[n] = [p for p in self.model_dict[n].parameters() if p.requires_grad]
        try:
            MagicWindow(self, "SubGator.get_param_groups:exit", outputs={"n_groups": len(groups)})
        except Exception:
            pass
        return groups

    def get_named_parameters(self):
        try:
            MagicWindow(self, "SubGator.get_named_parameters:entry", inputs={"n_submodules": len(self.model_dict)})
        except Exception:
            pass
        for name, module in self.model_dict.items():
            for pn, p in module.named_parameters(recurse=True):
                yield f"{name}.{pn}", p
        try:
            MagicWindow(self, "SubGator.get_named_parameters:exit")
        except Exception:
            pass

    def embed(self, texts: List[str], submodule: str = "embedder.default", batch_size: int = 32) -> torch.Tensor:
        try:
            MagicWindow(self, "SubGator.embed:entry", inputs={"submodule": submodule, "n_texts": len(texts)})
        except Exception:
            pass

        self._ensure_loaded(submodule)
        adapter = self.model_dict[submodule]
        if hasattr(adapter, "embed"):
            try:
                result = adapter.embed(texts, batch_size=batch_size)
                try:
                    MagicWindow(self, "SubGator.embed:exit", inputs={"submodule": submodule}, outputs={"result_shape": getattr(result, "shape", None)})
                except Exception:
                    pass
                return result
            except Exception as e:
                try:
                    MagicWindow(self, "SubGator.embed:error", inputs={"submodule": submodule}, extra={"exception": str(e)})
                except Exception:
                    pass
                raise
        raise NotImplementedError(f"Submodule '{submodule}' does not implement embed()")

    def summarize(self, text: str, submodule: str = "summarizer.default", **kwargs) -> str:
        try:
            MagicWindow(self, "SubGator.summarize:entry", inputs={"submodule": submodule, "text_len": len(text)})
        except Exception:
            pass
        self._ensure_loaded(submodule)
        adapter = self.model_dict[submodule]
        if hasattr(adapter, "summarize"):
            try:
                out = adapter.summarize([text], **kwargs)[0]
                try:
                    MagicWindow(self, "SubGator.summarize:exit", inputs={"submodule": submodule}, outputs={"out_len": len(out)})
                except Exception:
                    pass
                return out
            except Exception as e:
                try:
                    MagicWindow(self, "SubGator.summarize:error", inputs={"submodule": submodule}, extra={"exception": str(e)})
                except Exception:
                    pass
                raise
        raise NotImplementedError(f"Submodule '{submodule}' does not implement summarize()")

    def answer(self, question: str, context: str, submodule: str = "qa.default") -> Dict[str, Any]:
        try:
            MagicWindow(self, "SubGator.answer:entry", inputs={"submodule": submodule, "question_len": len(question)})
        except Exception:
            pass
        self._ensure_loaded(submodule)
        adapter = self.model_dict[submodule]
        if hasattr(adapter, "answer"):
            try:
                res = adapter.answer(question, context)
                try:
                    MagicWindow(self, "SubGator.answer:exit", inputs={"submodule": submodule}, outputs={"answer_len": len(res.get("answer", ""))})
                except Exception:
                    pass
                return res
            except Exception as e:
                try:
                    MagicWindow(self, "SubGator.answer:error", inputs={"submodule": submodule}, extra={"exception": str(e)})
                except Exception:
                    pass
                raise
        raise NotImplementedError(f"Submodule '{submodule}' does not implement answer()")

    def generate(self, prompt: str, submodule: str = "llama.toolreasoning", timeout: Optional[float] = None, **gen_kwargs) -> Optional[str]:
        try:
            MagicWindow(self, "SubGator.generate:entry", inputs={"submodule": submodule, "prompt_len": len(prompt), "timeout": timeout})
        except Exception:
            pass
        self._ensure_loaded(submodule)
        adapter = self.model_dict[submodule]
        try:
            if hasattr(adapter, "generate_with_timeout") and timeout is not None:
                out = adapter.generate_with_timeout(prompt, timeout=timeout, **gen_kwargs)
            elif hasattr(adapter, "generate"):
                out = adapter.generate(prompt, **gen_kwargs)
            else:
                raise NotImplementedError(f"Submodule '{submodule}' does not support generate()")
            try:
                MagicWindow(self, "SubGator.generate:exit", inputs={"submodule": submodule}, outputs={"out_present": out is not None})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(self, "SubGator.generate:error", inputs={"submodule": submodule}, extra={"exception": str(e)})
            except Exception:
                pass
            raise

def make_default_subgator(device: str = "cpu", embedder_name="sentence-transformers/all-MiniLM-L6-v2",
                          summarizer_name="sshleifer/distilbart-cnn-12-6",
                          qa_name="distilbert-base-cased-distilled-squad",
                          llama_path: Optional[str] = None) -> SubGator:
    try:
        MagicWindow(None, "make_default_subgator:entry", inputs={
            "device": device,
            "embedder_name": embedder_name,
            "summarizer_name": summarizer_name,
            "qa_name": qa_name,
            "llama_path_present": llama_path is not None
        })
    except Exception:
        pass

    sg = SubGator(device=device)
    def f_embed():
        try:
            MagicWindow(None, "make_default_subgator.f_embed:entry", inputs={"embedder_name": embedder_name, "device": device})
        except Exception:
            pass
        m = TransformersEmbedder(embedder_name, device=device)
        try:
            MagicWindow(None, "make_default_subgator.f_embed:exit", outputs={"tokenizer_present": m.tokenizer is not None})
        except Exception:
            pass
        return m, m.tokenizer
    sg.register_factory("embedder.default", f_embed)
    sg.meta["embedder.default"] = SubModuleMeta("embedder.default", task="embed", desc="Sentence-embedding miniLM")

    def f_sum():
        try:
            MagicWindow(None, "make_default_subgator.f_sum:entry", inputs={"summarizer_name": summarizer_name, "device": device})
        except Exception:
            pass
        m = Seq2SeqSummarizer(summarizer_name, device=device)
        try:
            MagicWindow(None, "make_default_subgator.f_sum:exit", outputs={"tokenizer_present": m.tokenizer is not None})
        except Exception:
            pass
        return m, m.tokenizer
    sg.register_factory("summarizer.default", f_sum)
    sg.meta["summarizer.default"] = SubModuleMeta("summarizer.default", task="summarize")

    def f_qa():
        try:
            MagicWindow(None, "make_default_subgator.f_qa:entry", inputs={"qa_name": qa_name, "device": device})
        except Exception:
            pass
        m = QAAdapter(qa_name, device=device)
        try:
            MagicWindow(None, "make_default_subgator.f_qa:exit", outputs={"tokenizer_present": m.tokenizer is not None})
        except Exception:
            pass
        return m, m.tokenizer
    sg.register_factory("qa.default", f_qa)
    sg.meta["qa.default"] = SubModuleMeta("qa.default", task="qa")

    if llama_path:
        def f_llama():
            try:
                MagicWindow(None, "make_default_subgator.f_llama:entry", inputs={"llama_path": llama_path, "device": device})
            except Exception:
                pass
            m = LlamaAdapter(llama_path, device=device)
            try:
                MagicWindow(None, "make_default_subgator.f_llama:exit", outputs={"tokenizer_present": m.tokenizer is not None})
            except Exception:
                pass
            return m, m.tokenizer
        sg.register_factory("llama.toolreasoning", f_llama)
        sg.meta["llama.toolreasoning"] = SubModuleMeta("llama.toolreasoning", task="llm", desc="ToolReasoning Llama3")

    try:
        MagicWindow(None, "make_default_subgator:exit", outputs={"registered_submodules": list(sg.lazy_factories.keys()) + list(sg.model_dict.keys())})
    except Exception:
        pass

    return sg


query_answer = ""

class WebSearch(scrapy.Spider):
    name = "web_search"
    custom_settings = {
        'DEPTH_LIMIT': 1,
        'DEPTH_STATS_VERBOSE': True,

        'CONCURRENT_REQUESTS': 4,
        'DOWNLOAD_DELAY': 0.3,
        'AUTOTHROTTLE_ENABLED': True,

        'PLAYWRIGHT_BROWSER_TYPE': 'chromium',
        'DOWNLOAD_HANDLERS': {
            'http': 'scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler',
            'https': 'scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler',
        },

        'DOWNLOAD_TIMEOUT': 30,
        'RETRY_ENABLED': False,

        'DOWNLOADER_MIDDLEWARES': {
            'scrapy.downloadermiddlewares.retry.RetryMiddleware': None,
        },
    }

    def __init__(self, query=None, *args, **kwargs):
        try:
            MagicWindow(None, "WebSearch.__init__:entry", inputs={"query_present": bool(query)})
        except Exception:
            pass

        super().__init__(*args, **kwargs)
        if not query:
            raise ValueError("Usage: scrapy crawl web_search -a query='your question'")
        self.query = query
        self.scraped_texts = []
        self.scraped_hashes = set()
        self.visited_urls = set()
        self.url_titles = {}
        self.url_snippets = {}
        self.SIMILARITY_THRESHOLD = 0.75

        self.link_extractor = LinkExtractor(canonicalize=True, restrict_css='main, article')

        try:
            all_results = self.combined_search(query)
            ranked_urls = self.rank_results_with_subgator(query, all_results)
            for title, url, snippet in all_results:
                if url in ranked_urls:
                    self.url_titles[url] = title
                    self.url_snippets[url] = snippet
            self.target_urls = ranked_urls
            self.start_urls = self.target_urls
            MagicWindow(self, "WebSearch.__init__:exit", outputs={"n_targets": len(self.target_urls)})
        except Exception as e:
            try:
                MagicWindow(self, "WebSearch.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def start_requests(self):
        try:
            MagicWindow(self, "WebSearch.start_requests:entry", inputs={"n_start_urls": len(getattr(self, "start_urls", []))})
        except Exception:
            pass

        for url in self.start_urls:
            yield scrapy.Request(
                url,
                callback=self.parse_page,
                errback=self.parse_error,
                meta={'depth': 1, 'dont_retry': True}
            )

    def universal_page_parser(self, url, html, response=None, use_browser=False):
        try:
            MagicWindow(self, "WebSearch.universal_page_parser:entry", inputs={"url": url, "use_browser": use_browser})
        except Exception:
            pass

        import logging
        logger = logging.getLogger("universal_page_parser")
        text = ""
        tried = []
        youtube_match = re.search(r'(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})', url)
        if youtube_match:
            video_id = youtube_match.group(1)
            try:
                transcript = YouTubeTranscriptApi.get_transcript(video_id)
                text = " ".join(entry['text'] for entry in transcript).strip()
                tried.append("youtube_transcript_api")
                if text:
                    try:
                        MagicWindow(self, "WebSearch.universal_page_parser:youtube:success", inputs={"video_id": video_id, "text_len": len(text)})
                    except Exception:
                        pass
                    return text
            except Exception as e:
                logger.warning(f"YouTube transcript failed: {e}")
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:youtube:error", extra={"exception": str(e)})
                except Exception:
                    pass

        try:
            trafilatura_text = trafilatura.extract(html, include_comments=False, include_tables=True)
            tried.append("trafilatura")
            if trafilatura_text and len(trafilatura_text.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:trafilatura:success", inputs={"text_len": len(trafilatura_text)})
                except Exception:
                    pass
                return trafilatura_text.strip()
        except Exception as e:
            logger.warning(f"trafilatura failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:trafilatura:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            boilerpy_text = extractors.ArticleExtractor().get_content(html)
            tried.append("boilerpy3")
            if boilerpy_text and len(boilerpy_text.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:boilerpy3:success", inputs={"text_len": len(boilerpy_text)})
                except Exception:
                    pass
                return boilerpy_text.strip()
        except Exception as e:
            logger.warning(f"boilerpy3 failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:boilerpy3:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            doc = Document(html)
            soup = BeautifulSoup(doc.summary(), 'html.parser')
            text_readability = cast(Any, soup).get_text(" ", strip=True)
            tried.append("readability-lxml")
            if text_readability and len(text_readability.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:readability:success", inputs={"text_len": len(text_readability)})
                except Exception:
                    pass
                return text_readability.strip()
        except Exception as e:
            logger.warning(f"readability-lxml failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:readability:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            article = Article(url)
            article.set_html(html)
            article.parse()
            text_newspaper = article.text or ""
            tried.append("newspaper3k")
            if text_newspaper and len(text_newspaper.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:newspaper3k:success", inputs={"text_len": len(text_newspaper)})
                except Exception:
                    pass
                return text_newspaper.strip()
        except Exception as e:
            logger.warning(f"newspaper3k failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:newspaper3k:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            goose_text = Goose().extract(raw_html=html).cleaned_text
            tried.append("goose3")
            if goose_text and len(goose_text.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:goose3:success", inputs={"text_len": len(goose_text)})
                except Exception:
                    pass
                return goose_text.strip()
        except Exception as e:
            logger.warning(f"goose3 failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:goose3:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            inscriptis_parsed = inscriptis_text(html)
            tried.append("inscriptis")
            if inscriptis_parsed and len(inscriptis_parsed.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:inscriptis:success", inputs={"text_len": len(inscriptis_parsed)})
                except Exception:
                    pass
                return inscriptis_parsed.strip()
        except Exception as e:
            logger.warning(f"inscriptis failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:inscriptis:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            lxml_tree = lxml_html.fromstring(html)
            lxml_text = " ".join(lxml_tree.xpath('//p//text()'))
            tried.append("lxml <p>")
            if lxml_text and len(lxml_text.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:lxml:success", inputs={"text_len": len(lxml_text)})
                except Exception:
                    pass
                return lxml_text.strip()
        except Exception as e:
            logger.warning(f"lxml <p> failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:lxml:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            soup = BeautifulSoup(html, 'html.parser')
            tags = ['p', 'li', 'span', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']
            bs_text = " ".join([cast(Any, soup).get_text(" ", strip=True) for tag in tags for t in soup.find_all(tag)])
            tried.append("BeautifulSoup all tags")
            if bs_text and len(bs_text.strip()) > 100:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:bs4:success", inputs={"text_len": len(bs_text)})
                except Exception:
                    pass
                return bs_text.strip()
        except Exception as e:
            logger.warning(f"BeautifulSoup all tags failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:bs4:error", extra={"exception": str(e)})
            except Exception:
                pass

        try:
            if url.lower().endswith('.pdf') or (response and 'application/pdf' in response.headers.get('Content-Type', b'').decode(errors='ignore')):
                pdf_text = self.webpage_to_text(url)
                tried.append("pdf")
                if pdf_text and len(pdf_text.strip()) > 100:
                    try:
                        MagicWindow(self, "WebSearch.universal_page_parser:pdf:success", inputs={"text_len": len(pdf_text)})
                    except Exception:
                        pass
                    return pdf_text.strip()
        except Exception as e:
            logger.warning(f"PDF extraction failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:pdf:error", extra={"exception": str(e)})
            except Exception:
                pass

        if use_browser:
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch()
                    page = browser.new_page()
                    page.goto(url, wait_until='networkidle')
                    content = page.content()
                    browser.close()
                soup = BeautifulSoup(content, 'html.parser')
                browser_text = " ".join([cast(Any, soup).get_text(" ", strip=True) for t in soup.find_all(['p', 'li', 'span', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'])])
                tried.append("playwright browser render")
                if browser_text and len(browser_text.strip()) > 100:
                    try:
                        MagicWindow(self, "WebSearch.universal_page_parser:playwright:success", inputs={"text_len": len(browser_text)})
                    except Exception:
                        pass
                    return browser_text.strip()
            except Exception as e:
                logger.warning(f"playwright browser render failed: {e}")
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:playwright:error", extra={"exception": str(e)})
                except Exception:
                    pass

        try:
            soup = BeautifulSoup(html, 'html.parser')
            for script in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form", "input", "button", "svg", "canvas", "iframe", "object", "embed", "img", "video", "audio"]):
                script.decompose()
            visible_text = soupcast(Any, soup).get_text(" ", strip=True)
            tried.append("heuristic visible text")
            if visible_text and len(visible_text.strip()) > 50:
                try:
                    MagicWindow(self, "WebSearch.universal_page_parser:heuristic:success", inputs={"text_len": len(visible_text)})
                except Exception:
                    pass
                return visible_text.strip()
        except Exception as e:
            logger.warning(f"heuristic visible text failed: {e}")
            try:
                MagicWindow(self, "WebSearch.universal_page_parser:heuristic:error", extra={"exception": str(e)})
            except Exception:
                pass

        logger.warning(f"Universal parser failed to extract substantial text from {url}. Tried: {tried}")
        try:
            MagicWindow(self, "WebSearch.universal_page_parser:failed", extra={"tried": tried})
        except Exception:
            pass
        return ""

    def parse_error(self, failure: Failure) -> None:
        try:
            MagicWindow(self, "WebSearch.parse_error:entry", inputs={"url": getattr(failure.request, "url", None)})
        except Exception:
            pass

        url = failure.request.url
        title = self.url_titles.get(url, "")
        snippet = self.url_snippets.get(url, "")
        final_text = f"{title} {snippet}".strip()
        if not final_text:
            return
        h = hash(final_text)
        if h in self.scraped_hashes:
            try:
                MagicWindow(self, "WebSearch.parse_error:duplicate", inputs={"url": url})
            except Exception:
                pass
            return
        self.scraped_hashes.add(h)
        self.scraped_texts.append(final_text)
        try:
            MagicWindow(self, "WebSearch.parse_error:exit", inputs={"url": url})
        except Exception:
            pass

    def parse_page(self, response):
        try:
            MagicWindow(self, "WebSearch.parse_page:entry", inputs={"url": response.url, "depth": response.meta.get('depth', 1)})
        except Exception:
            pass

        page_url = response.url
        if page_url in self.visited_urls:
            try:
                MagicWindow(self, "WebSearch.parse_page:skipping_visited", inputs={"url": page_url})
            except Exception:
                pass
            return
        self.visited_urls.add(page_url)
        depth = response.meta.get('depth', 1)

        snippet = self.url_snippets.get(page_url, "")
        title = self.url_titles.get(page_url, "")

        youtube_match = re.search(r'(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})', page_url)

        def _extract():
            if youtube_match:
                vid = youtube_match.group(1)
                return " ".join(e['text'] for e in YouTubeTranscriptApi.get_transcript(vid)).strip()
            return self.universal_page_parser(page_url, response.text, response)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                final_text = pool.submit(_extract).result(timeout=60)
        except concurrent.futures.TimeoutError:
            final_text = f"{title} {snippet}"
            try:
                MagicWindow(self, "WebSearch.parse_page:timeout", inputs={"url": page_url})
            except Exception:
                pass
        except Exception as e:
            final_text = f"{title} {snippet}"
            try:
                MagicWindow(self, "WebSearch.parse_page:error_extract", extra={"exception": str(e)})
            except Exception:
                pass

        if not final_text or len(final_text.strip()) < len(snippet.strip()):
            final_text = f"{title} {snippet}"

        if not final_text:
            try:
                MagicWindow(self, "WebSearch.parse_page:empty_final_text", inputs={"url": page_url})
            except Exception:
                pass
            return

        h = hash(final_text)
        if h in self.scraped_hashes:
            try:
                MagicWindow(self, "WebSearch.parse_page:duplicate", inputs={"url": page_url})
            except Exception:
                pass
            return
        self.scraped_hashes.add(h)
        self.scraped_texts.append(final_text)

        if depth < self.custom_settings['DEPTH_LIMIT']:
            for link in response.css('a::attr(href)').getall():
                link_url = response.urljoin(link)
                if not self.is_ad_link(link_url):
                    try:
                        MagicWindow(self, "WebSearch.parse_page:enqueue_link", inputs={"from": page_url, "to": link_url})
                    except Exception:
                        pass
                    yield scrapy.Request(
                        link_url,
                        callback=self.parse_page,
                        errback=self.parse_error,
                        meta={'depth': depth + 1, 'playwright': True, 'proxy': 'http://your-proxy:port', 'dont_retry': True}
                    )

    def webpage_to_text(self, url: str) -> str:
        try:
            MagicWindow(self, "WebSearch.webpage_to_text:entry", inputs={"url": url})
        except Exception:
            pass

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
            pdf_path = tmp_pdf.name

        try:
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch()
                    page = browser.new_page()
                    page.goto(url, wait_until='networkidle')
                    page.pdf(path=pdf_path, format="A4", print_background=True)
                    browser.close()
            except Exception as e:
                try:
                    MagicWindow(self, "WebSearch.webpage_to_text:playwright_error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

            text = ""
            doc = fitz.open(pdf_path)
            for page in doc:
                text += page.get_text()
            doc.close()

            try:
                MagicWindow(self, "WebSearch.webpage_to_text:exit", inputs={"url": url, "text_len": len(text)})
            except Exception:
                pass

            return text.strip()

        finally:
            if os.path.exists(pdf_path):
                os.remove(pdf_path)

    def is_ad_link(self, url):
        try:
            MagicWindow(self, "WebSearch.is_ad_link:entry", inputs={"url": url})
        except Exception:
            pass

        ad_keywords = ['advert', 'ads', 'doubleclick', 'sponsor', 'promo']
        result = any(term in url.lower() for term in ad_keywords)

        try:
            MagicWindow(self, "WebSearch.is_ad_link:exit", outputs={"is_ad": result, "url": url})
        except Exception:
            pass
        return result

    def closed(self, reason):
        try:
            MagicWindow(self, "WebSearch.closed:entry", inputs={"reason": reason, "n_scraped": len(self.scraped_texts)})
        except Exception:
            pass

        combined_text = " ".join(self.scraped_texts)
        if not combined_text.strip():
            try:
                MagicWindow(self, "WebSearch.closed:no_content")
            except Exception:
                pass
            self.logger.warning("No content extracted from any URL.")
            return

        chunks = chunk_text_by_context(combined_text, num_chunks=5)

        summary = summarize_relevant_clusters(
            self.query,
            chunks,
            similarity_threshold=None,
            num_clusters=5
        )

        try:
            MagicWindow(self, "WebSearch.closed:summary", outputs={"summary_len": len(summary)})
        except Exception:
            pass

        self.logger.info(f"====== Final Summary ======\n{summary}\n")
        answer_query(query=self.query, context=summary)
        global query_answer
        try:
            MagicWindow(self, "WebSearch.closed:finished", outputs={"query_answer_len": len(query_answer) if isinstance(query_answer, str) else None})
        except Exception:
            pass

    def search_and_rank(self, query):
        try:
            MagicWindow(self, "WebSearch.search_and_rank:entry", inputs={"query": query})
        except Exception:
            pass

        combined = self.combined_search(query)
        try:
            ranked = self.rank_results_with_subgator(query, combined)
            MagicWindow(self, "WebSearch.search_and_rank:exit", outputs={"n_ranked": len(ranked)})
        except Exception as e:
            MagicWindow(self, "WebSearch.search_and_rank:error", extra={"exception": str(e)})
            raise
        return ranked

    def normalize_url(self, url):
        try:
            MagicWindow(self, "WebSearch.normalize_url:entry", inputs={"url": url})
        except Exception:
            pass

        if "resulthunter.com" in url:
            qs = parse_qs(urlparse(url).query)
            if "url" in qs:
                normalized = unquote(qs["url"][0])
                try:
                    MagicWindow(self, "WebSearch.normalize_url:exit", outputs={"normalized": normalized})
                except Exception:
                    pass
                return normalized

        if url.startswith("/videos/watch/"):
            parsed = urlparse(url)
            path_parts = parsed.path.split("/")
            if len(path_parts) >= 3:
                video_id = path_parts[3]
                if len(video_id) >= 11:
                    normalized = f"https://www.youtube.com/watch?v={video_id}"
                    try:
                        MagicWindow(self, "WebSearch.normalize_url:exit", outputs={"normalized": normalized})
                    except Exception:
                        pass
                    return normalized

        normalized = url if url.startswith("http") else f"https://www.resulthunter.com{url}"
        try:
            MagicWindow(self, "WebSearch.normalize_url:exit", outputs={"normalized": normalized})
        except Exception:
            pass
        return normalized

    def duckduckgo_search(self, query, num_results=10):
        try:
            MagicWindow(self, "WebSearch.duckduckgo_search:entry", inputs={"query": query, "num_results": num_results})
        except Exception:
            pass

        encoded_query = quote(query)
        search_url = f"https://html.duckduckgo.com/html/?q={encoded_query}"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/91.0.4472.124 Safari/537.36"
            )
        }

        try:
            response = requests.get(search_url, headers=headers, timeout=10)
            response.raise_for_status()
        except requests.RequestException as e:
            MagicWindow(self, "WebSearch.duckduckgo_search:error", extra={"exception": str(e)})
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        results = []

        for result in soup.find_all("div", class_="result__body", limit=num_results):
            link_tag = result.find("a", class_="result__a")
            snippet_tag = result.find("a", class_="result__snippet")
            if link_tag and link_tag.get("href"):
                title = link_tag.get_text(strip=True)
                url = link_tag["href"]
                snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
                results.append((title, url, snippet))

        try:
            MagicWindow(self, "WebSearch.duckduckgo_search:exit", outputs={"n_results": len(results)})
        except Exception:
            pass
        return results

    def resulthunter_search(self, query, num_results=10):
        try:
            MagicWindow(self, "WebSearch.resulthunter_search:entry", inputs={"query": query, "num_results": num_results})
        except Exception:
            pass

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
        }
        encoded_query = quote(query)
        url = f"https://www.resulthunter.com/search?q={encoded_query}"
        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
        except requests.RequestException as e:
            MagicWindow(self, "WebSearch.resulthunter_search:error", extra={"exception": str(e)})
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        results = []

        for result in soup.find_all('div', class_='web-result')[:num_results]:
            link_tag = result.find('a', href=True)
            snippet_tag = result.find('p', class_='web-result-desc')
            if link_tag:
                title = link_tag.get_text(strip=True)
                link = link_tag['href']
                snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
                results.append((title, link, snippet))

        try:
            MagicWindow(self, "WebSearch.resulthunter_search:exit", outputs={"n_results": len(results)})
        except Exception:
            pass
        return results

    def combined_search(self, query, num_results=50):
        try:
            MagicWindow(self, "WebSearch.combined_search:entry", inputs={"query": query, "num_results": num_results})
        except Exception:
            pass

        results = self.duckduckgo_search(query, num_results) + self.resulthunter_search(query, num_results)
        seen = set()
        deduped_results = []
        for title, url, snippet in results:
            norm_url = self.normalize_url(url)
            if norm_url not in seen:
                seen.add(norm_url)
                deduped_results.append((title, norm_url, snippet))

        try:
            MagicWindow(self, "WebSearch.combined_search:exit", outputs={"n_results": len(deduped_results)})
        except Exception:
            pass
        return deduped_results

    def rank_results_with_subgator(self, query, results, top_k: int = 3):
        try:
            MagicWindow(self, "WebSearch.rank_results_with_subgator:entry", inputs={"query": query, "n_results": len(results), "top_k": top_k})
        except Exception:
            pass

        if not results:
            MagicWindow(self, "WebSearch.rank_results_with_subgator:empty_results")
            return []

        titles = [r[0] for r in results]
        urls = [r[1] for r in results]
        snippets = [r[2] for r in results]

        combined_pages = [
            f"{titles[i]} {snippets[i]}" if snippets[i] else titles[i]
            for i in range(len(results))
        ]

        texts = [query] + combined_pages
        try:
            embeddings = SUBGATOR.embed(texts, submodule="embedder.default")  # torch.Tensor (N, H)
        except Exception as e:
            MagicWindow(self, "WebSearch.rank_results_with_subgator:embed_error", extra={"exception": str(e)})
            raise

        if not torch.is_tensor(embeddings):
            embeddings = torch.tensor(embeddings)

        query_emb = embeddings[0]
        page_embs = embeddings[1:]

        if page_embs.numel() == 0:
            MagicWindow(self, "WebSearch.rank_results_with_subgator:no_page_embs")
            return []

        q_exp = query_emb.unsqueeze(0).expand(page_embs.size(0), -1)
        sim_scores = F.cosine_similarity(q_exp, page_embs, dim=-1)

        k = min(top_k, len(results))
        topk_vals, topk_idxs = torch.topk(sim_scores, k=k)
        top_indices = topk_idxs.tolist()
        top_urls = [urls[i] for i in top_indices]

        try:
            MagicWindow(self, "WebSearch.rank_results_with_subgator:exit", outputs={"top_urls": top_urls, "sim_scores_sample": topk_vals[:3].tolist()})
        except Exception:
            pass

        return top_urls


def chunk_text_by_context(text, num_chunks=50):
    try:
        MagicWindow(None, "chunk_text_by_context:entry", inputs={"text_len": len(text.split()), "num_chunks": num_chunks})
    except Exception:
        pass

    sentences = sent_tokenize(text)
    if not sentences:
        try:
            MagicWindow(None, "chunk_text_by_context:exit", outputs={"n_chunks": 0})
        except Exception:
            pass
        return []

    embeddings_t = SUBGATOR.embed(sentences, submodule="embedder.default")
    if torch.is_tensor(embeddings_t):
        embeddings = embeddings_t.detach().cpu().numpy()
    else:
        embeddings = np.asarray(embeddings_t)

    n_samples, n_features = embeddings.shape
    desired = num_chunks
    n_components = max(1, min(desired, n_samples, n_features))

    # PCA reduction (scikit-learn expects numpy)
    reduced = PCA(n_components=n_components).fit_transform(embeddings)

    k = min(num_chunks, n_samples)
    if k <= 0:
        try:
            MagicWindow(None, "chunk_text_by_context:exit", outputs={"n_chunks": 1})
        except Exception:
            pass
        return [" ".join(sentences)]

    clustering = AgglomerativeClustering(n_clusters=k)
    labels = clustering.fit_predict(reduced)

    chunks = {}
    for sent, lbl in zip(sentences, labels):
        chunks.setdefault(lbl, []).append(sent)

    out = [" ".join(chunks[i]) for i in sorted(chunks.keys())]
    try:
        MagicWindow(None, "chunk_text_by_context:exit", outputs={"n_chunks": len(out)})
    except Exception:
        pass
    return out


def safe_summarize_iterative(text: str,
                             max_length: int = 500,
                             min_length: int = 400,
                             overlap: int = 100) -> str:
    try:
        MagicWindow(None, "safe_summarize_iterative:entry", inputs={"text_len": len(text.split()), "max_length": max_length})
    except Exception:
        pass

    MAX_MODEL_TOKENS = 1024
    WORD_COUNT_THRESHOLD = max_length

    if len(text.split()) <= WORD_COUNT_THRESHOLD:
        try:
            MagicWindow(None, "safe_summarize_iterative:exit", outputs={"returned_original": True})
        except Exception:
            pass
        return text

    from collections import deque
    queue = deque([text])
    summaries = []

    try:
        while queue:
            current = queue.popleft()
            if len(current.split()) <= WORD_COUNT_THRESHOLD:
                summaries.append(current)
                continue

            tokens = TOKENIZER.encode(current, add_special_tokens=False)
            if len(tokens) <= MAX_MODEL_TOKENS:
                try:
                    s = SUBGATOR.summarize(current, submodule="summarizer.default", max_length=max_length, min_length=min_length)
                except Exception:
                    s = current
                summaries.append(s)
                continue

            sentences = sent_tokenize(current)
            if len(sentences) > 1:
                mid = len(sentences) // 2
                queue.append(" ".join(sentences[:mid]))
                queue.append(" ".join(sentences[mid:]))
            else:
                start = 0
                while start < len(tokens):
                    end = min(start + MAX_MODEL_TOKENS, len(tokens))
                    chunk_tokens = tokens[start:end]
                    chunk_text = TOKENIZER.decode(chunk_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                    queue.append(chunk_text)
                    if end == len(tokens):
                        break
                    start = end - overlap
    except Exception as e:
        try:
            MagicWindow(None, "safe_summarize_iterative:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

    combined = " ".join(summaries)
    try:
        MagicWindow(None, "safe_summarize_iterative:exit", outputs={"combined_len": len(combined.split())})
    except Exception:
        pass
    return combined


def safe_summarize(text: str,
                   max_length: int = 250,
                   min_length: int = 50,
                   overlap: int = 50,
                   depth: int = 0,
                   max_depth: int = 25) -> str:
    try:
        MagicWindow(None, "safe_summarize:entry", inputs={"text_len": len(text.split()), "depth": depth})
    except Exception:
        pass

    MAX_MODEL_TOKENS = 1024
    WORD_COUNT_THRESHOLD = max_length

    if depth > max_depth:
        try:
            MagicWindow(None, "safe_summarize:max_depth_reached", inputs={"depth": depth})
        except Exception:
            pass
        return safe_summarize_iterative(text, max_length, min_length, overlap)

    if len(text.split()) <= WORD_COUNT_THRESHOLD:
        try:
            MagicWindow(None, "safe_summarize:exit", outputs={"returned_original": True})
        except Exception:
            pass
        return text

    tokens = TOKENIZER.encode(text, add_special_tokens=False)
    if len(tokens) <= MAX_MODEL_TOKENS:
        try:
            return SUBGATOR.summarize(text, submodule="summarizer.default", max_length=max_length, min_length=min_length)
        except Exception:
            try:
                MagicWindow(None, "safe_summarize:model_summarize_failed", extra={"note": "falling back to original"})
            except Exception:
                pass
            return text

    sentences = sent_tokenize(text)
    if len(sentences) > 1:
        mid = len(sentences) // 2
        first_half = " ".join(sentences[:mid])
        second_half = " ".join(sentences[mid:])

        try:
            summary1 = safe_summarize(first_half, max_length, min_length, overlap, depth + 1, max_depth)
            summary2 = safe_summarize(second_half, max_length, min_length, overlap, depth + 1, max_depth)
            combined = f"{summary1} {summary2}"
            result = safe_summarize(combined, max_length, min_length, overlap, depth + 1, max_depth)
            try:
                MagicWindow(None, "safe_summarize:exit", outputs={"summary_len": len(result.split())})
            except Exception:
                pass
            return result
        except RecursionError:
            try:
                MagicWindow(None, "safe_summarize:recursion_error", extra={"note": "switching to iterative"})
            except Exception:
                pass
            return safe_summarize_iterative(text, max_length, min_length, overlap)
    else:
        chunks = []
        start = 0
        try:
            while start < len(tokens):
                end = min(start + MAX_MODEL_TOKENS, len(tokens))
                chunk_tokens = tokens[start:end]
                chunk_text = TOKENIZER.decode(chunk_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                chunks.append(chunk_text)
                if end == len(tokens):
                    break
                start = end - overlap
        except Exception as e:
            try:
                MagicWindow(None, "safe_summarize:token_chunking_error", extra={"exception": str(e)})
            except Exception:
                pass
            return text

        chunk_summaries = []
        for chunk in chunks:
            if len(chunk.split()) <= WORD_COUNT_THRESHOLD:
                chunk_summaries.append(chunk)
            else:
                try:
                    cs = SUBGATOR.summarize(chunk, submodule="summarizer.default", max_length=max_length, min_length=min_length)
                except Exception:
                    cs = chunk
                chunk_summaries.append(cs)

        combined = " ".join(chunk_summaries)
        try:
            result = safe_summarize(combined, max_length, min_length, overlap, depth + 1, max_depth)
            MagicWindow(None, "safe_summarize:exit", outputs={"summary_len": len(result.split())})
        except RecursionError:
            try:
                MagicWindow(None, "safe_summarize:recursion_error_iterative", extra={"note": "returning combined"})
            except Exception:
                pass
            return combined
        except Exception as e:
            try:
                MagicWindow(None, "safe_summarize:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
        return result


def summarize_relevant_clusters(input_query, texts, similarity_threshold=None, num_clusters=200):
    try:
        MagicWindow(None, "summarize_relevant_clusters:entry", inputs={"query_len": len(input_query.split()), "n_texts": len(texts), "num_clusters": num_clusters})
    except Exception:
        pass

    embeddings_t = SUBGATOR.embed(texts, submodule="embedder.default")
    if torch.is_tensor(embeddings_t):
        embeddings = embeddings_t.detach().cpu().numpy()
        embeddings_tensor = embeddings_t
    else:
        embeddings = np.asarray(embeddings_t)
        embeddings_tensor = torch.tensor(embeddings)

    # compute similarity matrix with torch
    sim_matrix = util.pytorch_cos_sim(embeddings_tensor, embeddings_tensor)

    if similarity_threshold is None:
        upper_tri_indices = torch.triu_indices(sim_matrix.size(0), sim_matrix.size(1), offset=1)
        if upper_tri_indices.size(1) == 0:
            similarity_threshold = 0.0
        else:
            similarities = sim_matrix[upper_tri_indices[0], upper_tri_indices[1]]
            similarity_threshold = similarities.mean().item()

    try:
        MagicWindow(None, "summarize_relevant_clusters:threshold_computed", inputs={"similarity_threshold": similarity_threshold})
    except Exception:
        pass

    keep_indices = []
    for i in range(len(texts)):
        if not any(sim_matrix[i][j] > similarity_threshold for j in keep_indices):
            keep_indices.append(i)

    dedup_texts = [texts[i] for i in keep_indices]
    if not dedup_texts:
        try:
            MagicWindow(None, "summarize_relevant_clusters:exit", outputs={"n_clusters": 0})
        except Exception:
            pass
        return []

    dedup_embeddings = embeddings[np.array(keep_indices)]
    kmeans = KMeans(n_clusters=min(num_clusters, len(dedup_texts)), random_state=0)
    labels = kmeans.fit_predict(dedup_embeddings)

    clusters = {}
    for idx, lbl in enumerate(labels):
        clusters.setdefault(lbl, []).append(dedup_texts[idx])

    doc = NLP(input_query)
    keywords = {token.lemma_.lower() for token in doc if token.pos_ in ("NOUN", "VERB")}

    def is_cluster_relevant(cluster_texts):
        joined = " ".join(cluster_texts).lower()
        return any(k in joined for k in keywords)

    relevant_clusters = [c for c in clusters.values() if is_cluster_relevant(c)]
    if not relevant_clusters:
        relevant_clusters = list(clusters.values())

    cluster_summaries = []
    for cluster in relevant_clusters:
        combined_text = " ".join(cluster)
        try:
            cluster_summary = safe_summarize(combined_text)
        except Exception:
            cluster_summary = combined_text
        cluster_summaries.append(cluster_summary)

    final_text = " ".join(cluster_summaries)
    final_summary = safe_summarize(final_text)

    try:
        MagicWindow(None, "summarize_relevant_clusters:exit", outputs={"final_summary_len": len(final_summary.split())})
    except Exception:
        pass
    return [final_summary]


def answer_query(query, context):
    try:
        MagicWindow(None, "answer_query:entry", inputs={"query_len": len(query.split()), "context_len": (len(context) if isinstance(context, str) else sum(len(c) for c in context))})
    except Exception:
        pass

    if isinstance(context, list):
        context = " ".join(context)
    qa_out = SUBGATOR.answer(query, context, submodule="qa.default")
    answer_text = qa_out.get("answer", "")
    global query_answer
    query_answer = answer_text

    try:
        MagicWindow(None, "answer_query:exit", outputs={"answer_len": len(answer_text.split())})
    except Exception:
        pass
    return answer_text


def _crawl(query, conn):
    try:
        MagicWindow(None, "_crawl:entry", inputs={"query": query})
    except Exception:
        pass

    process = CrawlerProcess(get_project_settings())
    process.crawl(WebSearch, query=query)
    process.start()  # blocks until crawl is finished
    try:
        conn.send(query_answer)
        try:
            MagicWindow(None, "_crawl:exit", outputs={"sent_back": True})
        except Exception:
            pass
    except Exception as e:
        try:
            MagicWindow(None, "_crawl:error", extra={"exception": str(e)})
        except Exception:
            pass
    finally:
        conn.close()


def search_web(query: str, deep_search: bool = False):
    try:
        MagicWindow(None, "search_web:entry", inputs={"query": query, "deep_search": deep_search})
    except Exception:
        pass

    if not deep_search:
        spider = WebSearch(query=query)
        deduped = spider.combined_search(query)
        top_urls = spider.rank_results_with_subgator(query, deduped, top_k=3)

        texts = []
        for title, url, snippet in deduped:
            if url in top_urls:
                texts.append(f"{title} {snippet}".strip())

        result = " ".join(texts) if texts else ""
        try:
            MagicWindow(None, "search_web:exit_shallow", outputs={"result_len": len(result.split()), "n_top_urls": len(top_urls)})
        except Exception:
            pass
        return result

    # deep_search == True
    parent_conn, child_conn = Pipe()
    p = Process(target=_crawl, args=(query, child_conn))
    p.start()
    child_conn.close()

    try:
        retrieved = parent_conn.recv()
    except EOFError:
        retrieved = None
    finally:
        p.join()
        parent_conn.close()

    if not retrieved:
        try:
            MagicWindow(None, "search_web:deep_failed", extra={"note": "no_result"})
        except Exception:
            pass
        return "Web Search is currently unavailable—please check your internet connection."

    try:
        MagicWindow(None, "search_web:exit_deep", outputs={"retrieved_len": (len(retrieved.split()) if isinstance(retrieved, str) else None)})
    except Exception:
        pass
    return retrieved


def generate_search_subqueries(
    prompt: str,
    min_queries: int = 1,
    max_queries: int = 10,
    timeout: float = 60.0
) -> List[Dict[str, str]]:
    try:
        MagicWindow(None, "generate_search_subqueries:entry", inputs={"prompt_len": len(prompt.split()), "min": min_queries, "max": max_queries})
    except Exception:
        pass

    system_instruction = (
        "You are an expert assistant that creates between "
        f"{min_queries} and {max_queries} web search subqueries to best address a user question.\n"
        "Provide only the JSON list in your response. Do not include any explanatory text.\n\n"
        "Example:\n"
        "Input: \"What are the health benefits of Mediterranean diet?\"\n"
        "Output: [\n"
        "  {\"query\": \"Mediterranean diet clinical study meta-analysis health benefits\", \"description\": \"To collect peer-reviewed studies summarizing health outcomes.\"},\n"
        "  {\"query\": \"Mediterranean diet typical meal components nutritional value\", \"description\": \"To list key foods and their nutrients.\"},\n"
        "  {\"query\": \"long-term effects Mediterranean diet cardiovascular health\", \"description\": \"To find data on heart-related benefits over time.\"}\n"
        "]\n\n"
        "Now, given the user prompt below, generate the list of subqueries in JSON format."
    )
    full_prompt = f"{system_instruction}\nUser Prompt: {prompt}"

    sg = SUBGATOR
    raw = sg.generate(full_prompt, submodule="llama.toolreasoning", timeout=timeout, max_new_tokens=256, temperature=0.2)
    try:
        MagicWindow(None, "generate_search_subqueries:raw_received", inputs={"raw_len": len(raw) if isinstance(raw, str) else None})
    except Exception:
        pass

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        try:
            MagicWindow(None, "generate_search_subqueries:parse_error", extra={"raw": raw[:200]})
        except Exception:
            pass
        raise ValueError(f"Failed to parse JSON from model response: {raw!r}")

    if isinstance(parsed, list):
        subqueries = parsed
    elif isinstance(parsed, dict):
        if "subqueries" in parsed and isinstance(parsed["subqueries"], list):
            subqueries = parsed["subqueries"]
        elif "queries" in parsed and isinstance(parsed["queries"], list):
            subqueries = parsed["queries"]
        else:
            try:
                MagicWindow(None, "generate_search_subqueries:invalid_dict", extra={"keys": list(parsed.keys())})
            except Exception:
                pass
            raise ValueError(f"Expected dict with 'subqueries' or 'queries', got keys: {list(parsed)}")
    else:
        try:
            MagicWindow(None, "generate_search_subqueries:invalid_type", extra={"type": type(parsed).__name__})
        except Exception:
            pass
        raise ValueError(f"Expected JSON list or dict, got {type(parsed).__name__!r}")

    if len(subqueries) < min_queries:
        try:
            MagicWindow(None, "generate_search_subqueries:too_few", extra={"received": len(subqueries)})
        except Exception:
            pass
        raise ValueError(f"Expected at least {min_queries} subqueries, but got {len(subqueries)}.")

    for idx, item in enumerate(subqueries, start=1):
        if not isinstance(item, dict):
            try:
                MagicWindow(None, "generate_search_subqueries:bad_entry", extra={"idx": idx, "type": type(item).__name__})
            except Exception:
                pass
            raise ValueError(f"Entry #{idx} should be a dict, got {type(item).__name__}")
        if "query" not in item or "description" not in item:
            try:
                MagicWindow(None, "generate_search_subqueries:missing_keys", extra={"idx": idx, "item": item})
            except Exception:
                pass
            raise ValueError(f"Entry #{idx} missing 'query' or 'description': {item!r}")

    try:
        MagicWindow(None, "generate_search_subqueries:exit", outputs={"n_subqueries": len(subqueries)})
    except Exception:
        pass
    return subqueries


def generate_knowledge_from_web(
    user_prompt: str,
    min_queries: int = 1,
    max_queries: int = 10,
    deep_search: bool = True,
    timeout: float = 60.0
) -> str:
    try:
        MagicWindow(None, "generate_knowledge_from_web:entry", inputs={"prompt_len": len(user_prompt.split()), "deep_search": deep_search})
    except Exception:
        pass

    subqueries = generate_search_subqueries(user_prompt, min_queries, max_queries)

    search_results = []
    for sq in subqueries:
        raw = search_web(sq["query"], deep_search=deep_search)
        search_results.append({
            "query": sq["query"],
            "description": sq["description"],
            "result": raw
        })
        try:
            MagicWindow(None, "generate_knowledge_from_web:collected_result", inputs={"sq": sq["query"], "result_len": len(raw.split()) if isinstance(raw, str) else None})
        except Exception:
            pass

    system_instruction = """
You are an expert assistant that reads raw web search results and extracts the essential knowledge
needed to answer the user's question. You must output **only** a JSON object with a single field
"knowledge", whose value is a concise synthesis of all the provided results.
"""
    full_prompt = (
        system_instruction.strip()
        + "\n\nUser Prompt: " + user_prompt
        + "\n\nWeb Search Results:\n"
        + json.dumps(search_results, indent=2)
    )

    try:
        MagicWindow(None, "generate_knowledge_from_web:calling_model", inputs={"n_results": len(search_results)})
    except Exception:
        pass

    sg = SUBGATOR
    raw = sg.generate(full_prompt, submodule="llama.toolreasoning", timeout=timeout, max_new_tokens=256, temperature=0.2)

    try:
        MagicWindow(None, "generate_knowledge_from_web:raw_received", inputs={"raw_len": len(raw) if isinstance(raw, str) else None})
    except Exception:
        pass

    try:
        out_obj = json.loads(raw)
    except json.JSONDecodeError:
        try:
            MagicWindow(None, "generate_knowledge_from_web:parse_error", extra={"raw": raw[:200]})
        except Exception:
            pass
        raise ValueError(f"Could not parse JSON:\n{raw}")

    if "knowledge" not in out_obj:
        try:
            MagicWindow(None, "generate_knowledge_from_web:missing_key", extra={"keys": list(out_obj.keys())})
        except Exception:
            pass
        raise ValueError(f"Missing 'knowledge' key in:\n{raw}")

    try:
        MagicWindow(None, "generate_knowledge_from_web:exit", outputs={"knowledge_len": len(out_obj["knowledge"].split())})
    except Exception:
        pass
    return out_obj["knowledge"]


def generate_knowledge(
    query: str,
    deep_search: bool = True
) -> str:
    try:
        MagicWindow(None, "generate_knowledge:entry", inputs={"query_len": len(query.split()), "deep_search": deep_search})
    except Exception:
        pass

    result = generate_knowledge_from_web(
        user_prompt=query,
        min_queries=1,
        max_queries=3,
        deep_search=deep_search
    )

    try:
        MagicWindow(None, "generate_knowledge:exit", outputs={"result_len": len(result.split()) if isinstance(result, str) else None})
    except Exception:
        pass
    return result


def _worker_func(queue, query, deep_search):
    try:
        MagicWindow(None, "_worker_func:entry", inputs={"query": query, "deep_search": deep_search})
    except Exception:
        pass

    try:
        result = generate_knowledge(query, deep_search=deep_search)
    except Exception as e:
        result = None
        try:
            MagicWindow(None, "_worker_func:error", extra={"exception": str(e)})
        except Exception:
            pass
    queue.put(result)
    try:
        MagicWindow(None, "_worker_func:exit", outputs={"result_present": result is not None})
    except Exception:
        pass

def generate_knowledge_with_timeout(
    query: str,
    time_limit: float,
    deep_search: bool = True
) -> Optional[str]:
    try:
        MagicWindow(None, "generate_knowledge_with_timeout:entry", inputs={
            "query_len": len(query.split()) if isinstance(query, str) else None,
            "time_limit": time_limit,
            "deep_search": deep_search
        })
    except Exception:
        pass

    queue: mp.Queue = mp.Queue()
    proc = mp.Process(
        target=_worker_func,
        args=(queue, query, deep_search)
    )

    try:
        proc.start()
        try:
            MagicWindow(None, "generate_knowledge_with_timeout:process_started", inputs={"pid": getattr(proc, "pid", None)})
        except Exception:
            pass

        proc.join(time_limit)

        if proc.is_alive():
            try:
                MagicWindow(None, "generate_knowledge_with_timeout:timeout", inputs={"time_limit": time_limit})
            except Exception:
                pass
            proc.terminate()
            proc.join()
            try:
                MagicWindow(None, "generate_knowledge_with_timeout:terminated", inputs={"pid": getattr(proc, "pid", None)})
            except Exception:
                pass
            return None

        try:
            val = queue.get_nowait()
            try:
                MagicWindow(None, "generate_knowledge_with_timeout:exit", outputs={"result_present": val is not None, "result_len": len(val.split()) if isinstance(val, str) else None})
            except Exception:
                pass
            return val
        except Exception:
            try:
                MagicWindow(None, "generate_knowledge_with_timeout:no_result_in_queue")
            except Exception:
                pass
            return None
    except Exception as e:
        try:
            MagicWindow(None, "generate_knowledge_with_timeout:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


def infer_actions(prompt):
    try:
        MagicWindow(None, "infer_actions:entry", inputs={"prompt_len": len(prompt.split()) if isinstance(prompt, str) else None})
    except Exception:
        pass

    system_instruction = """
    You are ActionGPT, an advanced decision-making AI responsible for selecting the best course of action based on user input.

    - You will receive conversation history and context.
    - You will receive a list of available actions; each action has a command_name, command_description, command_text.
    - Identify if a direct **command** has been given.
    - If a command is identified or action is required, determine for each:
      - **Command Name** (which action to execute).
      - **Action Type** (command, retrieval, None).
      - **command_description**: what the command needs to do, in natural language.
      - **command_text**: the exact text from the user’s input that invoked this command.
    - Apart from identifying commands you will determine if the available context, knowledge, or personal data for both bot and user is **sufficient to answer** without external retrieval.
    - If additional information is required, decide **which memory trees to access**:
      - `KnowledgeTree`: Stores facts, theories, and advice. Can perform **web searches** if necessary.
      - `ProfileTree`: 
        - `user_profile`: Stores **user-specific behavioral traits, preferences, and opinions**.
        - `bot_profile`: Stores **bot’s own learned behaviors, tendencies, and response patterns**.
    - You may select **multiple actions and memory retrievals** if necessary.
    - If no commands are detected and no additional information is needed, respond with `"type": "None"`.

    Return your response in **strict JSON format**, containing a structured list of actions.

    ---
    ### **Examples**

    #### **Example 1: Executing a function with description & text**
    **User:** "Remind me to take my medication at 8 PM."  
    **ActionGPT Response:**
    ```json
    {
      "actions": [
        {
          "type": "command",
          "command_name": "set_reminder",
          "command_description": "Schedule a reminder for taking medication",
          "command_text": "Remind me to take my medication at 8 PM."
        }
      ]
    }
    ```

    #### **Example 2: No actions required**
    **User:** "(time:12:46pm) What time is it?"  
    **ActionGPT Response:**
    ```json
    {
      "actions": [
        {
          "type": "None"
        }
      ]
    }
    ```

    #### **Example 3: Retrieval from ProfileTree**
    **User:** "Do I prefer coffee or tea?"  
    **ActionGPT Response:**
    ```json
    {
      "actions": [
        {
          "type": "retrieval",
          "source": "ProfileTree",
          "profile": "user_profile",
          "query": "user's preference between coffee and tea"
        }
      ]
    }
    ```

    #### **Example 4: Retrieval from KnowledgeTree**
    **User:** "What are the health benefits of meditation?"  
    **ActionGPT Response:**
    ```json
    {
      "actions": [
        {
          "type": "retrieval",
          "source": "KnowledgeTree",
          "query": "health benefits of meditation"
        }
      ]
    }
    ```

    #### **Example 6: Multiple actions**
    **User:** "Book a flight to Tokyo next weekend, and remind me to pack my passport. Also, find out the best tourist spots there."  
    **ActionGPT Response:**
    ```json
    {
      "actions": [
        {
          "type": "command",
          "command_name": "book_flight",
          "command_description": "Book an airline ticket to Tokyo for next weekend",
          "command_text": "Book a flight to Tokyo next weekend"
        },
        {
          "type": "command",
          "command_name": "set_reminder",
          "command_description": "Set a reminder to pack passport one day before departure",
          "command_text": "remind me to pack my passport"
        },
        {
          "type": "retrieval",
          "source": "KnowledgeTree",
          "query": "top tourist attractions in Tokyo"
        }
      ]
    }
    ```

    **Now, analyze the user input and determine the appropriate actions. Respond only in JSON format.**
    """

    full_prompt = (
            system_instruction.strip()
            + "\n\nUser Prompt: " + prompt
    )

    sg = SUBGATOR
    try:
        raw = sg.generate(full_prompt, submodule="llama.toolreasoning", timeout=timeout, max_new_tokens=256, temperature=0.2)
        try:
            MagicWindow(None, "infer_actions:raw_received", inputs={"raw_len": len(raw) if isinstance(raw, str) else None})
        except Exception:
            pass
    except Exception as e:
        try:
            MagicWindow(None, "infer_actions:model_error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

    try:
        match = re.search(r"(\{.*})", raw, re.DOTALL)
        if not match:
            try:
                MagicWindow(None, "infer_actions:no_json_match", extra={"raw_snippet": (raw[:300] if isinstance(raw, str) else None)})
            except Exception:
                pass
            raise ValueError(f"No JSON object found in model output: {raw!r}")

        json_str = match.group(1)

        try:
            actions = json.loads(json_str)
            try:
                MagicWindow(None, "infer_actions:parsed", outputs={"actions_count": len(actions.get("actions", [])) if isinstance(actions, dict) and "actions" in actions else None})
            except Exception:
                pass
        except json.JSONDecodeError as e:
            try:
                MagicWindow(None, "infer_actions:parse_error", extra={"error": str(e), "json_snippet": json_str[:300]})
            except Exception:
                pass
            raise ValueError(f"Failed to parse JSON: {e.msg}\nExtracted text: {json_str!r}") from e

        if "actions" not in actions or not isinstance(actions["actions"], list):
            try:
                MagicWindow(None, "infer_actions:invalid_structure", extra={"actions_keys": list(actions.keys()) if isinstance(actions, dict) else None})
            except Exception:
                pass
            raise ValueError(f"JSON found but invalid format (no 'actions' list): {actions!r}")

        try:
            MagicWindow(None, "infer_actions:exit", outputs={"actions_len": len(actions["actions"])})
        except Exception:
            pass
        return actions

    except Exception:
        raise


def infer_command(prompt_payload):
    try:
        MagicWindow(None, "infer_command:entry", inputs={
            "input_text_len": len(prompt_payload.get('input_text', "")) if isinstance(prompt_payload, dict) else None,
            "n_available_commands": len(prompt_payload.get('available_commands', [])) if isinstance(prompt_payload, dict) else None
        })
    except Exception:
        pass

    extended_commands = prompt_payload['available_commands'] + [
        {
            'name': 'no_command',
            'description': ['When no other available commands match the user request'],
            'action': None,
            'type': 'command'
        },
        {
            'name': 'control_device',
            'description': ['Direct control of the current device via pyautogui; instruction provided in `parameters.instruction`'],
            'action': None,
            'type': 'command'
        }
    ]
    payload = {
        'available_commands': extended_commands,
        'input_text': prompt_payload['input_text']
    }

    system_instruction = """
You are ActionGPT, an advanced decision-making AI. Given a list of available commands and user input, select all relevant commands to execute.

- Two special commands are always included:
  • `no_command`: use when you are not 100% certain any other command applies.
  • `control_device`: direct control via pyautogui; use `parameters.instruction` with plain text actions.

- Input JSON has:
  1. `available_commands`: list of commands with fields `name`, `description`, `action`, `type`.
  2. `input_text`: the user’s original text.

For each relevant command:
- Include its `command_name`.
- Extract any parameters from `input_text`.
- Return an array `commands` of objects, each with `command_name` and `parameters`.

Return strictly JSON, no extra text.

### Example: Multiple commands with fallbacks
Input:
```json
{
  "available_commands": [
    {"name":"play_song","description":["Play the given song"],"action":...,"type":"command"},
    {"name":"record_video","description":["Record a TikTok video"],"action":...,"type":"command"}
  ],
  "input_text": "Play my favorite song and record a TikTok"
}
Response:

json
Copy code
{
  "commands": [
    {"command_name":"play_song","parameters":{"song":"my favorite song"}},
    {"command_name":"record_video","parameters":{}},
    {"command_name":"no_command","parameters":{}}
  ]
}
Now process the payload:

json
Copy code
%s
```"""

    try:
        payload_str = json.dumps(payload)
    except Exception:
        payload_str = str(payload)

    full_prompt = (
            system_instruction.strip()
            + "\n\nPayload: " + payload_str
    )

    sg = SUBGATOR
    try:
        raw = sg.generate(full_prompt, submodule="llama.toolreasoning", timeout=timeout, max_new_tokens=256,
                          temperature=0.2)
        try:
            MagicWindow(None, "infer_command:raw_received", inputs={"raw_len": len(raw) if isinstance(raw, str) else None})
        except Exception:
            pass
    except Exception as e:
        try:
            MagicWindow(None, "infer_command:model_error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

    match = re.search(r"(\{.*})", raw, re.DOTALL)
    if not match:
        try:
            MagicWindow(None, "infer_command:no_json_match", extra={"raw_snippet": (raw[:300] if isinstance(raw, str) else None)})
        except Exception:
            pass
        raise ValueError(f"No JSON found in model output: {raw!r}")
    json_str = match.group(1)
    try:
        choice = json.loads(json_str)
        try:
            MagicWindow(None, "infer_command:parsed", outputs={"commands_count": len(choice.get("commands", [])) if isinstance(choice, dict) else None})
        except Exception:
            pass
    except json.JSONDecodeError as e:
        try:
            MagicWindow(None, "infer_command:parse_error", extra={"error": str(e), "json_snippet": json_str[:300]})
        except Exception:
            pass
        raise ValueError(
            f"Failed to parse JSON: {e.msg}\nExtracted: {json_str!r}"
        )
    try:
        MagicWindow(None, "infer_command:exit", outputs={"commands_count": len(choice.get("commands", [])) if isinstance(choice, dict) else None})
    except Exception:
        pass
    return choice


def get_location_string():
    try:
        MagicWindow(None, "get_location_string:entry")
    except Exception:
        pass

    try:
        g = geocoder.ip('me')
        city = g.city or "UnknownCity"
        state = g.state or "UnknownState"
        country = g.country or "UnknownCountry"
        loc = f"{city}/{state}/{country}"
        try:
            MagicWindow(None, "get_location_string:exit", outputs={"location": loc})
        except Exception:
            pass
        return loc
    except Exception as e:
        try:
            MagicWindow(None, "get_location_string:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


def get_time_string():
    try:
        MagicWindow(None, "get_time_string:entry")
    except Exception:
        pass

    now = datetime.now()
    date_str = now.strftime("%d/%m/%Y")
    time_str = now.strftime("%I:%M:%S/%p").lower()  # Lowercase am/pm
    out = f"{date_str}\n{time_str}"
    try:
        MagicWindow(None, "get_time_string:exit", outputs={"time_string": out})
    except Exception:
        pass
    return out

'''Command Utilities'''

def create_folder(path):
    try:
        MagicWindow(None, "create_folder:entry", inputs={"path": path})
    except Exception:
        pass
    if not os.path.exists(path):
        os.makedirs(path)
    try:
        MagicWindow(None, "create_folder:exit", outputs={"created": True, "path": path})
    except Exception:
        pass


def record_event(event_type, event_details, command_actions, start_time):
    try:
        MagicWindow(None, "record_event:entry", inputs={"event_type": event_type, "start_time": start_time})
    except Exception:
        pass
    elapsed_time = time.time() - start_time
    command_actions.append({
        "time": elapsed_time,
        "event": event_type,
        **event_details
    })
    try:
        MagicWindow(None, "record_event:exit", outputs={"elapsed_time": elapsed_time, "event_type": event_type})
    except Exception:
        pass


def is_desktop_active():
    try:
        MagicWindow(None, "is_desktop_active:entry")
    except Exception:
        pass
    desktop_hwnd = win32gui.GetDesktopWindow()
    active_hwnd = win32gui.GetForegroundWindow()
    result = active_hwnd == desktop_hwnd
    try:
        MagicWindow(None, "is_desktop_active:exit", outputs={"is_desktop_active": result})
    except Exception:
        pass
    return result


def is_program_active(program_name):
    try:
        MagicWindow(None, "is_program_active:entry", inputs={"program_name": program_name})
    except Exception:
        pass

    active_window = gw.getActiveWindow()
    result = False
    try:
        if active_window:
            active_title = active_window.title
            print(f"Active Window Title: {active_title}")
            for process in psutil.process_iter(['pid', 'name']):
                try:
                    if process.info['name'] and process.info['name'].lower() == program_name.lower():
                        print(f"{program_name} is running.")
                        if program_name.lower() in active_title.lower():
                            print(f"{program_name} is the active window.")
                            result = True
                        else:
                            print(f"{program_name} is not the active window.")
                            result = False
                        break
                except Exception:
                    continue
            else:
                print(f"{program_name} is not running.")
                result = False
        else:
            print("No active window found.")
            result = False
    except Exception as e:
        try:
            MagicWindow(None, "is_program_active:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise
    finally:
        try:
            MagicWindow(None, "is_program_active:exit", outputs={"result": result})
        except Exception:
            pass
    return result


def record_command(command_name):
    try:
        MagicWindow(None, "record_command:entry", inputs={"command_name": command_name})
    except Exception:
        pass

    global is_recording, command_actions
    command_folder = os.path.join(CUSTOM_COMMANDS_FOLDER, command_name)
    create_folder(command_folder)
    create_folder(COMMANDS_JSON_FOLDER)

    command_actions = []
    start_time = time.time()
    is_recording = True

    if is_desktop_active():
        print("Desktop is active. The first recorded event will be directed to the desktop.")
    else:
        active_window = gw.getActiveWindow()
        if active_window:
            active_title = active_window.title
            print(f"Active Window Title: {active_title}. The first recorded event will be directed to this program.")
            record_event("window_switch", {"title": active_title}, command_actions, start_time)

    def on_key_event(event):
        try:
            MagicWindow(None, "record_command.on_key_event:entry", inputs={"event_name": getattr(event, "name", None), "event_type": getattr(event, "event_type", None)})
        except Exception:
            pass
        try:
            print(f"Key Event: {event.name}, Type: {event.event_type}")  # Debug line
            key = event.name
            if event.event_type == "down":
                if key in ["volume_up", "volume_down", "volume_mute", "play_pause", "next_track", "prev_track"]:
                    record_event("special_key_down", {"key": key}, command_actions, start_time)
                else:
                    record_event("key_down", {"key": key}, command_actions, start_time)
            elif event.event_type == "up":
                if key in ["volume_up", "volume_down", "volume_mute", "play_pause", "next_track", "prev_track"]:
                    record_event("special_key_up", {"key": key}, command_actions, start_time)
                else:
                    record_event("key_up", {"key": key}, command_actions, start_time)
        except Exception as e:
            try:
                MagicWindow(None, "record_command.on_key_event:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
        finally:
            try:
                MagicWindow(None, "record_command.on_key_event:exit")
            except Exception:
                pass

    def on_mouse_click(event):
        try:
            MagicWindow(None, "record_command.on_mouse_click:entry", inputs={"event_type": getattr(event, "event_type", None)})
        except Exception:
            pass
        try:
            if isinstance(event, mouse.ButtonEvent):
                event_type = "mouse_down" if event.event_type == "down" else "mouse_up"
                record_event(event_type, {"button": event.button}, command_actions, start_time)
        except Exception as e:
            try:
                MagicWindow(None, "record_command.on_mouse_click:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
        finally:
            try:
                MagicWindow(None, "record_command.on_mouse_click:exit")
            except Exception:
                pass

    def on_mouse_move(event):
        try:
            MagicWindow(None, "record_command.on_mouse_move:entry", inputs={"x": getattr(event, "x", None), "y": getattr(event, "y", None)})
        except Exception:
            pass
        try:
            if isinstance(event, mouse.MoveEvent):
                record_event("mouse_move", {"x": event.x, "y": event.y}, command_actions, start_time)
        except Exception as e:
            try:
                MagicWindow(None, "record_command.on_mouse_move:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
        finally:
            try:
                MagicWindow(None, "record_command.on_mouse_move:exit")
            except Exception:
                pass

    def on_mouse_scroll(event):
        try:
            MagicWindow(None, "record_command.on_mouse_scroll:entry", inputs={"delta": getattr(event, "delta", None)})
        except Exception:
            pass
        try:
            if isinstance(event, mouse.WheelEvent):
                print(f"Scroll Event: Delta: {event.delta}")  # Debug line
                record_event("mouse_scroll", {"delta": int(event.delta)}, command_actions, start_time)
        except Exception as e:
            try:
                MagicWindow(None, "record_command.on_mouse_scroll:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
        finally:
            try:
                MagicWindow(None, "record_command.on_mouse_scroll:exit")
            except Exception:
                pass

    keyboard.hook(on_key_event)
    mouse.hook(on_mouse_click)
    mouse.hook(on_mouse_move)
    mouse.hook(on_mouse_scroll)

    print("Recording... Call stop_recording() to stop.")
    try:
        MagicWindow(None, "record_command:recording_started", inputs={"command_name": command_name})
    except Exception:
        pass


def scroll_mouse(delta):
    try:
        MagicWindow(None, "scroll_mouse:entry", inputs={"delta": delta})
    except Exception:
        pass
    ctypes.windll.user32.mouse_event(0x0800, 0, 0, int(delta * 120), 0)
    try:
        MagicWindow(None, "scroll_mouse:exit", outputs={"delta": delta})
    except Exception:
        pass


def stop_recording(command_name=None):
    try:
        MagicWindow(None, "stop_recording:entry", inputs={"command_name": command_name})
    except Exception:
        pass

    global is_recording
    if not is_recording:
        try:
            MagicWindow(None, "stop_recording:no_recording")
        except Exception:
            pass
        print("No recording in progress.")
        return

    is_recording = False
    keyboard.unhook_all()
    mouse.unhook_all()

    json_path = os.path.join(COMMANDS_JSON_FOLDER, f"{command_name}.json")
    with open(json_path, 'w') as json_file, open(f"{command_name}_actions.txt", 'w') as txt_file:
        json.dump(command_actions, json_file, indent=4)
        txt_file.write(json.dumps(command_actions, indent=4))  # Save a plain text version

    print(f"Input recording for '{command_name}' saved. Now prompting for metadata...")

    root = tk.Tk()
    root.withdraw()

    try:
        while True:
            command_phrase = simpledialog.askstring("Command Phrase", "Enter the command trigger phrase:")
            if command_phrase is None:
                messagebox.showerror("Cancelled", "Command phrase entry cancelled.")
                try:
                    MagicWindow(None, "stop_recording:cancelled_phrase")
                except Exception:
                    pass
                return
            if command_phrase.strip():
                break
            messagebox.showwarning("Invalid Input", "Command phrase cannot be empty.")

        while True:
            command_description = simpledialog.askstring("Command Description", "Enter a description for this command:")
            if command_description is None:
                messagebox.showerror("Cancelled", "Command description entry cancelled.")
                try:
                    MagicWindow(None, "stop_recording:cancelled_description")
                except Exception:
                    pass
                return
            if command_description.strip():
                break
            messagebox.showwarning("Invalid Input", "Command description cannot be empty.")

        # Update the command map
        cmd_name = update_command_map(command_phrase, command_description, command_name)
        messagebox.showinfo("Saved", f"Command '{command_phrase}' saved successfully with description.")
        try:
            MagicWindow(None, "stop_recording:exit", outputs={"command_phrase": command_phrase, "command_name": cmd_name})
        except Exception:
            pass
    except Exception as e:
        try:
            MagicWindow(None, "stop_recording:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


def fast_move(x, y):
    try:
        MagicWindow(None, "fast_move:entry", inputs={"x": x, "y": y})
    except Exception:
        pass
    ctypes.windll.user32.SetCursorPos(x, y)
    try:
        MagicWindow(None, "fast_move:exit")
    except Exception:
        pass


def press_special_key(key):
    try:
        MagicWindow(None, "press_special_key:entry", inputs={"key": key})
    except Exception:
        pass
    print(key)
    special_keys = {
        "volume up": 0xAF,
        "volume down": 0xAE,
        "volume mute": 0xAD,
        "play/pause media": 0xB3,
        "next track": 0xB0,
        "prev track": 0xB1,
    }
    try:
        if key in special_keys:
            print(key)
            vk_code = special_keys[key]
            ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
            ctypes.windll.user32.keybd_event(vk_code, 0, 2, 0)
            time.sleep(0.1)
            try:
                MagicWindow(None, "press_special_key:exit", outputs={"pressed": key})
            except Exception:
                pass
        else:
            try:
                MagicWindow(None, "press_special_key:unknown_key", inputs={"key": key})
            except Exception:
                pass
    except Exception as e:
        try:
            MagicWindow(None, "press_special_key:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


def minimize_all_windows():
    try:
        MagicWindow(None, "minimize_all_windows:entry")
    except Exception:
        pass
    ctypes.windll.user32.keybd_event(0x5B, 0, 0, 0)
    ctypes.windll.user32.keybd_event(0x4D, 0, 0, 0)
    ctypes.windll.user32.keybd_event(0x4D, 0, 2, 0)
    ctypes.windll.user32.keybd_event(0x5B, 0, 2, 0)
    time.sleep(1)
    try:
        MagicWindow(None, "minimize_all_windows:exit")
    except Exception:
        pass


def update_command_map(command_phrase, description, command_name=None):
    try:
        MagicWindow(None, "update_command_map:entry", inputs={"command_phrase": command_phrase, "command_name": command_name})
    except Exception:
        pass

    map_file_path = os.path.join(CUSTOM_COMMANDS_FOLDER, "MAP.json")

    if os.path.exists(map_file_path):
        with open(map_file_path, 'r') as map_file:
            command_map = json.load(map_file)
    else:
        command_map = {}

    if not command_name:
        command_name = f"command{len(command_map) + 1}"

    command_map[command_name] = {
        "phrase": command_phrase,
        "description": description
    }

    with open(map_file_path, 'w') as map_file:
        json.dump(command_map, map_file, indent=4)

    try:
        MagicWindow(None, "update_command_map:exit", outputs={"command_name": command_name})
    except Exception:
        pass
    return command_name


def check_custom_commands(text, matched_commands=None):
    try:
        MagicWindow(None, "check_custom_commands:entry", inputs={"text_len": len(text)} )
    except Exception:
        pass

    if matched_commands is None:
        matched_commands = []

    map_file_path = os.path.join(CUSTOM_COMMANDS_FOLDER, "MAP.json")
    if not os.path.exists(map_file_path):
        try:
            MagicWindow(None, "check_custom_commands:map_missing")
        except Exception:
            pass
        print("MAP.json not found.")
        return False

    with open(map_file_path, 'r') as map_file:
        command_map = json.load(map_file)

    for command_name, data in command_map.items():
        phrase = data.get("phrase") if isinstance(data, dict) else data
        if phrase in text:
            matched_commands.append(command_name)

    result = matched_commands if matched_commands else False
    try:
        MagicWindow(None, "check_custom_commands:exit", outputs={"matched": matched_commands})
    except Exception:
        pass
    return result


def check_folder(base_dir, text):
    try:
        MagicWindow(None, "check_folder:entry", inputs={"base_dir": base_dir, "text_len": len(text)})
    except Exception:
        pass

    matched_paths = []
    text_lower = text.lower()

    for entry in os.listdir(base_dir):
        entry_path = os.path.join(base_dir, entry)
        name_no_ext = os.path.splitext(entry)[0].lower()

        if os.path.isfile(entry_path) and name_no_ext in text_lower:
            print(f"Matched file: {entry_path}")
            matched_paths.append(entry_path)

        elif os.path.isdir(entry_path):
            matched_paths.extend(check_folder(entry_path, text))

    try:
        MagicWindow(None, "check_folder:exit", outputs={"matched_count": len(matched_paths)})
    except Exception:
        pass
    return matched_paths


def check_basic_commands(text, matched_commands=None):
    try:
        MagicWindow(None, "check_basic_commands:entry", inputs={"text_len": len(text)})
    except Exception:
        pass

    if matched_commands is None:
        matched_commands = []
    try:
        from Mods.IMPORTS import COMMANDS

        for command_dict in COMMANDS:
            commands = command_dict['commands']
            action = command_dict['action']
            print(f'Checking against commands: {commands}')
            for cmd in commands:
                if cmd in text:
                    print(f'Matched command: {cmd}, triggering action: {action.__name__}')
                    matched_commands.append((action, []))
        result = bool(matched_commands)
    except ImportError:
        print(f"Error Importing Commands")
        result = bool(matched_commands)

    try:
        MagicWindow(None, "check_basic_commands:exit", outputs={"matched": result})
    except Exception:
        pass
    return result


def check_shortcuts(text, shortcut_dir):
    try:
        MagicWindow(None, "check_shortcuts:entry", inputs={"text_len": len(text), "shortcut_dir": shortcut_dir})
    except Exception:
        pass

    os.makedirs(shortcut_dir, exist_ok=True)
    actions = []

    for entry in os.listdir(shortcut_dir):
        entry_path = os.path.join(shortcut_dir, entry)

        if os.path.isdir(entry_path):
            try:
                MagicWindow(None, "check_shortcuts:descending_dir", inputs={"entry": entry_path})
            except Exception:
                pass
            matched = check_folder(entry_path, text)
        else:
            name_no_ext = os.path.splitext(entry)[0].lower()
            matched = [entry_path] if (os.path.isfile(entry_path) and name_no_ext in text.lower()) else []

        if matched:
            print(f"  → matched paths: {matched}")
            for path in matched:
                actions.append((os.startfile, [path]))

    try:
        MagicWindow(None, "check_shortcuts:exit", outputs={"n_actions": len(actions)})
    except Exception:
        pass
    return actions


def execute_command(commands, command_executed_tags, argument_dictionary=None):
    try:
        MagicWindow(None, "execute_command:entry", inputs={"n_commands": len(commands)})
    except Exception:
        pass
    try:
        from Mods.IMPORTS import MAP
        for action, _ in commands:
            print(f"Executing action: {action.__name__}")

            map_args = MAP.get(action, ())

            if argument_dictionary:
                resolved_args = []
                for arg in map_args:
                    if isinstance(arg, str) and arg.startswith("{") and arg.endswith("}"):
                        key = arg.strip("{}")
                        resolved_args.append(argument_dictionary.get(key, ""))
                    else:
                        resolved_args.append(arg)
            else:
                resolved_args = map_args

            action(*resolved_args)
            command_executed_tags.append(f"Executed action: {action.__name__}")
        try:
            MagicWindow(None, "execute_command:exit", outputs={"executed_count": len(commands)})
        except Exception:
            pass
    except ImportError:
        print(f"Error Importing MAP")
        try:
            MagicWindow(None, "execute_command:import_error")
        except Exception:
            pass
    except Exception as e:
        try:
            MagicWindow(None, "execute_command:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


def execute_shortcut(actions, command_executed_tags):
    try:
        MagicWindow(None, "execute_shortcut:entry", inputs={"n_actions": len(actions)})
    except Exception:
        pass

    for action_fn, args in actions:
        file_path = os.path.abspath(args[0])
        print(f"[DEBUG] Attempting to execute: {file_path}")

        if not os.path.exists(file_path):
            print(f"[ERROR] Path does not exist: {file_path}")
            command_executed_tags.append(f"Path not found: {file_path}")
            continue

        if os.path.isdir(file_path):
            print(f"[DEBUG] It's a directory, skipping execution.")
            command_executed_tags.append(f"Skipped directory: {file_path}")
            continue

        try:
            os.startfile(file_path)
            print(f"[OK] os.startfile opened: {file_path}")
            command_executed_tags.append(f"Opened: {file_path}")
        except Exception as e:
            print(f"[WARN] os.startfile failed ({e}), falling back to subprocess start")
            try:
                subprocess.Popen(['cmd', '/c', 'start', '', file_path], shell=True)
                print(f"[OK] subprocess start opened: {file_path}")
                command_executed_tags.append(f"Opened via cmd start: {file_path}")
            except Exception as ex2:
                print(f"[ERROR] subprocess.start failed: {ex2}")
                command_executed_tags.append(f"Failed to open: {file_path}")
    try:
        MagicWindow(None, "execute_shortcut:exit", outputs={"executed_count": len(command_executed_tags)})
    except Exception:
        pass


def execute_custom_command(command_name):
    try:
        MagicWindow(None, "execute_custom_command:entry", inputs={"command_name": command_name})
    except Exception:
        pass

    json_path = os.path.join(COMMANDS_JSON_FOLDER, f"{command_name}.json")
    if not os.path.exists(json_path):
        print(f"Command '{command_name}' not found.")
        try:
            MagicWindow(None, "execute_custom_command:not_found", inputs={"command_name": command_name})
        except Exception:
            pass
        return

    with open(json_path, 'r') as json_file:
        command_actions = json.load(json_file)

    window_switch_action = next((action for action in command_actions if action.get("event") == "window_switch"), None)

    if window_switch_action:
        window_title = window_switch_action["title"]

        if not window_title or window_title == "Program Manager":
            print(f"Assuming desktop is the target since the title is empty or 'Program Manager'.")
            minimize_all_windows()
        else:
            print(f"Switching to window with title: {window_title}")
            try:
                app = application.Application().connect(title=window_title)
                window = app.window(title=window_title)
                window.set_focus()
                time.sleep(1)
            except Exception as e:
                print(f"Failed to switch to window '{window_title}': {e}")
                print("Proceeding with the recorded actions.")
                try:
                    MagicWindow(None, "execute_custom_command:window_switch_failed", extra={"exception": str(e)})
                except Exception:
                    pass
    else:
        if not is_desktop_active():
            print("Switching to the desktop.")
            minimize_all_windows()

    start_time = time.time()

    for action in command_actions:
        while time.time() - start_time < action["time"]:
            time.sleep(0.01)

        if action["event"] == "key_down":
            pyautogui.keyDown(action["key"])
        elif action["event"] == "key_up":
            pyautogui.keyUp(action["key"])
        elif action["event"] == "mouse_down":
            pyautogui.mouseDown(button=action["button"])
        elif action["event"] == "mouse_up":
            pyautogui.mouseUp(button=action["button"])
        elif action["event"] == "mouse_move":
            fast_move(action["x"], action["y"])
        elif action["event"] == "mouse_scroll":
            scroll_mouse(action["delta"])

    print(f"Command '{command_name}' executed successfully.")
    try:
        MagicWindow(None, "execute_custom_command:exit", outputs={"command_name": command_name})
    except Exception:
        pass


def process_commands(command, command_type="shortcut", argument_dictionary=None):
    try:
        MagicWindow(None, "process_commands:entry", inputs={"command": command, "command_type": command_type})
    except Exception:
        pass

    command_executed_tags = []
    executed_actions = []

    if command_type == "basic":
        basic_matches = []
        if check_basic_commands(command, basic_matches):
            execute_command(basic_matches, command_executed_tags, argument_dictionary)
            executed_actions.extend(basic_matches)

    elif command_type == "shortcut":
        shortcut_dir = './Mods/COMMANDS'
        shortcut_actions = check_shortcuts(command, shortcut_dir)
        if shortcut_actions:
            execute_shortcut(shortcut_actions, command_executed_tags)
            executed_actions.extend(shortcut_actions)

    elif command_type == "custom":
        found = check_custom_commands(command)
        if found:
            for cmd_name in found:
                execute_custom_command(cmd_name)
                executed_actions.append(cmd_name)

    try:
        MagicWindow(None, "process_commands:exit", outputs={"executed_count": len(executed_actions)})
    except Exception:
        pass
    return executed_actions


def generate_embedding(texts):
    try:
        MagicWindow(None, "generate_embedding:entry", inputs={"single_string": isinstance(texts, str)})
    except Exception:
        pass

    single = False
    if isinstance(texts, str):
        texts = [texts]
        single = True

    SUBGATOR_LOCAL = make_default_subgator(device="cuda" if torch.cuda.is_available() else "cpu",
                                     llama_path="path/to/ToolReasoning")

    emb_tensor = SUBGATOR_LOCAL.embed(texts,
                                submodule="embedder.default")  # returns torch.Tensor (N, D)

    embs = emb_tensor.cpu().numpy()
    result = embs[0] if single else embs
    try:
        MagicWindow(None, "generate_embedding:exit", outputs={"shape": result.shape if hasattr(result, "shape") else None})
    except Exception:
        pass
    return result


class PhimoeBlockSparseTop2MLP(nn.Module):
    def __init__(self, config=None, hidden_dim=32, ffn_dim=64):
        try:
            MagicWindow(None, "PhimoeBlockSparseTop2MLP.__init__:entry", inputs={"hidden_dim": hidden_dim, "ffn_dim": ffn_dim})
        except Exception:
            pass

        super().__init__()
        self.w1 = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.act_fn = F.gelu

        try:
            MagicWindow(None, "PhimoeBlockSparseTop2MLP.__init__:exit")
        except Exception:
            pass

    def forward(self, hidden_states):
        try:
            MagicWindow(None, "PhimoeBlockSparseTop2MLP.forward:entry", inputs={"hidden_states_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            out = self.w2(self.act_fn(self.w1(hidden_states)) * self.w3(hidden_states))
            try:
                MagicWindow(None, "PhimoeBlockSparseTop2MLP.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "PhimoeBlockSparseTop2MLP.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


def sparsemixer(scores: torch.Tensor, jitter_eps: float, training: bool, top_k: int = 2):
    try:
        MagicWindow(None, "sparsemixer:entry", inputs={"scores_shape": getattr(scores, "shape", None), "top_k": top_k})
    except Exception:
        pass
    try:
        topk_vals, topk_idx = scores.topk(k=top_k, dim=-1)
        topk_w = F.softmax(topk_vals, dim=-1)
        try:
            MagicWindow(None, "sparsemixer:exit", outputs={"topk_idx_shape": getattr(topk_idx, "shape", None)})
        except Exception:
            pass
        return topk_w, topk_idx
    except Exception as e:
        try:
            MagicWindow(None, "sparsemixer:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

# Generation Augmented Tree Organized Retrieval
class Gator:
    def __init__(self, chroma_path="chroma_db"):
        try:
            MagicWindow(None, "Gator.__init__:entry", inputs={"chroma_path": chroma_path})
        except Exception:
            pass
        try:
            if chroma_path:
                self.client = chromadb.PersistentClient(path=chroma_path)
            else:
                self.client = chromadb.PersistentClient()
            self.profile_tree = self.ProfileTree(self.client)
            self.conversation_tree = self.ConversationTree(self.client)
            self.knowledge_tree = self.KnowledgeTree(self.client)
            self.command_tree = self.CommandTree(self.client)
            try:
                MagicWindow(None, "Gator.__init__:exit", outputs={"initialized_trees": True})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "Gator.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def process_knowledge(self, query):
        try:
            MagicWindow(None, "Gator.process_knowledge:entry", inputs={"query_len": len(query) if isinstance(query, str) else None})
        except Exception:
            pass
        try:
            answer = generate_knowledge_with_timeout(query, time_limit=150, deep_search=False)
            if answer is None:
                answer = generate_knowledge_with_timeout(query, time_limit=300, deep_search=True)
            if answer is None:
                answer = "No Answer found"

            if isinstance(answer, str):
                normalized = [{"answer": answer, "tag": "fact"}]
            elif isinstance(answer, list):
                if all(isinstance(a, str) for a in answer):
                    normalized = [{"answer": a, "tag": "fact"} for a in answer]
                elif all(isinstance(a, dict) for a in answer):
                    normalized = answer  # already in the right format
                else:
                    raise ValueError("List format of answers is inconsistent.")
            else:
                raise ValueError(f"Unexpected answer type after retry: {type(answer)}")

            results = self.knowledge_tree.process_answers_and_search(query, normalized)
            try:
                MagicWindow(None, "Gator.process_knowledge:exit", outputs={"result_preview": summarize(results)})
            except Exception:
                pass
            return results
        except Exception as e:
            try:
                MagicWindow(None, "Gator.process_knowledge:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def process_conversation(self, query, id, type="input"):
        try:
            MagicWindow(None, "Gator.process_conversation:entry", inputs={"type": type, "query_len": len(query) if isinstance(query, str) else None})
        except Exception:
            pass
        try:
            if type == "input":
                relevant_context = self.conversation_tree.add_input_leaf(query, id)
                try:
                    MagicWindow(None, "Gator.process_conversation:exit", outputs={"returned": summarize(relevant_context)})
                except Exception:
                    pass
                return relevant_context
            else:
                self.conversation_tree.add_output_leaf(query, id)
                try:
                    MagicWindow(None, "Gator.process_conversation:exit", outputs={"added_output": True})
                except Exception:
                    pass
        except Exception as e:
            try:
                MagicWindow(None, "Gator.process_conversation:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def process_actions(self, query, user_id, bot_id, history="", location="", time_date=""):
        try:
            MagicWindow(None, "Gator.process_actions:entry", inputs={"query_len": len(query) if isinstance(query, str) else None,
                                                                    "user_id": user_id, "bot_id": bot_id})
        except Exception:
            pass
        try:
            if not location:
                location = get_location_string()
            if not time_date:
                time_date = get_time_string()
            prompt = f"""            
               Contextual Information:
               - History: {history}
               - Location: {location}
               - Date/Time: {time_date}

               User Input: {query}
               """

            try:
                response = infer_actions(prompt)
                actions = response.get("actions", [])
            except Exception as e:
                raise ValueError(f"Error inferring actions: {str(e)}")

            matched_commands = []
            retrieved_data = {}

            for action in actions:
                action_type = action.get("type")

                if action_type == "command":
                    command_name = action.get("command_name")
                    parameters = action.get("parameters", {})

                    command_metadata = next((cmd for cmd in self.relevant_commands() if cmd["name"] == command_name), None)
                    if command_metadata:
                        command_type = command_metadata["type"]
                        matched = process_commands(command_name, command_type, parameters)
                        matched_commands.extend(matched)

                elif action_type == "retrieval":
                    source = action.get("source")
                    profile = action.get("profile", None)
                    retrieval_query = action.get("query")

                    if source == "KnowledgeTree":
                        retrieved_data["knowledge"] = self.process_knowledge(retrieval_query)
                    elif source == "ProfileTree" and profile:
                        if profile == "user_profile":
                            retrieved_data["user_profile"] = self.profile_tree.search_leaves(user_id, retrieval_query)
                        elif profile == "bot_profile":
                            retrieved_data["bot_profile"] = self.profile_tree.search_leaves(bot_id, retrieval_query)

            shortcut_actions = process_commands(query, "shortcut")
            if shortcut_actions:
                matched_commands.extend(shortcut_actions)

            final_commands = " ".join(str(cmd) for cmd in matched_commands) if matched_commands else None

            try:
                MagicWindow(None, "Gator.process_actions:exit", outputs={"matched_count": len(matched_commands), "retrieved_keys": list(retrieved_data.keys())})
            except Exception:
                pass
            return {
                "commands": final_commands,
                "retrieved_data": retrieved_data
            }
        except Exception as e:
            try:
                MagicWindow(None, "Gator.process_actions:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def relevant_commands(self, top_k=10):
        try:
            MagicWindow(None, "Gator.relevant_commands:entry", inputs={"top_k": top_k})
        except Exception:
            pass
        try:
            items = self.command_tree.search_relevant_commands(" ", top_k=top_k)
            try:
                MagicWindow(None, "Gator.relevant_commands:exit", outputs={"count": len(items)})
            except Exception:
                pass
            return items
        except Exception as e:
            try:
                MagicWindow(None, "Gator.relevant_commands:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def process(self, user_text, user_id, bot_id, conversation_id=None,
                location="", time_date=""):
        try:
            MagicWindow(None, "Gator.process:entry", inputs={"user_text_len": len(user_text) if isinstance(user_text, str) else None})
        except Exception:
            pass
        try:
            result_str = ""
            know = self.process_knowledge(user_text)

            if isinstance(know, list):
                if all(isinstance(k, dict) and "answer" in k for k in know):
                    knowledge_text = "\n".join([f"- {k['answer']}" for k in know])
                elif all(isinstance(k, str) for k in know):
                    knowledge_text = "\n".join([f"- {k}" for k in know])
                else:
                    knowledge_text = str(know)
            else:
                knowledge_text = str(know)

            result_str += "\n---\nKnowledge Results:\n" + knowledge_text + "\n---\n"
            if conversation_id:
                conv = self.process_conversation(user_text, conversation_id)
                if conv:
                    conv_str = "\n".join([f"Prior Input: {c['input']}\nPrior Output: {c['output']}" for c in conv])
                else:
                    conv_str = "No relevant conversation context found."
                result_str += f"Conversation Context:\n{conv_str}\n"
            actions = self.process_actions(user_text, user_id, bot_id,
                                           history=result_str, location=location, time_date=time_date)
            result_str += f"Actions Executed: {actions['commands']}\n"
            if actions.get('retrieved_data'):
                result_str += f"Retrieved Data: {actions['retrieved_data']}\n"
            try:
                MagicWindow(None, "Gator.process:exit", outputs={"result_preview": summarize(result_str)})
            except Exception:
                pass
            return result_str
        except Exception as e:
            try:
                MagicWindow(None, "Gator.process:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    class CommandTree:
        def __init__(self, client, shortcut_dir='./Mods/COMMANDS', custom_map_path='./Mods/CUSTOM_COMMANDS/MAP.json',
                     import_fingerprint_path='./Mods/CUSTOM_COMMANDS/IMPORTS_FINGERPRINT.json'):
            try:
                MagicWindow(None, "Gator.CommandTree.__init__:entry", inputs={"shortcut_dir": shortcut_dir})
            except Exception:
                pass
            try:
                self.client = client
                self.collection = client.get_or_create_collection("command_tree")
                self.shortcut_dir = shortcut_dir
                self.custom_map_path = custom_map_path
                self.import_fingerprint_path = import_fingerprint_path

                self._ensure_imports_file()
                self._load_imports()
                self._auto_update_tree()
                try:
                    MagicWindow(None, "Gator.CommandTree.__init__:exit")
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree.__init__:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def _ensure_imports_file(self):
            try:
                MagicWindow(None, "Gator.CommandTree._ensure_imports_file:entry")
            except Exception:
                pass
            try:
                if not os.path.exists(IMPORTS_PATH):
                    os.makedirs(os.path.dirname(IMPORTS_PATH), exist_ok=True)
                    with open(IMPORTS_PATH, 'w') as f:
                        f.write(
                            "COMMANDS = []\n"
                            "MAP = {}\n"
                            "DESCRIPTIONS = {}\n"
                        )
                    print("Created default IMPORTS.py")
                try:
                    MagicWindow(None, "Gator.CommandTree._ensure_imports_file:exit")
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree._ensure_imports_file:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def _load_imports(self):
            try:
                MagicWindow(None, "Gator.CommandTree._load_imports:entry")
            except Exception:
                pass
            try:
                spec = importlib.util.spec_from_file_location("Mods.IMPORTS", IMPORTS_PATH)
                imports_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(imports_module)

                self.COMMANDS = getattr(imports_module, "COMMANDS", [])
                self.MAP = getattr(imports_module, "MAP", {})
                self.DESCRIPTIONS = getattr(imports_module, "DESCRIPTIONS", {})
                try:
                    MagicWindow(None, "Gator.CommandTree._load_imports:exit", outputs={"commands_count": len(self.COMMANDS)})
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree._load_imports:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def _auto_update_tree(self):
            try:
                MagicWindow(None, "Gator.CommandTree._auto_update_tree:entry")
            except Exception:
                pass
            try:
                print("Checking if command tree needs to update...")
                current_hash = self._calculate_fingerprint()

                if os.path.exists(self.import_fingerprint_path):
                    with open(self.import_fingerprint_path, 'r') as f:
                        previous_hash = json.load(f)
                else:
                    previous_hash = {}

                if previous_hash != current_hash:
                    print("Changes detected in IMPORTS or MAP.json. Rebuilding command tree.")
                    self._rebuild_tree()

                    os.makedirs(os.path.dirname(self.import_fingerprint_path), exist_ok=True)
                    with open(self.import_fingerprint_path, 'w') as f:
                        json.dump(current_hash, f, indent=2)
                else:
                    print("No changes detected. Command tree is up to date.")
                try:
                    MagicWindow(None, "Gator.CommandTree._auto_update_tree:exit")
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree._auto_update_tree:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def _calculate_fingerprint(self):
            try:
                MagicWindow(None, "Gator.CommandTree._calculate_fingerprint:entry")
            except Exception:
                pass
            def hash_file(path):
                if not os.path.exists(path):
                    return ""
                with open(path, 'rb') as f:
                    return hashlib.sha256(f.read()).hexdigest()

            imports_hash = hash_file(os.path.abspath(IMPORTS_PATH))
            map_hash = hash_file(self.custom_map_path)
            result = {"imports_hash": imports_hash, "map_hash": map_hash}
            try:
                MagicWindow(None, "Gator.CommandTree._calculate_fingerprint:exit", outputs={"fingerprint": _hash_payload(result)})
            except Exception:
                pass
            return result

        def _rebuild_tree(self):
            try:
                MagicWindow(None, "Gator.CommandTree._rebuild_tree:entry")
            except Exception:
                pass
            try:
                all_items = self.collection.get()
                all_ids = all_items.get("ids", [])
                if all_ids:
                    self.collection.delete(ids=all_ids)

                for cmd in self.COMMANDS:
                    command_names = cmd['commands']
                    action = cmd['action']
                    description = self.DESCRIPTIONS.get(action, "No description provided.")
                    for name in command_names:
                        self.add_command_branch(
                            command_name=name,
                            command_action=action.__name__,
                            command_type='basic',
                            description=description
                        )

                if os.path.exists(self.custom_map_path):
                    with open(self.custom_map_path, 'r') as f:
                        command_map = json.load(f)

                    for command_name, entry in command_map.items():
                        phrase = entry['phrase'] if isinstance(entry, dict) else entry
                        description = entry['description'] if isinstance(entry, dict) else "No description provided."
                        self.add_command_branch(
                            command_name=phrase,
                            command_action=command_name,
                            command_type='custom',
                            description=description
                        )
                try:
                    MagicWindow(None, "Gator.CommandTree._rebuild_tree:exit")
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree._rebuild_tree:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def add_command_branch(self, command_name, command_action, command_type, description):
            try:
                MagicWindow(None, "Gator.CommandTree.add_command_branch:entry", inputs={"command_name": command_name})
            except Exception:
                pass
            try:
                metadata = {
                    "type": "command",
                    "command_name": command_name,
                    "command_action": command_action,
                    "command_type": command_type,
                    "descriptions": [description]
                }
                embedding = generate_embedding(texts=description).numpy()

                self.collection.add(
                    documents=[f"Command: {command_name}"],
                    metadatas=[metadata],
                    embeddings=[embedding.tolist()]
                )
                try:
                    MagicWindow(None, "Gator.CommandTree.add_command_branch:exit", outputs={"added": command_name})
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree.add_command_branch:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def update_command_description(self, command_name, new_description):
            try:
                MagicWindow(None, "Gator.CommandTree.update_command_description:entry", inputs={"command_name": command_name})
            except Exception:
                pass
            try:
                command_data = self.collection.get()
                for meta in command_data["metadatas"]:
                    if meta["command_name"] == command_name:
                        meta["descriptions"].append(new_description)
                        embedding = generate_embedding(new_description).numpy()
                        self.collection.update(
                            ids=[meta["id"]],
                            metadatas=[meta],
                            embeddings=[embedding.tolist()]
                        )
                        try:
                            MagicWindow(None, "Gator.CommandTree.update_command_description:exit", outputs={"updated": command_name})
                        except Exception:
                            pass
                        return
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree.update_command_description:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def search_relevant_commands(self, query, top_k=3):
            try:
                MagicWindow(None, "Gator.CommandTree.search_relevant_commands:entry", inputs={"query_len": len(query) if isinstance(query, str) else None, "top_k": top_k})
            except Exception:
                pass
            try:
                query_embedding = generate_embedding(query)
                results = self.collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k)

                if not results or "results" not in results or not results["results"]:
                    try:
                        MagicWindow(None, "Gator.CommandTree.search_relevant_commands:exit", outputs={"count": 0})
                    except Exception:
                        pass
                    return []

                relevant_commands = []
                for res_batch in results["results"]:
                    if isinstance(res_batch, list):
                        for res in res_batch:
                            metadata = res.get("metadata") if isinstance(res, dict) else None
                            if metadata:
                                relevant_commands.append({
                                    "name": metadata["command_name"],
                                    "description": metadata["descriptions"],
                                    "action": metadata["command_action"],
                                    "type": metadata["command_type"]
                                })
                try:
                    MagicWindow(None, "Gator.CommandTree.search_relevant_commands:exit", outputs={"count": len(relevant_commands)})
                except Exception:
                    pass
                return relevant_commands
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.CommandTree.search_relevant_commands:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

    def cluster_and_filter_commands(self, query, top_k=10):
        try:
            MagicWindow(None, "Gator.cluster_and_filter_commands:entry", inputs={"query_len": len(query) if isinstance(query, str) else None})
        except Exception:
            pass
        try:
            resp = self.command_tree.collection.get()
            docs = resp.get('documents', [])
            metadatas = resp.get('metadatas', [])
            embeddings = np.array(resp.get('embeddings', []))

            if embeddings.size == 0:
                try:
                    MagicWindow(None, "Gator.cluster_and_filter_commands:exit", outputs={"selected": []})
                except Exception:
                    pass
                return []

            n_clusters = min(top_k, len(embeddings))
            kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(embeddings)
            query_emb = np.array(generate_embedding(query).numpy()).reshape(1, -1)

            center_sims = cosine_similarity(query_emb, kmeans.cluster_centers_)[0]
            best_cluster = int(np.argmax(center_sims))

            member_idxs = np.where(kmeans.labels_ == best_cluster)[0]
            cluster_embs = embeddings[member_idxs]
            cluster_metas = [metadatas[i] for i in member_idxs]

            sims = cosine_similarity(query_emb, cluster_embs)[0]
            avg_sim = sims.mean()

            selected = [cluster_metas[i] for i, sim in enumerate(sims) if sim >= avg_sim]

            formatted = [{
                'name': meta['command_name'],
                'description': meta['descriptions'],
                'action': meta['command_action'],
                'type': meta['command_type']
            } for meta in selected]

            try:
                MagicWindow(None, "Gator.cluster_and_filter_commands:exit", outputs={"selected_count": len(formatted)})
            except Exception:
                pass
            return formatted
        except Exception as e:
            try:
                MagicWindow(None, "Gator.cluster_and_filter_commands:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def process_user_input(self, user_text):
        try:
            MagicWindow(None, "Gator.process_user_input:entry", inputs={"user_text_len": len(user_text) if isinstance(user_text, str) else None})
        except Exception:
            pass
        try:
            shortcuts = check_shortcuts(user_text, self.command_tree.shortcut_dir)
            if shortcuts:
                execute_shortcut(shortcuts, [])
                try:
                    MagicWindow(None, "Gator.process_user_input:exit", outputs={"executed": summarize(shortcuts)})
                except Exception:
                    pass
                return {'executed': shortcuts}

            basic_matches = []
            if check_basic_commands(user_text, basic_matches):
                execute_command(basic_matches, [])
                try:
                    MagicWindow(None, "Gator.process_user_input:exit", outputs={"executed": summarize(basic_matches)})
                except Exception:
                    pass
                return {'executed': basic_matches}

            candidate_cmds = self.cluster_and_filter_commands(user_text)
            if not candidate_cmds:
                try:
                    MagicWindow(None, "Gator.process_user_input:exit", outputs={"executed": [], "message": "No matching commands found."})
                except Exception:
                    pass
                return {'executed': [], 'message': 'No matching commands found.'}

            prompt = {
                'available_commands': candidate_cmds,
                'input_text': user_text
            }
            chosen = infer_command(prompt)

            cmd_meta = next((c for c in candidate_cmds if c['name'] == chosen['command_name']), None)
            if cmd_meta:
                executed = process_commands(chosen['command_name'], cmd_meta['type'], chosen.get('parameters'))
            else:
                executed = []

            try:
                MagicWindow(None, "Gator.process_user_input:exit", outputs={"executed_count": len(executed)})
            except Exception:
                pass
            return {'executed': executed}
        except Exception as e:
            try:
                MagicWindow(None, "Gator.process_user_input:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    class ConversationTree:
        def __init__(self, client):
            try:
                MagicWindow(None, "Gator.ConversationTree.__init__:entry")
            except Exception:
                pass
            try:
                self.client = client
                self.collection = client.get_or_create_collection("conversation_tree")
                self.temp_input_leaf = None
                try:
                    MagicWindow(None, "Gator.ConversationTree.__init__:exit")
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ConversationTree.__init__:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def add_input_leaf(self, text, id):
            try:
                MagicWindow(None, "Gator.ConversationTree.add_input_leaf:entry", inputs={"text_len": len(text) if isinstance(text, str) else None, "id": id})
            except Exception:
                pass
            try:
                self.temp_input_leaf = {"text": text, "id": id}
                context = self.search_relevant_branches(text, id)
                try:
                    MagicWindow(None, "Gator.ConversationTree.add_input_leaf:exit", outputs={"context_preview": summarize(context)})
                except Exception:
                    pass
                return context
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ConversationTree.add_input_leaf:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def add_output_leaf(self, text, id):
            try:
                MagicWindow(None, "Gator.ConversationTree.add_output_leaf:entry", inputs={"id": id})
            except Exception:
                pass
            try:
                if not self.temp_input_leaf:
                    print("Error: No input leaf found to link output.")
                    try:
                        MagicWindow(None, "Gator.ConversationTree.add_output_leaf:no_input")
                    except Exception:
                        pass
                    return

                input_text = self.temp_input_leaf["text"]
                doc = f"Input: {input_text} | Output: {text}"
                meta = {"id": id, "type": "branch", "input": input_text, "output": text}
                emb = generate_embedding(input_text)
                if hasattr(emb, "tolist"):
                    emb = emb.tolist()

                record_id = str(uuid.uuid4())

                self.collection.add(
                    documents=[doc],
                    metadatas=[meta],
                    embeddings=[emb],
                    ids=[record_id]
                )
                self.temp_input_leaf = None
                try:
                    MagicWindow(None, "Gator.ConversationTree.add_output_leaf:exit", outputs={"stored_id": record_id})
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ConversationTree.add_output_leaf:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def search_relevant_branches(self, text, conv_id, top_k=3):
            try:
                MagicWindow(None, "Gator.ConversationTree.search_relevant_branches:entry", inputs={"conv_id": conv_id})
            except Exception:
                pass
            try:
                q_emb = generate_embedding(text).tolist()
                resp = self.collection.query(
                    query_embeddings=[q_emb],
                    n_results=100
                )

                docs = resp["documents"][0]
                metas = resp["metadatas"][0]
                dists = resp["distances"][0]

                candidates = []
                for doc, meta, dist in zip(docs, metas, dists):
                    if meta.get("id") == conv_id:
                        inp = meta.get("input")
                        out = meta.get("output")
                        if inp and out:
                            candidates.append({
                                "input": inp,
                                "output": out,
                                "score": 1.0 - dist
                            })

                if not candidates:
                    try:
                        MagicWindow(None, "Gator.ConversationTree.search_relevant_branches:exit", outputs={"count": 0})
                    except Exception:
                        pass
                    return []

                avg = sum(c["score"] for c in candidates) / len(candidates)
                above = [c for c in candidates if c["score"] >= avg]
                above.sort(key=lambda c: c["score"], reverse=True)

                top_branches = above[:top_k]
                seen = set()
                deduped = []
                for b in top_branches:
                    key = (b["input"].strip(), b["output"].strip())
                    if key not in seen:
                        seen.add(key)
                        deduped.append(b)

                try:
                    MagicWindow(None, "Gator.ConversationTree.search_relevant_branches:exit", outputs={"returned": summarize(deduped)})
                except Exception:
                    pass
                return deduped
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ConversationTree.search_relevant_branches:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

    class ProfileTree:
        def __init__(self, client, profile_type="user"):
            try:
                MagicWindow(None, "Gator.ProfileTree.__init__:entry", inputs={"profile_type": profile_type})
            except Exception:
                pass
            try:
                self.client = client
                self.profile_type = profile_type
                self.collection = client.get_or_create_collection(f"{profile_type}_tree")
                try:
                    MagicWindow(None, "Gator.ProfileTree.__init__:exit")
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ProfileTree.__init__:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def create_branch(self, profile_id, base_data):
            try:
                MagicWindow(None, "Gator.ProfileTree.create_branch:entry", inputs={"profile_id": profile_id})
            except Exception:
                pass
            try:
                metadata = {
                    "type": self.profile_type,
                    f"{self.profile_type}_id": profile_id,
                    "base_data": json.dumps(base_data),
                    "leaves": json.dumps([])
                }
                self.collection.add(
                    documents=[f"{self.profile_type.capitalize()} Profile: {base_data['name']}"],
                    metadatas=[metadata],
                    ids=[profile_id]
                )
                try:
                    MagicWindow(None, "Gator.ProfileTree.create_branch:exit", outputs={"profile_id": profile_id})
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ProfileTree.create_branch:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def update_base(self, profile_id, key, value):
            try:
                MagicWindow(None, "Gator.ProfileTree.update_base:entry", inputs={"profile_id": profile_id, "key": key})
            except Exception:
                pass
            try:
                profile_data = self.collection.get(ids=[profile_id])
                if not profile_data["metadatas"]:
                    print(f"{self.profile_type.capitalize()} not found.")
                    try:
                        MagicWindow(None, "Gator.ProfileTree.update_base:not_found", inputs={"profile_id": profile_id})
                    except Exception:
                        pass
                    return

                metadata = profile_data["metadatas"][0]
                base_data = json.loads(metadata.get("base_data", "{}"))
                base_data[key] = value
                metadata["base_data"] = json.dumps(base_data)

                self.collection.update(
                    ids=[profile_id],
                    metadatas=[metadata]
                )
                try:
                    MagicWindow(None, "Gator.ProfileTree.update_base:exit", outputs={"profile_id": profile_id})
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ProfileTree.update_base:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def add_leaf(self, profile_id, text):
            try:
                MagicWindow(None, "Gator.ProfileTree.add_leaf:entry", inputs={"profile_id": profile_id})
            except Exception:
                pass
            try:
                profile_data = self.collection.get(ids=[profile_id])
                md = profile_data["metadatas"][0]
                leaves = json.loads(md["leaves"])
                leaves.append(text)
                md["leaves"] = json.dumps(leaves)

                self.collection.update(
                    ids=[profile_id],
                    metadatas=[md]
                )
                try:
                    MagicWindow(None, "Gator.ProfileTree.add_leaf:exit", outputs={"new_leaves_count": len(leaves)})
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.ProfileTree.add_leaf:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def get_base_attribute(self, profile_id, key):
            try:
                MagicWindow(None, "Gator.ProfileTree.get_base_attribute:entry", inputs={"profile_id": profile_id, "key": key})
            except Exception:
                pass
            profile_data = self.collection.get(ids=[profile_id])
            if not profile_data["metadatas"]:
                try:
                    MagicWindow(None, "Gator.ProfileTree.get_base_attribute:not_found", inputs={"profile_id": profile_id})
                except Exception:
                    pass
                return None
            md = profile_data["metadatas"][0]
            base_data = json.loads(md["base_data"])
            val = base_data.get(key)
            try:
                MagicWindow(None, "Gator.ProfileTree.get_base_attribute:exit", outputs={"value_preview": summarize(val)})
            except Exception:
                pass
            return val

        def search_leaves(self, profile_id, query, top_k=3):
            try:
                MagicWindow(None, "Gator.ProfileTree.search_leaves:entry", inputs={"profile_id": profile_id, "query_len": len(query) if isinstance(query, str) else None})
            except Exception:
                pass
            profile_data = self.collection.get(ids=[profile_id])
            md = profile_data["metadatas"][0]
            leaves = json.loads(md["leaves"])
            if not leaves:
                try:
                    MagicWindow(None, "Gator.ProfileTree.search_leaves:exit", outputs={"result": []})
                except Exception:
                    pass
                return []

            leaf_embeddings = [generate_embedding(leaf) for leaf in leaves]
            query_embedding = generate_embedding(query)

            similarities = [
                cosine_similarity(query_embedding.reshape(1, -1), leaf_emb.reshape(1, -1))[0][0]
                for leaf_emb in leaf_embeddings
            ]

            avg = sum(similarities) / len(similarities)
            scored = [(leaf, score) for leaf, score in zip(leaves, similarities) if score >= avg]
            scored.sort(key=lambda x: x[1], reverse=True)

            seen = set()
            deduped = []
            for leaf, score in scored:
                if leaf not in seen:
                    seen.add(leaf)
                    deduped.append(leaf)
                if len(deduped) >= top_k:
                    break

            try:
                MagicWindow(None, "Gator.ProfileTree.search_leaves:exit", outputs={"returned_count": len(deduped)})
            except Exception:
                pass
            return deduped

    class KnowledgeTree:
        def __init__(self, client):
            try:
                MagicWindow(None, "Gator.KnowledgeTree.__init__:entry")
            except Exception:
                pass
            try:
                self.client = client
                self.collection = client.get_or_create_collection("knowledge_tree")
                try:
                    MagicWindow(None, "Gator.KnowledgeTree.__init__:exit")
                except Exception:
                    pass
            except Exception as e:
                try:
                    MagicWindow(None, "Gator.KnowledgeTree.__init__:error", extra={"exception": str(e)})
                except Exception:
                    pass
                raise

        def store_tagged_content(self, tagged_data, collection_name="knowledge_tree"):
            try:
                MagicWindow(None, "Gator.KnowledgeTree.store_tagged_content:entry", inputs={"count": len(tagged_data)})
            except Exception:
                pass
            passages = [entry["answer"] for entry in tagged_data]
            tags = [entry["tag"] for entry in tagged_data]
            ids = [str(uuid.uuid4()) for _ in passages]
            embeddings = [generate_embedding(p) for p in passages]

            self.collection.add(
                documents=passages,
                metadatas=[{"tag": tag, "source": collection_name} for tag in tags],
                embeddings=[emb.tolist() for emb in embeddings],
                ids=ids
            )
            print(f"Stored {len(passages)} tagged entries in {collection_name}.")
            try:
                MagicWindow(None, "Gator.KnowledgeTree.store_tagged_content:exit", outputs={"stored": len(passages)})
            except Exception:
                pass

        def cluster_branches(self, collection_name="knowledge_tree", num_clusters=5):
            try:
                MagicWindow(None, "Gator.KnowledgeTree.cluster_branches:entry", inputs={"num_clusters": num_clusters})
            except Exception:
                pass
            collection = self.collection
            passages = collection.get()["documents"]

            if not passages:
                try:
                    MagicWindow(None, "Gator.KnowledgeTree.cluster_branches:exit", outputs={"clusters": {}})
                except Exception:
                    pass
                return {}

            embeddings = generate_embedding(passages)
            if hasattr(embeddings, "numpy"):
                embeddings = embeddings.numpy()

            k = min(num_clusters, len(passages))
            kmeans = KMeans(n_clusters=k, random_state=0).fit(embeddings)

            clustered_branches = {i: [] for i in range(k)}
            for idx, label in enumerate(kmeans.labels_):
                clustered_branches[label].append(passages[idx])

            try:
                MagicWindow(None, "Gator.KnowledgeTree.cluster_branches:exit", outputs={"num_clusters": k})
            except Exception:
                pass
            return clustered_branches

        def search_relevant_content(self, query, collection_name="knowledge_tree", top_k=5):
            try:
                MagicWindow(None, "Gator.KnowledgeTree.search_relevant_content:entry", inputs={"query_len": len(query) if isinstance(query, str) else None})
            except Exception:
                pass
            query_emb = generate_embedding(query)
            resp = self.collection.query(
                query_embeddings=[query_emb.tolist()],
                n_results=top_k
            )

            docs = resp["documents"][0]
            metas = resp["metadatas"][0]
            distances = resp["distances"][0]

            results = []
            for passage, meta, dist in zip(docs, metas, distances):
                results.append({
                    "passage": passage,
                    "score": dist,
                    "tag": meta.get("tag")
                })

            try:
                MagicWindow(None, "Gator.KnowledgeTree.search_relevant_content:exit", outputs={"returned": len(results)})
            except Exception:
                pass
            return results

        def process_answers_and_search(self, query, answers, collection_name="knowledge_tree", num_clusters=5):
            try:
                MagicWindow(None, "Gator.KnowledgeTree.process_answers_and_search:entry", inputs={"query_len": len(query) if isinstance(query, str) else None})
            except Exception:
                pass
            if answers is None:
                answers = []

            tagged_data = []
            tagged_data.append({"answer": query, "tag": "query", "parent_query": None})
            for answer_info in answers:
                if isinstance(answer_info, dict) and answer_info.get("tag") is not None:
                    tagged_data.append({
                        "answer": answer_info.get("answer"),
                        "tag": answer_info.get("tag"),
                        "parent_query": query
                    })
                elif isinstance(answer_info, str):
                    tagged_data.append({
                        "answer": answer_info,
                        "tag": "fact",
                        "parent_query": query
                    })

            self.store_tagged_content(tagged_data, collection_name=collection_name)

            collection = self.collection
            documents = collection.get()["documents"]
            if not documents:
                try:
                    MagicWindow(None, "Gator.KnowledgeTree.process_answers_and_search:exit", outputs={"filtered": []})
                except Exception:
                    pass
                return ""

            embeddings = generate_embedding(documents)
            if hasattr(embeddings, "numpy"):
                embeddings = embeddings.numpy()
            elif isinstance(embeddings, list):
                embeddings = np.array(embeddings)

            embeddings = embeddings.astype(np.float64)

            k = min(num_clusters, len(documents))
            kmeans = KMeans(n_clusters=k, random_state=0).fit(embeddings)

            query_embedding = generate_embedding(query)
            if hasattr(query_embedding, "numpy"):
                query_embedding = query_embedding.numpy()

            query_cluster = kmeans.predict([query_embedding])[0]

            cluster_indices = [i for i, label in enumerate(kmeans.labels_) if label == query_cluster]
            cluster_embeddings = [embeddings[i] for i in cluster_indices]
            cluster_passages = [documents[i] for i in cluster_indices]

            from sklearn.metrics.pairwise import cosine_similarity

            similarities = cosine_similarity([query_embedding], cluster_embeddings)[0]
            average_score = similarities.mean()

            relevant_passages = []
            for score, passage in zip(similarities, cluster_passages):
                if score >= average_score:
                    relevant_passages.append(passage)

            new_content = [entry["answer"] for entry in tagged_data if entry["tag"] != "query"]
            combined = list(set(new_content + relevant_passages))
            filtered = [
                text for text in combined
                if len(text.strip()) > 1 and text.strip() != query.strip()
            ]

            try:
                MagicWindow(None, "Gator.KnowledgeTree.process_answers_and_search:exit", outputs={"filtered_count": len(filtered)})
            except Exception:
                pass
            return filtered

def _safe_to_device(t: torch.Tensor, device: Optional[torch.device]):
    try:
        MagicWindow(None, "_safe_to_device:entry", inputs={"tensor_shape": getattr(t, "shape", None), "device": str(device)})
    except Exception:
        pass
    try:
        out = t.to(device) if (device is not None and t is not None) else t
        try:
            MagicWindow(None, "_safe_to_device:exit", outputs={"out_shape": getattr(out, "shape", None)})
        except Exception:
            pass
        return out
    except Exception as e:
        try:
            MagicWindow(None, "_safe_to_device:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def stable_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    try:
        MagicWindow(None, "stable_softmax:entry", inputs={"logits_shape": getattr(logits, "shape", None), "dim": dim})
    except Exception:
        pass
    try:
        orig_dtype = logits.dtype
        probs = F.softmax(logits.to(torch.float32), dim=dim)
        out = probs.to(orig_dtype)
        try:
            MagicWindow(None, "stable_softmax:exit", outputs={"probs_shape": getattr(out, "shape", None)})
        except Exception:
            pass
        return out
    except Exception as e:
        try:
            MagicWindow(None, "stable_softmax:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    try:
        MagicWindow(None, "repeat_kv:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None), "n_rep": n_rep})
    except Exception:
        pass
    try:
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            try:
                MagicWindow(None, "repeat_kv:exit", outputs={"out_shape": hidden_states.shape})
            except Exception:
                pass
            return hidden_states
        hidden_states2 = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        out = hidden_states2.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        try:
            MagicWindow(None, "repeat_kv:exit", outputs={"out_shape": getattr(out, "shape", None)})
        except Exception:
            pass
        return out
    except Exception as e:
        try:
            MagicWindow(None, "repeat_kv:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    try:
        MagicWindow(None, "rotate_half:entry", inputs={"x_shape": getattr(x, "shape", None)})
    except Exception:
        pass
    try:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        out = torch.stack((-x2, x1), dim=-1).flatten(-2)
        try:
            MagicWindow(None, "rotate_half:exit", outputs={"out_shape": getattr(out, "shape", None)})
        except Exception:
            pass
        return out
    except Exception as e:
        try:
            MagicWindow(None, "rotate_half:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def default_rope_init(config: Any, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, float]:
    try:
        MagicWindow(None, "default_rope_init:entry", inputs={"qk_rope_head_dim": getattr(config, "qk_rope_head_dim", None), "head_dim": getattr(config, "head_dim", None)})
    except Exception:
        pass
    try:
        rotary_dim = getattr(config, "qk_rope_head_dim", None) or getattr(config, "head_dim", None)
        if rotary_dim is None:
            raise ValueError("default_rope_init requires config.qk_rope_head_dim or config.head_dim")
        if rotary_dim % 2 != 0:
            rotary_dim += 1
        freq_count = rotary_dim // 2
        i = torch.arange(freq_count, dtype=torch.float32)
        inv_freq = 1.0 / (10000 ** (i / float(freq_count)))
        inv_freq = _safe_to_device(inv_freq, device)
        try:
            MagicWindow(None, "default_rope_init:exit", outputs={"freq_count": freq_count})
        except Exception:
            pass
        return inv_freq, 1.0
    except Exception as e:
        try:
            MagicWindow(None, "default_rope_init:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def mscale_rope_init(config: Any, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, float]:
    try:
        MagicWindow(None, "mscale_rope_init:entry", inputs={"config_summary": summarize(getattr(config, "rope_scaling", None))})
    except Exception:
        pass
    try:
        inv_freq, base_scale = default_rope_init(config, device)
        scaling = float(base_scale)
        scaling_cfg = getattr(config, "rope_scaling", None)
        if isinstance(scaling_cfg, dict):
            factor = float(scaling_cfg.get("factor", 1.0))
            mscale_all_dim = int(scaling_cfg.get("mscale_all_dim", 0))
            if factor > 1.0 and mscale_all_dim:
                mscale = 0.1 * mscale_all_dim * math.log(float(factor)) + 1.0
                scaling = scaling * (mscale * mscale)
            else:
                scaling = scaling * float(factor)
        try:
            MagicWindow(None, "mscale_rope_init:exit", outputs={"scaling": scaling})
        except Exception:
            pass
        return inv_freq, scaling
    except Exception as e:
        try:
            MagicWindow(None, "mscale_rope_init:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def linear_rope_init(config: Any, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, float]:
    try:
        MagicWindow(None, "linear_rope_init:entry", inputs={"rope_min_period": getattr(config, "rope_min_period", None), "rope_max_period": getattr(config, "rope_max_period", None)})
    except Exception:
        pass
    try:
        rotary_dim = getattr(config, "qk_rope_head_dim", None) or getattr(config, "head_dim", None)
        if rotary_dim is None:
            raise ValueError("linear_rope_init requires config.qk_rope_head_dim or config.head_dim")
        if rotary_dim % 2 != 0:
            rotary_dim += 1
        freq_count = rotary_dim // 2
        min_period = float(getattr(config, "rope_min_period", 1.0))
        max_period = float(getattr(config, "rope_max_period", 10000.0))
        freqs = torch.linspace(1.0 / max_period, 1.0 / min_period, steps=freq_count, dtype=torch.float32)
        freqs = _safe_to_device(freqs, device)
        try:
            MagicWindow(None, "linear_rope_init:exit", outputs={"freq_count": freq_count})
        except Exception:
            pass
        return freqs, 1.0
    except Exception as e:
        try:
            MagicWindow(None, "linear_rope_init:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def rotary_interp_init(config: Any, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, float]:
    try:
        MagicWindow(None, "rotary_interp_init:entry", inputs={"rope_interp_alpha": getattr(config, "rope_interp_alpha", None)})
    except Exception:
        pass
    try:
        alpha = float(getattr(config, "rope_interp_alpha", 0.0))
        geom_inv, _ = default_rope_init(config, device)
        lin_inv, _ = linear_rope_init(config, device)
        inv_freq = (1.0 - alpha) * geom_inv + alpha * lin_inv
        try:
            MagicWindow(None, "rotary_interp_init:exit", outputs={"inv_freq_len": getattr(inv_freq, "shape", None)})
        except Exception:
            pass
        return inv_freq, 1.0
    except Exception as e:
        try:
            MagicWindow(None, "rotary_interp_init:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def alibi_rope_init(config: Any, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, float]:
    try:
        MagicWindow(None, "alibi_rope_init:entry", inputs={"head_dim": getattr(config, "head_dim", None)})
    except Exception:
        pass
    try:
        rotary_dim = getattr(config, "qk_rope_head_dim", getattr(config, "head_dim", 64))
        if rotary_dim % 2 != 0:
            rotary_dim += 1
        freq_count = rotary_dim // 2
        inv_freq = torch.ones(freq_count, dtype=torch.float32) * 1e-6
        scaling = float(getattr(config, "alibi_slope_scale", 1.0))
        inv_freq = _safe_to_device(inv_freq, device)
        try:
            MagicWindow(None, "alibi_rope_init:exit", outputs={"freq_count": freq_count, "scaling": scaling})
        except Exception:
            pass
        return inv_freq, scaling
    except Exception as e:
        try:
            MagicWindow(None, "alibi_rope_init:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def build_alibi_bias(max_len: int, num_heads: int, device: Optional[torch.device] = None, dtype=torch.float32) -> torch.Tensor:
    try:
        MagicWindow(None, "build_alibi_bias:entry", inputs={"max_len": max_len, "num_heads": num_heads})
    except Exception:
        pass
    try:
        def get_slopes(n):
            def get_pow2(n):
                m = 1
                while m < n:
                    m *= 2
                return m

            m = get_pow2(n)
            slopes = torch.pow(2.0 ** (-(torch.arange(1, m + 1, dtype=torch.float32) / m)), 1.0)
            slopes = slopes[:n]
            if n > m:
                extra = torch.pow(2.0 ** (-(torch.arange(1, n - m + 1, dtype=torch.float32) / m)), 1.0)
                slopes = torch.cat([slopes, extra], dim=0)
            return slopes

        device = torch.device(device) if device is not None else None
        slopes = get_slopes(num_heads).to(device=device, dtype=dtype)
        positions = torch.arange(max_len, device=device, dtype=dtype)
        m = slopes.unsqueeze(-1) * positions.unsqueeze(0)
        bias = -m.unsqueeze(2).repeat(1, 1, max_len)
        out = bias.unsqueeze(0)
        try:
            MagicWindow(None, "build_alibi_bias:exit", outputs={"bias_shape": getattr(out, "shape", None)})
        except Exception:
            pass
        return out
    except Exception as e:
        try:
            MagicWindow(None, "build_alibi_bias:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def dynamic_rope_update(fn: Callable):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            MagicWindow(None, f"{fn.__name__}:dynamic_rope_update:entry", inputs={"args_len": len(args), "kwargs_keys": list(kwargs.keys())})
        except Exception:
            pass
        try:
            if len(args) == 0:
                raise RuntimeError("dynamic_rope_update must wrap a method bound to a module (self...)")
            self = args[0]
            position_ids = None
            for a in args[1:]:
                if isinstance(a, torch.LongTensor) or (isinstance(a, torch.Tensor) and a.dtype == torch.long):
                    position_ids = a
                    break
            if position_ids is None:
                position_ids = kwargs.get("position_ids", None)
            if position_ids is None:
                result = fn(*args, **kwargs)
                try:
                    MagicWindow(None, f"{fn.__name__}:dynamic_rope_update:exit", outputs={"result": summarize(result)})
                except Exception:
                    pass
                return result

            pos_max = int(position_ids.max().item()) if position_ids.numel() > 0 else 0
            needed_len = pos_max + 1

            try:
                cur_max = getattr(self, "max_seq_len_cached", None)
                rope_init_fn = getattr(self, "rope_init_fn", None)
            except Exception:
                cur_max = None
                rope_init_fn = None

            if rope_init_fn is not None and (cur_max is None or needed_len > cur_max):
                device = None
                if len(args) >= 2 and isinstance(args[1], torch.Tensor):
                    device = args[1].device
                else:
                    try:
                        device = next(self.parameters()).device
                    except Exception:
                        device = None
                try:
                    inv_freq, attention_scaling = rope_init_fn(self.config, device)
                except TypeError:
                    rotary_dim = getattr(self.config, "head_dim", 64)
                    if rotary_dim % 2 != 0:
                        rotary_dim += 1
                    freq_count = rotary_dim // 2
                    i = torch.arange(freq_count, dtype=torch.float32)
                    inv_freq = 1.0 / (10000 ** (i / float(freq_count)))
                    inv_freq = _safe_to_device(inv_freq, device)
                    attention_scaling = 1.0

                with torch.no_grad():
                    inv_freq = inv_freq.to(device)
                    if hasattr(self, "inv_freq"):
                        try:
                            self.inv_freq.data = inv_freq.data.clone()
                        except Exception:
                            self.register_buffer("inv_freq", inv_freq, persistent=True)
                    else:
                        self.register_buffer("inv_freq", inv_freq, persistent=True)
                    self.attention_scaling = attention_scaling
                    try:
                        self.max_seq_len_cached = max(needed_len, cur_max or 0)
                    except Exception:
                        self.max_seq_len_cached = needed_len

            result = fn(*args, **kwargs)
            try:
                MagicWindow(None, f"{fn.__name__}:dynamic_rope_update:exit", outputs={"result": summarize(result)})
            except Exception:
                pass
            return result
        except Exception as e:
            try:
                MagicWindow(None, f"{fn.__name__}:dynamic_rope_update:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    return wrapper

class CustomRotaryEmbedding(nn.Module):
    def __init__(self, config: Any, device: Optional[torch.device] = None):
        super().__init__()
        try:
            MagicWindow(None, "CustomRotaryEmbedding.__init__:entry", inputs={"rope_type": getattr(config, "rope_type", None)})
        except Exception:
            pass
        try:
            if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
                self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
            else:
                self.rope_type = getattr(config, "rope_type", "default")
            self.config = config
            self.max_seq_len_cached = getattr(config, "max_position_embeddings", None)
            self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

            inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
            self.register_buffer("inv_freq", inv_freq, persistent=True)
            self.original_inv_freq = self.inv_freq.clone() if self.inv_freq is not None else None

            self.register_buffer("_cached_cos", None, persistent=False)
            self.register_buffer("_cached_sin", None, persistent=False)
            self._cache_max_len = 0
            try:
                MagicWindow(None, "CustomRotaryEmbedding.__init__:exit", outputs={"rope_type": self.rope_type})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "CustomRotaryEmbedding.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x: torch.Tensor, position_ids: torch.LongTensor) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            MagicWindow(None, "CustomRotaryEmbedding.forward:entry", inputs={"x_shape": getattr(x, "shape", None), "pos_shape": getattr(position_ids, "shape", None)})
        except Exception:
            pass
        try:
            bsz, seq_len = position_ids.shape

            if self._cache_max_len >= seq_len and self._cached_cos is not None and self._cached_cos.device == x.device:
                cos = self._cached_cos[:seq_len].unsqueeze(0).expand(bsz, -1, -1).to(x.dtype)
                sin = self._cached_sin[:seq_len].unsqueeze(0).expand(bsz, -1, -1).to(x.dtype)
                try:
                    MagicWindow(None, "CustomRotaryEmbedding.forward:exit", outputs={"used_cache": True, "seq_len": seq_len})
                except Exception:
                    pass
                return cos, sin

            inv_freq = self.inv_freq
            inv_freq_expanded = inv_freq[None, :, None].float().expand(bsz, -1, -1).to(x.device)
            position_ids_expanded = position_ids[:, None, :].float()
            device_type = "cpu" if x.device.type == "mps" else x.device.type
            with torch.autocast(device_type=device_type, enabled=False):
                freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
                emb = torch.cat((freqs, freqs), dim=-1)
                cos = emb.cos() * float(self.attention_scaling)
                sin = emb.sin() * float(self.attention_scaling)

            try:
                MagicWindow(None, "CustomRotaryEmbedding.forward:exit", outputs={"seq_len": seq_len, "rotary_dim": cos.shape[-1]})
            except Exception:
                pass
            return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        except Exception as e:
            try:
                MagicWindow(None, "CustomRotaryEmbedding.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    @torch.no_grad()
    def precompute_cos_sin(self, max_len: int, device: Optional[torch.device] = None):
        try:
            MagicWindow(None, "CustomRotaryEmbedding.precompute_cos_sin:entry", inputs={"max_len": max_len})
        except Exception:
            pass
        try:
            device = torch.device(device) if device is not None else self.inv_freq.device
            inv_freq = self.inv_freq.to(device)
            pos = torch.arange(max_len, device=device).unsqueeze(1).float()
            freqs = (pos @ inv_freq.unsqueeze(0).float())
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = (emb.cos() * float(self.attention_scaling)).to(inv_freq.dtype)
            sin = (emb.sin() * float(self.attention_scaling)).to(inv_freq.dtype)
            self._cached_cos = cos
            self._cached_sin = sin
            self._cache_max_len = max_len
            try:
                MagicWindow(None, "CustomRotaryEmbedding.precompute_cos_sin:exit", outputs={"cached_max_len": max_len})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "CustomRotaryEmbedding.precompute_cos_sin:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    try:
        MagicWindow(None, "apply_rotary_pos_emb:entry", inputs={"q_shape": getattr(q, "shape", None), "k_shape": getattr(k, "shape", None)})
    except Exception:
        pass
    try:
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        rotary_dim = cos.shape[-1]

        q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

        q_embed_rot = (q_rot * cos) + (rotate_half(q_rot) * sin)
        k_embed_rot = (k_rot * cos) + (rotate_half(k_rot) * sin)

        q_embed = torch.cat([q_embed_rot, q_pass], dim=-1)
        k_embed = torch.cat([k_embed_rot, k_pass], dim=-1)

        try:
            MagicWindow(None, "apply_rotary_pos_emb:exit", outputs={"rotary_dim": rotary_dim})
        except Exception:
            pass
        return q_embed, k_embed
    except Exception as e:
        try:
            MagicWindow(None, "apply_rotary_pos_emb:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def apply_rotary_pos_emb_interleave(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    try:
        MagicWindow(None, "apply_rotary_pos_emb_interleave:entry", inputs={"q_shape": getattr(q, "shape", None), "k_shape": getattr(k, "shape", None)})
    except Exception:
        pass
    try:
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        b, h, s, d = q.shape

        if k.shape[1] == 1 and h != 1:
            k = k.expand(b, h, s, k.shape[-1])

        q_view = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
        k_view = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

        q_embed = (q_view * cos) + (rotate_half(q_view) * sin)
        k_embed = (k_view * cos) + (rotate_half(k_view) * sin)

        try:
            MagicWindow(None, "apply_rotary_pos_emb_interleave:exit", outputs={"out_shape": getattr(q_embed, "shape", None)})
        except Exception:
            pass
        return q_embed, k_embed
    except Exception as e:
        try:
            MagicWindow(None, "apply_rotary_pos_emb_interleave:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

def _build_flash_wrapper():
    try:
        MagicWindow(None, "_build_flash_wrapper:entry")
    except Exception:
        pass
    try:
        try:
            import flash_attn  # type: ignore
            has_flash = True
        except Exception:
            try:
                from flash_attn.flash_attn_interface import flash_attn_unpadded  # type: ignore
                has_flash = True
            except Exception:
                has_flash = False

        if not has_flash:
            try:
                MagicWindow(None, "_build_flash_wrapper:exit", outputs={"has_flash": False})
            except Exception:
                pass
            return None

        def flash_attention_forward(
            module: nn.Module,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            scaling: float,
            dropout: float = 0.0,
            **kwargs,
        ):
            try:
                MagicWindow(None, "flash_attention_forward:entry", inputs={"q_shape": getattr(query, "shape", None), "k_shape": getattr(key, "shape", None)})
            except Exception:
                pass
            try:
                b, h, s_q, d = query.shape
                _, _, s_k, _ = key.shape
                q2 = query.reshape(b * h, s_q, d)
                k2 = key.reshape(b * h, s_k, d)
                v2 = value.reshape(b * h, s_k, value.shape[-1])
                try:
                    out = getattr(flash_attn, "flash_attn_unpadded")(q2, k2, v2, dropout_p=dropout, softmax_scale=scaling)
                except Exception:
                    out = getattr(flash_attn, "flash_attn_forward")(q2, k2, v2)
                out = out.reshape(b, h, s_q, -1).transpose(1, 2).contiguous()
                try:
                    MagicWindow(None, "flash_attention_forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
                except Exception:
                    pass
                return out, None
            except Exception as e:
                warnings.warn(f"Flash-attention wrapper failed; falling back to eager. Error: {e}")
                try:
                    MagicWindow(None, "flash_attention_forward:error", extra={"exception": str(e)})
                except Exception:
                    pass
                return eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout, **kwargs)

        try:
            MagicWindow(None, "_build_flash_wrapper:exit", outputs={"has_flash": True})
        except Exception:
            pass
        return flash_attention_forward
    except Exception as e:
        try:
            MagicWindow(None, "_build_flash_wrapper:error", extra={"exception": str(e)})
        except Exception:
            pass
        return None

ALL_ATTENTION_FUNCTIONS: Dict[str, Callable[..., Tuple[torch.Tensor, Optional[torch.Tensor]]]] = {}
_flash_fn = _build_flash_wrapper()
if _flash_fn is not None:
    ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = _flash_fn
try:
    MagicWindow(None, "attention_registry:update", outputs={"registered_keys": list(ALL_ATTENTION_FUNCTIONS.keys())})
except Exception:
    pass

class KVLayerCache:
    def __init__(self):
        try:
            MagicWindow(None, "KVLayerCache.__init__:entry", inputs={})
        except Exception:
            pass
        try:
            self.keys_parts: List[torch.Tensor] = []
            self.values_parts: List[torch.Tensor] = []
            self.total_len: int = 0
            self.rotated: bool = False
            self.device: Optional[torch.device] = None
            self.dtype: Optional[torch.dtype] = None
            self.positions: List[torch.Tensor] = []
            self.prealloc_keys: Optional[torch.Tensor] = None
            self.prealloc_values: Optional[torch.Tensor] = None
            self.prealloc_write_ptr: int = 0
            self.prealloc_max_len: int = 0

            try:
                MagicWindow(None, "KVLayerCache.__init__:exit", outputs={"total_len": self.total_len})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVLayerCache.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def enable_prealloc(self, batch: int, heads: int, head_dim: int, max_len: int, device: Optional[torch.device] = None, dtype=torch.float32):
        try:
            MagicWindow(None, "KVLayerCache.enable_prealloc:entry", inputs={"batch": batch, "heads": heads, "head_dim": head_dim, "max_len": max_len, "device": str(device)})
        except Exception:
            pass
        try:
            device = device or (self.device or torch.device("cpu"))
            self.prealloc_keys = torch.zeros((batch, heads, max_len, head_dim), device=device, dtype=dtype)
            self.prealloc_values = torch.zeros((batch, heads, max_len, head_dim), device=device, dtype=dtype)
            self.prealloc_write_ptr = 0
            self.prealloc_max_len = max_len
            self.keys_parts = []
            self.values_parts = []
            self.positions = []
            self.total_len = 0
            self.device = device
            self.dtype = dtype
            try:
                MagicWindow(None, "KVLayerCache.enable_prealloc:exit", outputs={"prealloc_max_len": self.prealloc_max_len})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVLayerCache.enable_prealloc:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def append(self, keys: torch.Tensor, values: torch.Tensor, positions: Optional[torch.Tensor] = None, rotated: bool = False):
        try:
            MagicWindow(None, "KVLayerCache.append:entry", inputs={"keys_shape": getattr(keys, "shape", None), "values_shape": getattr(values, "shape", None), "rotated": rotated})
        except Exception:
            pass
        try:
            if keys is None or values is None:
                raise ValueError("keys and values must be provided")
            n = keys.shape[2]
            if self.prealloc_keys is not None:
                if self.prealloc_write_ptr + n <= self.prealloc_max_len:
                    self.prealloc_keys[:, :, self.prealloc_write_ptr : self.prealloc_write_ptr + n, :] = keys.to(self.prealloc_keys.dtype)
                    self.prealloc_values[:, :, self.prealloc_write_ptr : self.prealloc_write_ptr + n, :] = values.to(self.prealloc_values.dtype)
                    self.prealloc_write_ptr += n
                    self.total_len += n
                    try:
                        MagicWindow(None, "KVLayerCache.append:exit", outputs={"total_len": self.total_len, "prealloc_write_ptr": self.prealloc_write_ptr})
                    except Exception:
                        pass
                    return
            if self.device is None:
                self.device = keys.device
                self.dtype = keys.dtype
                self.rotated = rotated
            else:
                if keys.device != self.device:
                    keys = keys.to(self.device)
                    values = values.to(self.device)
                if keys.dtype != self.dtype:
                    keys = keys.to(self.dtype)
                    values = values.to(self.dtype)
                if self.rotated != rotated:
                    self.rotated = False

            self.keys_parts.append(keys)
            self.values_parts.append(values)
            if positions is not None:
                self.positions.append(positions.to(self.device))
            self.total_len += n
            try:
                MagicWindow(None, "KVLayerCache.append:exit", outputs={"total_len": self.total_len})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVLayerCache.append:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def concat(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        try:
            MagicWindow(None, "KVLayerCache.concat:entry", inputs={"total_len": self.total_len})
        except Exception:
            pass
        try:
            """Concatenate and return (keys, values) with shape (batch, heads, total_seq, dim)."""
            if self.total_len == 0:
                try:
                    MagicWindow(None, "KVLayerCache.concat:exit", outputs={"keys_shape": None, "values_shape": None})
                except Exception:
                    pass
                return None, None
            if self.prealloc_keys is not None:
                pre_k = self.prealloc_keys[:, :, : self.prealloc_write_ptr, :]
                pre_v = self.prealloc_values[:, :, : self.prealloc_write_ptr, :]
                if len(self.keys_parts) == 0:
                    try:
                        MagicWindow(None, "KVLayerCache.concat:exit", outputs={"keys_shape": getattr(pre_k, "shape", None)})
                    except Exception:
                        pass
                    return pre_k, pre_v
                else:
                    tail_k = torch.cat(self.keys_parts, dim=2)
                    tail_v = torch.cat(self.values_parts, dim=2)
                    keys = torch.cat([pre_k, tail_k], dim=2)
                    values = torch.cat([pre_v, tail_v], dim=2)
                    try:
                        MagicWindow(None, "KVLayerCache.concat:exit", outputs={"keys_shape": getattr(keys, "shape", None)})
                    except Exception:
                        pass
                    return keys, values
            else:
                keys = torch.cat(self.keys_parts, dim=2)
                values = torch.cat(self.values_parts, dim=2)
                try:
                    MagicWindow(None, "KVLayerCache.concat:exit", outputs={"keys_shape": getattr(keys, "shape", None)})
                except Exception:
                    pass
                return keys, values
        except Exception as e:
            try:
                MagicWindow(None, "KVLayerCache.concat:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def reset(self):
        try:
            MagicWindow(None, "KVLayerCache.reset:entry", inputs={})
        except Exception:
            pass
        try:
            self.keys_parts.clear()
            self.values_parts.clear()
            self.positions.clear()
            self.total_len = 0
            self.rotated = False
            self.device = None
            self.dtype = None
            self.prealloc_keys = None
            self.prealloc_values = None
            self.prealloc_write_ptr = 0
            self.prealloc_max_len = 0
            try:
                MagicWindow(None, "KVLayerCache.reset:exit", outputs={"total_len": self.total_len})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVLayerCache.reset:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


class KVCache:
    def __init__(self):
        try:
            MagicWindow(None, "KVCache.__init__:entry", inputs={})
        except Exception:
            pass
        try:
            self.layers: Dict[int, KVLayerCache] = {}
            self.is_updated: Dict[int, bool] = {}
            try:
                MagicWindow(None, "KVCache.__init__:exit", outputs={"layers_count": len(self.layers)})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVCache.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: Optional[Dict[str, Any]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            MagicWindow(None, "KVCache.update:entry", inputs={"layer_idx": layer_idx, "key_shape": getattr(key_states, "shape", None), "value_shape": getattr(value_states, "shape", None), "cache_kwargs": summarize(cache_kwargs)})
        except Exception:
            pass
        try:
            if cache_kwargs is None:
                cache_kwargs = {}
            rotate_in_cache = bool(cache_kwargs.get("rotate_in_cache", False))
            sin = cache_kwargs.get("sin", None)
            cos = cache_kwargs.get("cos", None)
            positions = cache_kwargs.get("cache_position", None)

            if layer_idx not in self.layers:
                self.layers[layer_idx] = KVLayerCache()
                self.is_updated[layer_idx] = False

            layer_cache = self.layers[layer_idx]
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

            if rotate_in_cache:
                layer_cache.append(key_states, value_states, positions, rotated=True)
                self.is_updated[layer_idx] = True
                out = layer_cache.concat()
                try:
                    MagicWindow(None, "KVCache.update:exit", outputs={"out_shapes": (getattr(out[0], "shape", None), getattr(out[1], "shape", None))})
                except Exception:
                    pass
                return out

            if (sin is not None and cos is not None) and cache_kwargs.get("store_rotated_if_possible", True):
                try:
                    _, _, seq_k, dim_k = key_states.shape
                    rotary_dim = sin.shape[-1]
                    if rotary_dim <= dim_k:
                        k_rot = key_states[..., :rotary_dim]
                        k_pass = key_states[..., rotary_dim:]
                        device_type = "cpu" if key_states.device.type == "mps" else key_states.device.type
                        with torch.autocast(device_type=device_type, enabled=False):
                            k_rot_r = (k_rot * cos.unsqueeze(1)) + (rotate_half(k_rot) * sin.unsqueeze(1))
                        k_rot_r = k_rot_r.to(key_states.dtype)
                        k_total = torch.cat([k_rot_r, k_pass], dim=-1)
                        layer_cache.append(k_total, value_states, positions, rotated=True)
                        self.is_updated[layer_idx] = True
                        out = layer_cache.concat()
                        try:
                            MagicWindow(None, "KVCache.update:exit", outputs={"out_shapes": (getattr(out[0], "shape", None), getattr(out[1], "shape", None))})
                        except Exception:
                            pass
                        return out
                except Exception:
                    # fall back to storing raw parts
                    layer_cache.append(key_states, value_states, positions, rotated=False)
                    self.is_updated[layer_idx] = True
                    out = layer_cache.concat()
                    try:
                        MagicWindow(None, "KVCache.update:exit:fallback", outputs={"out_shapes": (getattr(out[0], "shape", None), getattr(out[1], "shape", None))})
                    except Exception:
                        pass
                    return out

            layer_cache.append(key_states, value_states, positions, rotated=False)
            self.is_updated[layer_idx] = True
            out = layer_cache.concat()
            try:
                MagicWindow(None, "KVCache.update:exit", outputs={"out_shapes": (getattr(out[0], "shape", None), getattr(out[1], "shape", None))})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "KVCache.update:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        try:
            MagicWindow(None, "KVCache.get:entry", inputs={"layer_idx": layer_idx})
        except Exception:
            pass
        try:
            if layer_idx not in self.layers:
                try:
                    MagicWindow(None, "KVCache.get:exit", outputs={"keys_shape": None})
                except Exception:
                    pass
                return None, None
            out = self.layers[layer_idx].concat()
            try:
                MagicWindow(None, "KVCache.get:exit", outputs={"keys_shape": getattr(out[0], "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "KVCache.get:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def enable_prealloc_for_layer(self, layer_idx: int, batch: int, heads: int, head_dim: int, max_len: int, device: Optional[torch.device] = None, dtype=torch.float32):
        try:
            MagicWindow(None, "KVCache.enable_prealloc_for_layer:entry", inputs={"layer_idx": layer_idx, "max_len": max_len})
        except Exception:
            pass
        try:
            if layer_idx not in self.layers:
                self.layers[layer_idx] = KVLayerCache()
                self.is_updated[layer_idx] = False
            self.layers[layer_idx].enable_prealloc(batch, heads, head_dim, max_len, device=device, dtype=dtype)
            try:
                MagicWindow(None, "KVCache.enable_prealloc_for_layer:exit", outputs={"layer_idx": layer_idx})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVCache.enable_prealloc_for_layer:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def reset_layer(self, layer_idx: int):
        try:
            MagicWindow(None, "KVCache.reset_layer:entry", inputs={"layer_idx": layer_idx})
        except Exception:
            pass
        try:
            if layer_idx in self.layers:
                self.layers[layer_idx].reset()
                self.is_updated[layer_idx] = False
            try:
                MagicWindow(None, "KVCache.reset_layer:exit", outputs={"layer_idx": layer_idx})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVCache.reset_layer:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def reset_all(self):
        try:
            MagicWindow(None, "KVCache.reset_all:entry", inputs={})
        except Exception:
            pass
        try:
            for k in list(self.layers.keys()):
                self.reset_layer(k)
            try:
                MagicWindow(None, "KVCache.reset_all:exit", outputs={"layers_cleared": len(self.layers)})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "KVCache.reset_all:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    s_aux: Optional[torch.Tensor] = None,
    use_sinks: bool = False,
    **kwargs,
):
    try:
        MagicWindow(None, "eager_attention_forward:entry", inputs={"query_shape": getattr(query, "shape", None), "key_shape": getattr(key, "shape", None), "value_shape": getattr(value, "shape", None)})
    except Exception:
        pass
    try:
        key_states = repeat_kv(key, getattr(module, "num_key_value_groups", 1))
        value_states = repeat_kv(value, getattr(module, "num_key_value_groups", 1))

        attn_logits = torch.matmul(query, key_states.transpose(2, 3)) * scaling  # (B, H, Q, K)
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_logits = attn_logits + causal_mask

        if use_sinks and (s_aux is not None):
            sinks = s_aux.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
            combined = torch.cat([attn_logits, sinks], dim=-1)
            combined = combined - combined.max(dim=-1, keepdim=True).values  # stabilization
            probs = stable_softmax(combined, dim=-1)
            scores = probs[..., :-1]
            attn_weights = F.dropout(scores, p=dropout, training=module.training)
        else:
            attn_weights = stable_softmax(attn_logits, dim=-1)
            attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)

        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()  # (batch, seq, heads, head_dim)
        try:
            MagicWindow(None, "eager_attention_forward:exit", outputs={"attn_output_shape": getattr(attn_output, "shape", None), "attn_weights_shape": getattr(attn_weights, "shape", None)})
        except Exception:
            pass
        return attn_output, attn_weights
    except Exception as e:
        try:
            MagicWindow(None, "eager_attention_forward:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


class MagicAttention(nn.Module):
    def __init__(self, config: Any, layer_idx: int):
        try:
            MagicWindow(None, "MagicAttention.__init__:entry", inputs={"layer_idx": layer_idx, "config_summary": summarize({k: getattr(config, k) for k in ["num_attention_heads", "hidden_size"] if hasattr(config, k)})})
        except Exception:
            pass
        try:
            super().__init__()
            self.config = config
            self.layer_idx = layer_idx

            self.num_heads = config.num_attention_heads
            self.num_key_value_heads = getattr(config, "num_key_value_heads", self.num_heads)
            self.num_key_value_groups = self.num_heads // self.num_key_value_heads
            self.hidden_size = config.hidden_size

            # head dims
            self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
            self.qk_head_dim = getattr(config, "qk_head_dim", self.head_dim)
            self.v_head_dim = getattr(config, "v_head_dim", self.head_dim)

            assert self.head_dim > 0
            assert (self.head_dim % 2) == 0, "head_dim must be even for RoPE"

            # RoPE split dims
            self.qk_rope_head_dim = getattr(config, "qk_rope_head_dim", self.qk_head_dim)
            self.qk_nope_head_dim = getattr(config, "qk_nope_head_dim", max(0, self.qk_head_dim - self.qk_rope_head_dim))
            self.rope_interleave = getattr(config, "rope_interleave", False)

            # LoRA/compressed-kv hooks
            self.q_lora_rank = getattr(config, "q_lora_rank", None)
            self.kv_lora_rank = getattr(config, "kv_lora_rank", None)

            # projections
            if self.q_lora_rank is None:
                self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=getattr(config, "attention_bias", False))
            else:
                self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=getattr(config, "attention_bias", False))
                self.q_a_layernorm = nn.LayerNorm(self.q_lora_rank)
                self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

            if self.kv_lora_rank is not None and hasattr(config, "qk_rope_head_dim"):
                # compressed MQA-like KV path
                self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=getattr(config, "attention_bias", False))
                self.kv_a_layernorm = nn.LayerNorm(self.kv_lora_rank)
                self.kv_b_proj = nn.Linear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False)
                self.k_proj = None
                self.v_proj = None
                # Keys/values from compressed path are already per-head, so don't repeat later
                self.num_key_value_groups = 1
            else:
                # simple K/V projections (may be fewer KV heads)
                self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=getattr(config, "attention_bias", False))
                self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=getattr(config, "attention_bias", False))

            # output projection uses v_head_dim * num_heads
            self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=getattr(config, "attention_bias", False))

            # sinks (GptOss style)
            self.sinks = nn.Parameter(torch.empty(self.num_heads)) if getattr(config, "use_sinks", False) else None
            if self.sinks is not None:
                nn.init.normal_(self.sinks, std=0.02)

            self.attention_dropout = getattr(config, "attention_dropout", 0.0)
            self.scaling = float(self.qk_head_dim ** -0.5)
            self.is_causal = True

            try:
                MagicWindow(None, "MagicAttention.__init__:exit", outputs={"num_heads": self.num_heads, "head_dim": self.head_dim})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicAttention.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[KVCache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        try:
            MagicWindow(None, "MagicAttention.forward:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None), "cache_present": past_key_value is not None})
        except Exception:
            pass
        try:
            bsz, seqlen, _ = hidden_states.shape
            if self.q_lora_rank is None:
                q = self.q_proj(hidden_states)
            else:
                q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
            q = q.view(bsz, seqlen, self.num_heads, self.qk_head_dim).transpose(1, 2)
            if self.qk_nope_head_dim > 0:
                q_pass, q_rot = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
            else:
                q_pass = None
                q_rot = q
            if self.kv_lora_rank is not None and hasattr(self, "kv_a_proj_with_mqa"):
                compressed_kv = self.kv_a_proj_with_mqa(hidden_states)  # (B, seq, kv_lora_rank + rope_dim)
                k_pass_raw, k_rot_raw = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                k_pass_full = self.kv_b_proj(self.kv_a_layernorm(k_pass_raw)).view(bsz, seqlen, self.num_heads, (self.qk_nope_head_dim + self.v_head_dim)).transpose(1, 2)
                k_pass, value_states = torch.split(k_pass_full, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
                k_rot = k_rot_raw.view(bsz, 1, seqlen, self.qk_rope_head_dim)
            else:
                k_full = self.k_proj(hidden_states).view(bsz, seqlen, self.num_key_value_heads, self.head_dim).transpose(1, 2)
                v_full = self.v_proj(hidden_states).view(bsz, seqlen, self.num_key_value_heads, self.head_dim).transpose(1, 2)
                k_pass, value_states = k_full, v_full
                k_rot = None
            cos, sin = position_embeddings  # expect shaped (batch, seq, rotary_dim)
            if self.qk_rope_head_dim != self.qk_head_dim:
                if k_rot is None:
                    k_rot = k_pass[..., : self.qk_rope_head_dim]
                    k_pass = k_pass[..., self.qk_rope_head_dim :]
            else:
                if k_rot is None:
                    k_rot = k_pass
                    k_pass = None
            if self.rope_interleave:
                if k_rot.shape[1] == 1 and q_rot.shape[1] != 1:
                    k_rot = k_rot.expand(bsz, q_rot.shape[1], seqlen, k_rot.shape[-1])
                q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
            else:
                q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
            if q_pass is None:
                query_states = q_rot
            else:
                query_states = torch.cat((q_pass, q_rot), dim=-1)

            if k_pass is None:
                key_states = k_rot
            else:
                k_rot = k_rot.expand(*k_pass.shape[:-1], -1)
                key_states = torch.cat((k_pass, k_rot), dim=-1)
            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
            padded_for_flash = False
            if getattr(self.config, "_attn_implementation", "eager") == "flash_attention_2" and self.qk_head_dim != self.v_head_dim:
                pad_amount = self.qk_head_dim - self.v_head_dim
                if pad_amount > 0:
                    value_states = F.pad(value_states, [0, pad_amount])
                    padded_for_flash = True
            attention_interface: Callable = eager_attention_forward
            if getattr(self.config, "_attn_implementation", "eager") != "eager":
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                s_aux=(self.sinks if self.sinks is not None else None),
                use_sinks=(self.sinks is not None),
            )
            if padded_for_flash and (self.qk_head_dim != self.v_head_dim):
                attn_output = attn_output[:, :, :, : self.v_head_dim]
            attn_output = attn_output.reshape(bsz, seqlen, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            try:
                MagicWindow(None, "MagicAttention.forward:exit", outputs={"attn_output_shape": getattr(attn_output, "shape", None)})
            except Exception:
                pass
            return attn_output, attn_weights
        except Exception as e:
            try:
                MagicWindow(None, "MagicAttention.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class GatorIndex:
    def __init__(self, vector_size: int, gator, collection_name: str = "knowledge_tree", embedding_fn=None):
        try:
            MagicWindow(None, "GatorIndex.__init__:entry", inputs={"vector_size": vector_size, "collection_name": collection_name})
        except Exception:
            pass
        try:
            self.vector_size = int(vector_size)
            self.gator = gator
            self.collection_name = collection_name
            coll = None
            if hasattr(self.gator, f"{collection_name}_tree"):
                tree = getattr(self.gator, f"{collection_name}_tree")
                coll = getattr(tree, "collection", None)
            if coll is None and hasattr(self.gator, collection_name):
                possible = getattr(self.gator, collection_name)
                coll = getattr(possible, "collection", None) or possible
            if coll is None and hasattr(self.gator, "client"):
                try:
                    coll = self.gator.client.get_or_create_collection(collection_name)
                except Exception:
                    coll = None
            if coll is None:
                raise ValueError(f"Could not resolve collection '{collection_name}' inside provided Gator instance.")
            self.collection = coll
            if embedding_fn is not None:
                self._embedding_fn = embedding_fn
            else:
                if "generate_embedding" in globals():
                    self._embedding_fn = lambda texts, task="retrieval.passage": generate_embedding(texts).numpy()
                elif hasattr(self.gator, "generate_embedding"):
                    self._embedding_fn = lambda texts, task="retrieval.passage": self.gator.generate_embedding(texts, task=task).numpy()
                else:
                    self._embedding_fn = None
            self._passage_embed_cache = {}  # id -> np.array
            try:
                MagicWindow(None, "GatorIndex.__init__:exit", outputs={"collection_resolved": bool(self.collection)})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "GatorIndex.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def is_initialized(self):
        try:
            MagicWindow(None, "GatorIndex.is_initialized:entry", inputs={})
        except Exception:
            pass
        try:
            res = True
            try:
                MagicWindow(None, "GatorIndex.is_initialized:exit", outputs={"result": res})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "GatorIndex.is_initialized:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def init_index(self):
        try:
            MagicWindow(None, "GatorIndex.init_index:entry", inputs={})
        except Exception:
            pass
        try:
            try:
                MagicWindow(None, "GatorIndex.init_index:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "GatorIndex.init_index:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _parse_chroma_query_result(self, results):
        try:
            MagicWindow(None, "GatorIndex._parse_chroma_query_result:entry", inputs={"result_summary": summarize(results)})
        except Exception:
            pass
        try:
            if results is None:
                try:
                    MagicWindow(None, "GatorIndex._parse_chroma_query_result:exit", outputs={"parsed": []})
                except Exception:
                    pass
                return []
            if isinstance(results, dict) and "results" in results:
                r = results["results"]
                if isinstance(r, list) and len(r) > 0 and isinstance(r[0], list):
                    parsed = r[0]
                    try:
                        MagicWindow(None, "GatorIndex._parse_chroma_query_result:exit", outputs={"parsed_len": len(parsed)})
                    except Exception:
                        pass
                    return parsed
                elif isinstance(r, list) and r and isinstance(r[0], dict) and "document" in r[0]:
                    try:
                        MagicWindow(None, "GatorIndex._parse_chroma_query_result:exit", outputs={"parsed_len": len(r)})
                    except Exception:
                        pass
                    return r
                else:
                    try:
                        MagicWindow(None, "GatorIndex._parse_chroma_query_result:exit", outputs={"parsed": []})
                    except Exception:
                        pass
                    return []
            if isinstance(results, list):
                if len(results) > 0 and isinstance(results[0], dict):
                    try:
                        MagicWindow(None, "GatorIndex._parse_chroma_query_result:exit", outputs={"parsed_len": len(results)})
                    except Exception:
                        pass
                    return results
            try:
                MagicWindow(None, "GatorIndex._parse_chroma_query_result:exit", outputs={"parsed": []})
            except Exception:
                pass
            return []
        except Exception as e:
            try:
                MagicWindow(None, "GatorIndex._parse_chroma_query_result:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _ensure_vec(self, vec):
        try:
            MagicWindow(None, "GatorIndex._ensure_vec:entry", inputs={"vec_shape": getattr(vec, "shape", None)})
        except Exception:
            pass
        try:
            v = np.asarray(vec, dtype="float32").reshape(-1)
            if v.shape[0] != self.vector_size:
                if v.shape[0] < self.vector_size:
                    pad = np.zeros((self.vector_size - v.shape[0],), dtype="float32")
                    v = np.concatenate([v, pad])
                else:
                    v = v[: self.vector_size]
            try:
                MagicWindow(None, "GatorIndex._ensure_vec:exit", outputs={"vec_len": v.shape[0]})
            except Exception:
                pass
            return v
        except Exception as e:
            try:
                MagicWindow(None, "GatorIndex._ensure_vec:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def get_top_docs(self, question_hidden_states: np.ndarray, n_docs=5) -> tuple[np.ndarray, np.ndarray]:
        try:
            MagicWindow(None, "GatorIndex.get_top_docs:entry", inputs={"q_shape": getattr(question_hidden_states, "shape", None), "n_docs": n_docs})
        except Exception:
            pass
        try:
            q = np.asarray(question_hidden_states, dtype="float32")
            if q.ndim == 1:
                q = q.reshape(1, -1)
            B = q.shape[0]
            ids_batch = []
            vectors_batch = []

            try:
                results = self.collection.query(query_embeddings=[vec.tolist() for vec in q], n_results=n_docs)
                parsed = []
                if isinstance(results, dict) and "results" in results:
                    r = results["results"]
                    if len(r) == B and all(isinstance(rr, list) for rr in r):
                        parsed = r
                    elif len(r) == 1 and isinstance(r[0], list) and len(r[0]) == n_docs:
                        parsed = [r[0] for _ in range(B)]
                    else:
                        parsed = []
                        for vec in q:
                            parsed.append(self._parse_chroma_query_result(self.collection.query(query_embeddings=[vec.tolist()], n_results=n_docs)))
                else:
                    parsed = []
                    for vec in q:
                        parsed.append(self._parse_chroma_query_result(self.collection.query(query_embeddings=[vec.tolist()], n_results=n_docs)))
            except Exception:
                parsed = []
                for vec in q:
                    try:
                        r = self.collection.query(query_embeddings=[vec.tolist()], n_results=n_docs)
                        parsed.append(self._parse_chroma_query_result(r))
                    except Exception:
                        parsed.append([])

            for hits in parsed:
                ids = []
                vecs = []
                for hit in hits[:n_docs]:
                    hit_id = None
                    doc_text = None
                    metadata = {}
                    if isinstance(hit, dict):
                        hit_id = hit.get("id")
                        doc_text = hit.get("document") or (hit.get("documents")[0] if isinstance(hit.get("documents"), list) else None)
                        metadata = hit.get("metadata", {}) or {}
                    if hit_id is None and isinstance(metadata, dict):
                        hit_id = metadata.get("id")
                    if hit_id is None:
                        hit_id = str(hash(doc_text)) if doc_text else ""
                    ids.append(hit_id)

                    vec = None
                    if hit_id in self._passage_embed_cache:
                        vec = self._passage_embed_cache[hit_id]
                    else:
                        if isinstance(hit, dict):
                            vec_field = hit.get("embedding") or hit.get("document_embedding") or hit.get("vector")
                            if vec_field is not None:
                                vec = np.asarray(vec_field, dtype="float32")
                        if vec is None and doc_text and self._embedding_fn is not None:
                            try:
                                emb = self._embedding_fn(doc_text, task="retrieval.passage")
                                vec = np.asarray(emb, dtype="float32").reshape(-1)
                                self._passage_embed_cache[hit_id] = vec
                            except Exception:
                                vec = np.zeros((self.vector_size,), dtype="float32")
                        if vec is None:
                            vec = np.zeros((self.vector_size,), dtype="float32")
                    vec = self._ensure_vec(vec)
                    vecs.append(vec)
                while len(ids) < n_docs:
                    ids.append("")
                    vecs.append(np.zeros((self.vector_size,), dtype="float32"))
                ids_batch.append(ids[:n_docs])
                vectors_batch.append(np.stack(vecs[:n_docs], axis=0).astype("float32"))

            ids_arr = np.array(ids_batch)
            vecs_arr = np.array(vectors_batch, dtype="float32")
            try:
                MagicWindow(None, "GatorIndex.get_top_docs:exit", outputs={"ids_shape": getattr(ids_arr, "shape", None), "vecs_shape": getattr(vecs_arr, "shape", None)})
            except Exception:
                pass
            return ids_arr, vecs_arr
        except Exception as e:
            try:
                MagicWindow(None, "GatorIndex.get_top_docs:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def get_doc_dicts(self, doc_ids: np.ndarray) -> list[dict]:
        try:
            MagicWindow(None, "GatorIndex.get_doc_dicts:entry", inputs={"doc_ids_shape": getattr(doc_ids, "shape", None)})
        except Exception:
            pass
        try:
            out = []
            for row in doc_ids:
                ids = [str(i) for i in row if i not in (None, "", -1)]
                titles = []
                texts = []
                if ids:
                    try:
                        res = self.collection.get(ids=ids)
                    except Exception:
                        res = {"documents": [], "metadatas": [], "ids": []}
                    for _id in ids:
                        if "ids" in res and _id in res["ids"]:
                            idx = res["ids"].index(_id)
                            doc = res.get("documents", [])[idx] if res.get("documents") and len(res["documents"]) > idx else ""
                            meta = res.get("metadatas", [])[idx] if res.get("metadatas") and len(res["metadatas"]) > idx else {}
                        else:
                            doc = ""
                            meta = {}
                        titles.append(meta.get("title", "") or meta.get("tag", "") or "")
                        texts.append(doc)
                while len(titles) < row.shape[0]:
                    titles.append("")
                    texts.append("")
                out.append({"title": titles, "text": texts})
            try:
                MagicWindow(None, "GatorIndex.get_doc_dicts:exit", outputs={"num_queries": len(out)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "GatorIndex.get_doc_dicts:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


class GatorExpert(nn.Module):
    def __init__(self, hidden_dim: int, doc_dim: int):
        try:
            MagicWindow(None, "GatorExpert.__init__:entry", inputs={"hidden_dim": hidden_dim, "doc_dim": doc_dim})
        except Exception:
            pass
        try:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.doc_dim = doc_dim
            self.doc_to_hidden = nn.Linear(doc_dim, hidden_dim, bias=False)
            self.token_to_hidden = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.gate = nn.Parameter(torch.tensor(1.0))
            try:
                MagicWindow(None, "GatorExpert.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "GatorExpert.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, token_inputs: torch.Tensor, doc_vectors: torch.Tensor):
        try:
            MagicWindow(None, "GatorExpert.forward:entry", inputs={"token_shape": getattr(token_inputs, "shape", None), "doc_vec_shape": getattr(doc_vectors, "shape", None)})
        except Exception:
            pass
        try:
            d_h = self.doc_to_hidden(doc_vectors)
            t_h = self.token_to_hidden(token_inputs)
            combined = t_h + self.gate * d_h
            out = self.out_proj(F.gelu(combined))
            try:
                MagicWindow(None, "GatorExpert.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "GatorExpert.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


def sequential_gemm(token_states, expert_weights, tokens_per_expert):
    try:
        MagicWindow(None, "sequential_gemm:entry", inputs={"token_shape": getattr(token_states, "shape", None), "weights_shape": getattr(expert_weights, "shape", None)})
    except Exception:
        pass
    try:
        num_tokens = token_states.shape[0]
        out_features = expert_weights.shape[-1]
        output = torch.zeros(num_tokens, out_features, dtype=token_states.dtype, device=token_states.device)

        cumsum_num_tokens = torch.cumsum(tokens_per_expert.to(device=token_states.device), dim=0)
        zero_tensor = torch.zeros(1, dtype=torch.long, device=cumsum_num_tokens.device)
        cumsum_num_tokens = torch.cat((zero_tensor, cumsum_num_tokens))

        for expert_num in range(expert_weights.shape[0]):
            start = cumsum_num_tokens[expert_num].item()
            end = cumsum_num_tokens[expert_num + 1].item()
            if end <= start:
                continue
            tokens = token_states[start:end]
            out = torch.matmul(tokens, expert_weights[expert_num])
            output[start:end] = out
        try:
            MagicWindow(None, "sequential_gemm:exit", outputs={"output_shape": getattr(output, "shape", None)})
        except Exception:
            pass
        return output
    except Exception as e:
        try:
            MagicWindow(None, "sequential_gemm:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


def moe_forward(x_flat: torch.Tensor, selected_experts: torch.LongTensor, routing_weights: torch.Tensor, experts: nn.ModuleList):
    try:
        MagicWindow(None, "moe_forward:entry", inputs={"x_flat_shape": getattr(x_flat, "shape", None), "selected_shape": getattr(selected_experts, "shape", None)})
    except Exception:
        pass
    try:
        T, H = x_flat.shape
        E = len(experts)
        top_k = selected_experts.shape[1]
        device = x_flat.device
        expert_outs = torch.zeros((E, T, H), device=device, dtype=x_flat.dtype)
        final = torch.zeros_like(x_flat)

        for e in range(E):
            mask = (selected_experts == e).any(dim=-1)
            if not mask.any():
                continue
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            inp = x_flat[idx]
            out_e = experts[e](inp)
            expert_outs[e, idx] = out_e

        Tidx = torch.arange(T, device=device)
        for k in range(top_k):
            sel = selected_experts[:, k]
            w = routing_weights[:, k].unsqueeze(-1)
            final += expert_outs[sel, Tidx, :] * w

        try:
            MagicWindow(None, "moe_forward:exit", outputs={"final_shape": getattr(final, "shape", None)})
        except Exception:
            pass
        return final, expert_outs
    except Exception as e:
        try:
            MagicWindow(None, "moe_forward:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise


class MoEForwardFunction(Function):
    @staticmethod
    def forward(ctx, x_flat, selected_experts, routing_weights, experts_params, gate_up, down, shared_expert_state):
        try:
            MagicWindow(None, "MoEForwardFunction.forward:entry", inputs={"x_flat_shape": getattr(x_flat, "shape", None)})
        except Exception:
            pass
        try:
            out, expert_outs = moe_forward(x_flat, selected_experts, routing_weights, experts_params)
            ctx.save_for_backward(x_flat, selected_experts, routing_weights)
            ctx.experts_params = experts_params
            ctx.expert_outs = expert_outs
            try:
                MagicWindow(None, "MoEForwardFunction.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "MoEForwardFunction.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    @staticmethod
    def backward(ctx, *grad_outputs) -> Tuple[Optional[torch.Tensor], Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
        try:
            MagicWindow(None, "MoEForwardFunction.backward:entry", inputs={"grad_shapes": [getattr(g, "shape", None) for g in grad_outputs]})
        except Exception:
            pass

        try:
            if not grad_outputs:
                try:
                    MagicWindow(None, "MoEForwardFunction.backward:no_grad_outputs", outputs={})
                except Exception:
                    pass
                return (None, None, None, None, None, None, None)

            grad_out_flat = grad_outputs[0]

            saved = ctx.saved_tensors
            x_flat, selected_experts, routing_weights = saved

            try:
                MagicWindow(None, "MoEForwardFunction.backward:exit", outputs={"returned_grad_shape": getattr(grad_out_flat, "shape", None)})
            except Exception:
                pass

            return (grad_out_flat.clone(), None, None, None, None, None, None)

        except Exception as e:
            try:
                MagicWindow(None, "MoEForwardFunction.backward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        try:
            MagicWindow(None, "RMSNorm.__init__:entry", inputs={"dim": dim})
        except Exception:
            pass
        try:
            super().__init__()
            self.eps = eps
            self.scale = nn.Parameter(torch.ones(dim))
            try:
                MagicWindow(None, "RMSNorm.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "RMSNorm.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "RMSNorm.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            orig_dtype = x.dtype
            x_f = x.float()
            rms = torch.sqrt(torch.mean(x_f * x_f, dim=-1, keepdim=True) + self.eps)
            x_norm = x_f / rms
            out = (x_norm * self.scale).to(orig_dtype)
            try:
                MagicWindow(None, "RMSNorm.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "RMSNorm.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class LayerNormWrapper(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        try:
            MagicWindow(None, "LayerNormWrapper.__init__:entry", inputs={"dim": dim})
        except Exception:
            pass
        try:
            super().__init__()
            self.ln = nn.LayerNorm(dim, eps=eps)
            try:
                MagicWindow(None, "LayerNormWrapper.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "LayerNormWrapper.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "LayerNormWrapper.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            out = self.ln(x)
            try:
                MagicWindow(None, "LayerNormWrapper.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "LayerNormWrapper.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

def get_norm(norm_type: str, dim: int, **kwargs) -> nn.Module:
    try:
        MagicWindow(None, "get_norm:entry", inputs={"norm_type": norm_type, "dim": dim})
    except Exception:
        pass
    try:
        t = (norm_type or "rmsnorm").lower()
        if t in ("rms", "rmsnorm"):
            res = RMSNorm(dim, **kwargs)
        elif t in ("layer", "layernorm"):
            res = LayerNormWrapper(dim, **kwargs)
        elif t in ("none", "identity"):
            res = nn.Identity()
        else:
            raise ValueError(f"Unknown norm_type {norm_type}")
        try:
            MagicWindow(None, "get_norm:exit", outputs={"norm": type(res).__name__})
        except Exception:
            pass
        return res
    except Exception as e:
        try:
            MagicWindow(None, "get_norm:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

class RotaryPositionalEncoding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        try:
            MagicWindow(None, "RotaryPositionalEncoding.__init__:entry", inputs={"head_dim": head_dim, "max_seq_len": max_seq_len})
        except Exception:
            pass
        try:
            super().__init__()
            if head_dim % 2 != 0:
                raise ValueError("head_dim must be even for RoPE")
            inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
            t = torch.arange(max_seq_len).float()
            freqs = torch.einsum("i,j->ij", t, inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            self.register_buffer("cos", torch.cos(emb), persistent=False)
            self.register_buffer("sin", torch.sin(emb), persistent=False)
            try:
                MagicWindow(None, "RotaryPositionalEncoding.__init__:exit", outputs={"cos_shape": getattr(self.cos, "shape", None)})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "RotaryPositionalEncoding.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def apply_rotary(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0):
        try:
            MagicWindow(None, "RotaryPositionalEncoding.apply_rotary:entry", inputs={"q_shape": getattr(q, "shape", None), "k_shape": getattr(k, "shape", None)})
        except Exception:
            pass
        try:
            seq_len = q.shape[2]
            cos = self.cos[offset: offset + seq_len].to(q.device).type(q.dtype)[None, None, :, :]
            sin = self.sin[offset: offset + seq_len].to(q.device).type(q.dtype)[None, None, :, :]

            def rotate(x):
                x1 = x[..., ::2]
                x2 = x[..., 1::2]
                xr = torch.stack([-x2, x1], dim=-1).reshape_as(x)
                return xr

            q_out = q * cos + rotate(q) * sin
            k_out = k * cos + rotate(k) * sin
            try:
                MagicWindow(None, "RotaryPositionalEncoding.apply_rotary:exit", outputs={"q_out_shape": getattr(q_out, "shape", None)})
            except Exception:
                pass
            return q_out, k_out
        except Exception as e:
            try:
                MagicWindow(None, "RotaryPositionalEncoding.apply_rotary:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class RelativePositionBias(nn.Module):
    def __init__(self, n_heads: int, num_buckets: int = 32, max_distance: int = 128, bidirectional: bool = False):
        try:
            MagicWindow(None, "RelativePositionBias.__init__:entry", inputs={"n_heads": n_heads, "num_buckets": num_buckets})
        except Exception:
            pass
        try:
            super().__init__()
            self.n_heads = n_heads
            self.num_buckets = num_buckets
            self.max_distance = max_distance
            self.bidirectional = bidirectional
            self.rel_bias = nn.Parameter(torch.zeros(n_heads, num_buckets))
            try:
                MagicWindow(None, "RelativePositionBias.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "RelativePositionBias.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _relative_bucket(self, relative: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "RelativePositionBias._relative_bucket:entry", inputs={"relative_shape": getattr(relative, "shape", None)})
        except Exception:
            pass
        try:
            n = -relative.long()
            if self.bidirectional:
                num_buckets = self.num_buckets // 2
                ret = (n < 0).long() * num_buckets
                n = torch.abs(n)
            else:
                num_buckets = self.num_buckets
                ret = torch.zeros_like(n)
                n = torch.max(n, torch.zeros_like(n))
            max_exact = num_buckets // 2
            is_small = n < max_exact
            n_float = n.float()
            denom = max(self.max_distance, max_exact + 1)
            scaled = (torch.log(n_float / max_exact + 1e-6) / math.log(denom / max_exact + 1e-6)) * (num_buckets - max_exact)
            val_if_large = max_exact + scaled.long()
            val_if_large = torch.min(val_if_large, torch.full_like(val_if_large, num_buckets - 1))
            ret = ret + torch.where(is_small, n, val_if_large)
            ret = ret.long()
            try:
                MagicWindow(None, "RelativePositionBias._relative_bucket:exit", outputs={"ret_shape": getattr(ret, "shape", None)})
            except Exception:
                pass
            return ret
        except Exception as e:
            try:
                MagicWindow(None, "RelativePositionBias._relative_bucket:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, seq_q: int, seq_k: int, device: torch.device):
        try:
            MagicWindow(None, "RelativePositionBias.forward:entry", inputs={"seq_q": seq_q, "seq_k": seq_k})
        except Exception:
            pass
        try:
            context_pos = torch.arange(seq_q, device=device)[:, None]
            memory_pos = torch.arange(seq_k, device=device)[None, :]
            relative = memory_pos - context_pos
            relative = relative.long()
            buckets = self._relative_bucket(relative)
            bias = self.rel_bias[:, buckets]
            try:
                MagicWindow(None, "RelativePositionBias.forward:exit", outputs={"bias_shape": getattr(bias, "shape", None)})
            except Exception:
                pass
            return bias
        except Exception as e:
            try:
                MagicWindow(None, "RelativePositionBias.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        try:
            MagicWindow(None, "SwiGLUFFN.__init__:entry", inputs={"d_model": d_model, "d_ff": d_ff})
        except Exception:
            pass
        try:
            super().__init__()
            self.w1 = nn.Linear(d_model, d_ff)
            self.w2 = nn.Linear(d_model, d_ff)
            self.proj = nn.Linear(d_ff, d_model)
            try:
                MagicWindow(None, "SwiGLUFFN.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "SwiGLUFFN.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "SwiGLUFFN.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            out = self.proj(F.silu(self.w1(x)) * self.w2(x))
            try:
                MagicWindow(None, "SwiGLUFFN.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "SwiGLUFFN.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

def exists(x: Any) -> bool:
    return x is not None

def default(val: Optional[Any], d: Any) -> Any:
    return val if exists(val) else d

def safe_tuple(x):
    return x if isinstance(x, tuple) else (x,)

class LearnableFilterbank(nn.Module):
    def __init__(self, n_mels: int = 80, kernel_size: int = 1024, hop: int = 256, init_scale: float = 0.01, use_log: bool = True):
        super().__init__()
        self.n_mels = n_mels
        self.hop = hop
        self.conv = nn.Conv1d(1, n_mels, kernel_size=kernel_size, stride=hop, padding=kernel_size//2, bias=True)
        nn.init.normal_(self.conv.weight, mean=0.0, std=init_scale)
        nn.init.zeros_(self.conv.bias)
        self.use_log = use_log

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        out = self.conv(waveform)
        out = F.relu(out)
        if self.use_log:
            out = torch.log1p(out)
        return out

def l2norm(x: np.ndarray, axis=-1, eps=1e-12):
    denom = np.linalg.norm(x, axis=axis, keepdims=True) + eps
    return x / denom

class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 4))
        self.fc2 = nn.Linear(max(channels // reduction, 4), channels)

    def forward(self, x):
        B, C = x.shape[:2]
        s = F.adaptive_avg_pool2d(x, (1,1)).view(B, C)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).view(B, C, 1, 1)
        return x * s

class BackboneFeatureExtractor:
    def __init__(self, model_name: str = BACKBONE_MODEL, device: str = DEVICE, fuse_attention: bool = True):
        self.device = device
        self.model_name = model_name
        try:
            self.model = timm.create_model(model_name, pretrained=True, features_only=True).to(device).eval()
            self.features_only = True
        except Exception:
            self.model = timm.create_model(model_name, pretrained=True).to(device).eval()
            self.features_only = False
        try:
            default_cfg = getattr(self.model, 'default_cfg', None)
            if default_cfg and 'input_size' in default_cfg:
                self.input_size = default_cfg['input_size'][1]
            else:
                self.input_size = 224
        except Exception:
            self.input_size = 224
        self.fuse_attention = fuse_attention
        self._fusion_module: Optional[nn.Module] = None
        self._torch_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1).to(self.device)
        self._torch_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1).to(self.device)

    def _lazy_init_fusion(self, channel_count: int):
        recreate = False
        if self._fusion_module is None:
            recreate = True
        else:
            try:
                existing = self._fusion_module[1].in_channels
                if existing != channel_count:
                    recreate = True
            except Exception:
                recreate = True
        if recreate:
            self._fusion_module = nn.Sequential(
                nn.AdaptiveAvgPool2d((1,1)),
                nn.Conv2d(channel_count, max(channel_count // 8, 4), kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(channel_count // 8, 4), channel_count, kernel_size=1),
                nn.Sigmoid()
            ).to(self.device)

    def preprocess_image(self, img_bgr: np.ndarray) -> torch.Tensor:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (self.input_size, self.input_size))
        t = torch.from_numpy(img_resized).permute(2, 0, 1).float().to(self.device) / 255.0
        t = (t - self._torch_mean) / self._torch_std
        return t.unsqueeze(0)

    def _fuse_feature_maps(self, feat_list: List[torch.Tensor]) -> torch.Tensor:
        sizes = [f.shape[-2:] for f in feat_list]
        tgt_h = max(s[0] for s in sizes)
        tgt_w = max(s[1] for s in sizes)
        resized = []
        for f in feat_list:
            if f.shape[-2:] != (tgt_h, tgt_w):
                resized.append(F.interpolate(f, size=(tgt_h, tgt_w), mode='bilinear', align_corners=False))
            else:
                resized.append(f)
        x = torch.cat(resized, dim=1)  # B x C_total x H x W
        if self.fuse_attention:
            self._lazy_init_fusion(x.shape[1])
            gate = self._fusion_module(x)
            x = x * gate
        return x

    def extract(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t = self.preprocess_image(img_bgr)
        with torch.no_grad():
            if self.features_only:
                feats = self.model(t)  # list of BxCxHxW
                final = feats[-1]
                to_fuse = feats[-3:] if len(feats) >= 3 else feats[-2:]
                fused = self._fuse_feature_maps(to_fuse)
                g = F.adaptive_avg_pool2d(final, (1,1)).squeeze().cpu().numpy()
                mid_arr = fused.squeeze().cpu().numpy()
                return g.reshape(-1), mid_arr
            else:
                out = self.model(t)
                if isinstance(out, torch.Tensor):
                    g = out.squeeze().cpu().numpy()
                    mid_arr = g.reshape(1, 1, -1) if g.ndim == 1 else np.zeros((g.shape[0], 1, 1), dtype=np.float32)
                    return g.reshape(-1), mid_arr
                else:
                    g = np.zeros((512,), dtype=np.float32)
                    mid_arr = np.zeros((256,1,1), dtype=np.float32)
                    return g, mid_arr

    def patch_embed_batch(self, patches: List[np.ndarray], augment: bool = False) -> np.ndarray:
        if len(patches) == 0:
            return np.zeros((0, 0), dtype=np.float32)
        batch = []
        for p in patches:
            p_rgb = cv2.cvtColor(cv2.resize(p, (self.input_size, self.input_size)), cv2.COLOR_BGR2RGB)
            if augment:
                alpha = np.random.uniform(0.95, 1.05)
                p_rgb = np.clip(p_rgb * alpha, 0, 255).astype(np.uint8)
            batch.append(p_rgb.transpose(2,0,1) / 255.0)
        batch_t = torch.tensor(np.stack(batch)).float().to(self.device)
        mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(self.device)
        std  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(self.device)
        batch_t = (batch_t - mean) / std
        with torch.no_grad():
            if self.features_only:
                feats = self.model(batch_t)  # list of B x C x H x W
                to_fuse = feats[-3:] if len(feats) >= 3 else feats[-2:]
                fused = self._fuse_feature_maps(to_fuse)  # B x C_total x H x W
                pooled = F.adaptive_avg_pool2d(fused, (1,1)).squeeze(-1).squeeze(-1)  # B x C_total
                return pooled.cpu().numpy()
            else:
                out = self.model(batch_t)
                if isinstance(out, torch.Tensor) and out.ndim >= 2:
                    pooled = F.adaptive_avg_pool2d(out, (1,1)).squeeze(-1).squeeze(-1)
                    return pooled.cpu().numpy()
                else:
                    pooled = []
                    for p in batch:
                        pooled.append(np.mean(p, axis=(1,2)))
                    return np.stack(pooled, axis=0).astype(np.float32)

def compute_saliency_map(img_bgr: np.ndarray) -> np.ndarray:
    try:
        saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
        success, sal_map = saliency.computeSaliency(img_bgr)
        if success:
            sm = (sal_map - sal_map.min()) / (sal_map.max() - sal_map.min() + 1e-12)
            return sm.astype(np.float32)
    except Exception:
        pass
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    lap = (lap - lap.min()) / (lap.max() - lap.min() + 1e-12)
    return lap.astype(np.float32)

def detect_keypoints_and_crops(img_bgr: np.ndarray,
                               method: str = 'orb',
                               top_k: int = MAX_PATCHES,
                               patch_size: int = PATCH_SIZE,
                               spatial_bucket: Tuple[int,int] = (4,4),
                               use_saliency_budget: bool = True,
                               dense_grid: bool = False
                              ) -> Tuple[List[np.ndarray], List[Tuple[int,int]]]:
    H, W = img_bgr.shape[:2]
    if dense_grid:
        stride = max(8, patch_size // 2)
        xs = list(range(patch_size//2, W - patch_size//2 + 1, stride))
        ys = list(range(patch_size//2, H - patch_size//2 + 1, stride))
        coords = [(x,y) for y in ys for x in xs]
        if len(coords) > top_k:
            if use_saliency_budget:
                sal = compute_saliency_map(img_bgr)
                vals = [sal[y,x] for (x,y) in coords]
                idxs = np.argsort(vals)[-top_k:]
            else:
                idxs = np.random.choice(len(coords), top_k, replace=False)
            coords = [coords[i] for i in idxs]
        patches = []
        for (x,y) in coords:
            x1 = max(0, x - patch_size//2); y1 = max(0, y - patch_size//2)
            x2 = min(W, x1 + patch_size); y2 = min(H, y1 + patch_size)
            patches.append(img_bgr[y1:y2, x1:x2].copy())
        return patches, coords
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    method = method.lower()
    kps = []
    if method == 'orb':
        detector = cv2.ORB_create(nfeatures=top_k*3)
        kps = detector.detect(gray, None)
    elif method == 'sift':
        try:
            detector = cv2.SIFT_create()
            kps = detector.detect(gray, None)
        except Exception:
            detector = cv2.ORB_create(nfeatures=top_k*3)
            kps = detector.detect(gray, None)
    elif method == 'fast':
        detector = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)
        kps = detector.detect(gray, None)
    else:
        raise ValueError("Unknown method: choose 'orb', 'sift', or 'fast'")
    kps = sorted(kps, key=lambda k: -getattr(k, 'response', 0))[:max(4*top_k, top_k*3)]
    buckets_x, buckets_y = spatial_bucket
    grid = [[[] for _ in range(buckets_x)] for _ in range(buckets_y)]
    sal = compute_saliency_map(img_bgr) if use_saliency_budget else None
    for kp in kps:
        x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
        bx = min(buckets_x-1, max(0, int(x / (W / buckets_x))))
        by = min(buckets_y-1, max(0, int(y / (H / buckets_y))))
        score = getattr(kp, 'response', 0)
        sscore = score * (sal[y, x] + 1e-6) if sal is not None else score
        grid[by][bx].append((kp, sscore))
    selected = []
    per_cell = max(1, top_k // (buckets_x*buckets_y))
    for by in range(buckets_y):
        for bx in range(buckets_x):
            cell = grid[by][bx]
            if not cell:
                continue
            cell_sorted = sorted(cell, key=lambda t: -t[1])[:per_cell]
            selected.extend([t[0] for t in cell_sorted])
    selected = sorted(selected, key=lambda k: -getattr(k, 'response', 0))[:top_k]
    patches = []
    coords = []
    for kp in selected:
        x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
        x1 = max(0, x - patch_size//2); y1 = max(0, y - patch_size//2)
        x2 = min(W, x1 + patch_size); y2 = min(H, y1 + patch_size)
        patch = img_bgr[y1:y2, x1:x2].copy()
        if patch.size == 0:
            continue
        patches.append(patch)
        coords.append((x,y))
    return patches, coords

class NetVLAD(nn.Module):
    def __init__(self, num_clusters: int = NETVLAD_CLUSTERS, dim: int = 512, ghost_clusters: int = 0, final_pca_dim: Optional[int] = None):
        super().__init__()
        self.num_clusters = num_clusters
        self.ghost_clusters = ghost_clusters
        self.K_total = num_clusters + ghost_clusters
        self.dim = dim
        self.conv = nn.Conv1d(dim, self.K_total, kernel_size=1, bias=True)
        self.clusters = nn.Parameter(torch.randn(self.K_total, dim))
        if final_pca_dim is not None and final_pca_dim > 0:
            self.final_proj = nn.Linear(self.num_clusters * dim, final_pca_dim, bias=False)
        else:
            self.final_proj = None
        nn.init.constant_(self.conv.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        assert D == self.dim, f"NetVLAD input dim {D} != configured dim {self.dim}"
        soft = self.conv(x.transpose(1,2))  # B x K_total x N
        soft = F.softmax(soft, dim=1)
        soft_exp = soft.unsqueeze(3)  # B x K_total x N x 1
        x_exp = x.unsqueeze(1)        # B x 1 x N x D
        clusters = self.clusters.unsqueeze(0).unsqueeze(2)  # 1 x K_total x 1 x D
        resid = x_exp - clusters  # B x K_total x N x D
        weighted = (soft_exp * resid).sum(dim=2)  # B x K_total x D
        if self.ghost_clusters > 0:
            weighted_main = weighted[:, :self.num_clusters, :]
        else:
            weighted_main = weighted
        vlad = weighted_main.view(B, -1)  # B x (K*D)
        vlad = torch.sign(vlad) * torch.sqrt(torch.abs(vlad) + 1e-12)
        vlad = F.normalize(vlad, p=2, dim=1)
        if self.final_proj is not None:
            vlad = self.final_proj(vlad)
            vlad = F.normalize(vlad, p=2, dim=1)
        return vlad

    def init_from_kmeans(self, kmeans: MiniBatchKMeans):
        centers = kmeans.cluster_centers_
        K_available, d = centers.shape
        take_K = min(self.K_total, K_available)
        with torch.no_grad():
            self.clusters[:take_K].copy_(torch.tensor(centers[:take_K], dtype=torch.float32))
            if take_K == self.K_total:
                w = torch.tensor(centers[:take_K], dtype=torch.float32).view(take_K, d, 1)
                if self.conv.weight.shape == w.shape:
                    self.conv.weight.copy_(w)
            if self.conv.bias is not None:
                self.conv.bias.zero_()

def compute_vlad_residuals(patch_embeds: Any,
                              kmeans: MiniBatchKMeans,
                              pca_whiten: Optional[PCA] = None,
                              spatial_bins: Optional[List[Tuple[int,int]]] = None) -> np.ndarray:
    if isinstance(patch_embeds, dict):
        embeds = patch_embeds.get('embeds', np.zeros((0, 512), dtype=np.float32))
        coords = patch_embeds.get('coords', [])
        H = patch_embeds.get('H', None)
        W = patch_embeds.get('W', None)
    else:
        embeds = np.asarray(patch_embeds)
        coords = None
        H = None
        W = None
    if embeds.size == 0:
        D = embeds.shape[1] if embeds.ndim == 2 else 512
        return np.zeros(kmeans.n_clusters * D, dtype=np.float32)
    if spatial_bins is None or coords is None:
        D = embeds.shape[1]
        K = kmeans.n_clusters
        assignments = kmeans.predict(embeds)
        centers = kmeans.cluster_centers_
        vlad = np.zeros((K, D), dtype=np.float32)
        for k in range(K):
            mask = (assignments == k)
            if not np.any(mask):
                continue
            residuals = embeds[mask] - centers[k]
            vlad[k, :] = residuals.sum(axis=0)
        vlad = vlad.reshape(-1)
        vlad = np.sign(vlad) * np.sqrt(np.abs(vlad) + 1e-12)
        vlad = vlad / (np.linalg.norm(vlad) + 1e-12)
        if pca_whiten is not None:
            try:
                vlad = pca_whiten.transform(vlad.reshape(1, -1)).reshape(-1)
            except Exception:
                pass
        return vlad
    else:
        H = int(H or 1)
        W = int(W or 1)
        parts = []
        for (nx, ny) in spatial_bins:
            xs = np.linspace(0, W, nx+1).astype(int)
            ys = np.linspace(0, H, ny+1).astype(int)
            for ix in range(nx):
                for iy in range(ny):
                    x0, x1 = xs[ix], xs[ix+1]
                    y0, y1 = ys[iy], ys[iy+1]
                    mask = np.array([(x>=x0 and x < x1 and y>=y0 and y<y1) for (x,y) in coords], dtype=bool)
                    if not np.any(mask):
                        parts.append(np.zeros(kmeans.n_clusters * embeds.shape[1], dtype=np.float32))
                        continue
                    sub_vlad = compute_vlad_residuals(embeds[mask], kmeans, pca_whiten=None, spatial_bins=None)
                    parts.append(sub_vlad)
        v = np.concatenate(parts, axis=0)
        v = v / (np.linalg.norm(v) + 1e-12)
        if pca_whiten is not None:
            try:
                v = pca_whiten.transform(v.reshape(1, -1)).reshape(-1)
            except Exception:
                pass
        return v

class HandFrameNet(nn.Module):
    def __init__(self, input_dim:int, out_dim:int=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, max(512, input_dim//2)),
            nn.ReLU(),
            nn.Linear(max(512, input_dim//2), out_dim),
            nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)


# noinspection PyDefaultArgument
def handcrafted_multi_scale_frames(img_bgr: np.ndarray, scales: List[float] = [1.0, 0.75, 0.5], use_clahe: bool=True,
                                     use_glcm: bool=False, transform_net: Optional[HandFrameNet]=None) -> List[np.ndarray]:
    frames = []
    for s in scales:
        h, w = img_bgr.shape[:2]
        neww, newh = max(32, int(w*s)), max(32, int(h*s))
        small = cv2.resize(img_bgr, (neww, newh))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray_proc = clahe.apply(gray)
        else:
            gray_proc = gray
        hog_feat = hog(gray_proc, pixels_per_cell=(16,16), cells_per_block=(2,2), feature_vector=True)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [32], [0,180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [32], [0,256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [32], [0,256]).flatten()
        color_hist = np.concatenate([h_hist, s_hist, v_hist])
        color_hist = color_hist / (color_hist.sum() + 1e-12) if color_hist.sum() > 0 else np.zeros_like(color_hist)
        lbp = local_binary_pattern(gray_proc, P=8, R=1, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 10), range=(0, 9))
        lbp_hist = lbp_hist.astype(np.float32) / (lbp_hist.sum() + 1e-12) if lbp_hist.sum() > 0 else np.zeros_like(lbp_hist, dtype=np.float32)
        gabor_responses = []
        for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
            kern = cv2.getGaborKernel((21,21), sigma=5.0, theta=theta, lambd=10.0, gamma=0.5, psi=0, ktype=cv2.CV_32F)
            filt = cv2.filter2D(gray_proc, cv2.CV_32F, kern)
            gabor_responses.append(np.mean(np.abs(filt)))
        gabor_feat = np.array(gabor_responses, dtype=np.float32)
        extra = np.zeros(2, dtype=np.float32)
        frame_vec = np.concatenate([hog_feat.astype(np.float32), color_hist.astype(np.float32),
                                    lbp_hist.astype(np.float32), gabor_feat.astype(np.float32), extra])
        if transform_net is not None:
            with torch.no_grad():
                tv = torch.tensor(frame_vec).float().unsqueeze(0).to(DEVICE)
                out = transform_net(tv).squeeze(0).cpu().numpy()
            frames.append(out)
        else:
            frames.append(frame_vec)
    return frames

def spec_augment(spec: np.ndarray, time_mask: int=10, freq_mask: int=8, num_time_masks=1, num_freq_masks=1):
    spec = spec.copy()
    n_mels, T = spec.shape
    for _ in range(num_freq_masks):
        f = np.random.randint(0, freq_mask + 1)
        if f == 0 or n_mels - f <= 0:
            continue
        f0 = np.random.randint(0, n_mels - f + 1)
        spec[f0:f0+f, :] = 0
    for _ in range(num_time_masks):
        t = np.random.randint(0, time_mask + 1)
        if t == 0 or T - t <= 0:
            continue
        t0 = np.random.randint(0, T - t + 1)
        spec[:, t0:t0+t] = 0
    return spec

class LearnedMelProj(nn.Module):
    def __init__(self, input_dim:int, n_mels:int=N_MELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, max(256, input_dim//2)),
            nn.ReLU(),
            nn.Linear(max(256, input_dim//2), n_mels)
        ).to(DEVICE)

    def forward(self, x):
        return self.net(x)

def project_frames_to_melspec(frames: List[np.ndarray],
                              pca_model: Optional[PCA],
                              n_mels: int = N_MELS,
                              T_target: Optional[int] = None,
                              per_bin_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                              learned_proj: Optional[LearnedMelProj] = None,
                              specaugment: bool = False
                             ) -> np.ndarray:
    if len(frames) == 0:
        T_target_actual = T_target or 1
        return np.zeros((n_mels, T_target_actual), dtype=np.float32)
    X = np.vstack(frames)  # T_stream x D
    if learned_proj is not None:
        with torch.no_grad():
            t = torch.tensor(X).float().to(DEVICE)
            out = learned_proj(t).cpu().numpy()  # T_stream x n_mels
        spec = out.T
    else:
        if pca_model is not None:
            reduced = pca_model.transform(X)
            pca_dim = reduced.shape[1]
            if pca_dim < n_mels:
                pad = np.zeros((reduced.shape[0], n_mels - pca_dim), dtype=reduced.dtype)
                reduced = np.concatenate([reduced, pad], axis=1)
            elif pca_dim > n_mels:
                reduced = reduced[:, :n_mels]
            spec = reduced.T
        else:
            spec = X.T
            if spec.shape[0] != n_mels:
                spec = np.array([np.interp(np.linspace(0, spec.shape[0]-1, n_mels), np.arange(spec.shape[0]), spec[i%spec.shape[0]]) for i in range(n_mels)])
    if T_target is not None and spec.shape[1] != T_target:
        src_T = spec.shape[1]
        idx = np.linspace(0, src_T - 1, T_target)
        spec = np.array([np.interp(idx, np.arange(src_T), spec[i]) for i in range(n_mels)])
    spec = spec.astype(np.float32)
    spec = spec - spec.min()
    spec = spec + 1e-9
    spec_db = 20.0 * np.log10(spec)
    if per_bin_stats is not None:
        mean_per_bin, std_per_bin = per_bin_stats
        spec_db = (spec_db - mean_per_bin[:, None]) / (std_per_bin[:, None] + 1e-12)
    else:
        denom = spec_db.std() + 1e-12
        spec_db = (spec_db - spec_db.mean()) / denom
    if specaugment:
        spec_db = spec_augment(spec_db)
    return spec_db.astype(np.float32)

def sinusoidal_position_encoding(length: int, dim: int) -> np.ndarray:
    pos = np.arange(length)[:, None]
    i = np.arange(dim)[None, :]
    angle_rates = 1 / np.power(10000, (2 * (i//2)) / np.float32(dim))
    angle_rads = pos * angle_rates
    s = np.zeros((length, dim), dtype=np.float32)
    s[:, 0::2] = np.sin(angle_rads[:, 0::2])
    s[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return s.T

def assemble_spectrogram_with_tags(stream_specs: List[np.ndarray],
                                      add_tag: bool = True,
                                      one_hot_stream_channels: bool = True,
                                      interleave: bool = False,
                                      add_pos_encoding: bool = True
                                     ) -> np.ndarray:
    if not stream_specs:
        return np.zeros((1, N_MELS, SPEC_T_GLOB + SPEC_T_LOCAL + SPEC_T_HAND), dtype=np.float32)
    if interleave and len(stream_specs) > 1:
        lengths = [s.shape[1] for s in stream_specs]
        maxlen = max(lengths)
        interleaved_cols = []
        stream_ids = []
        for t in range(maxlen):
            for i, s in enumerate(stream_specs):
                if t < s.shape[1]:
                    interleaved_cols.append(s[:, t:t+1])
                    stream_ids.append(i)
        spec = np.concatenate(interleaved_cols, axis=1)
        if one_hot_stream_channels:
            C = 1 + len(stream_specs)
            out = np.zeros((C, spec.shape[0], spec.shape[1]), dtype=np.float32)
            out[0] = spec
            for idx, sid in enumerate(stream_ids):
                out[1 + sid, :, idx] = 1.0
        else:
            out = np.zeros((1, spec.shape[0], spec.shape[1]), dtype=np.float32)
            out[0] = spec
    else:
        spec = np.concatenate(stream_specs, axis=1)
        if one_hot_stream_channels:
            C = 1 + len(stream_specs)
            out = np.zeros((C, spec.shape[0], spec.shape[1]), dtype=np.float32)
            out[0] = spec
            cum = 0
            for i, s in enumerate(stream_specs):
                tlen = s.shape[1]
                out[1 + i, :, cum:cum+tlen] = 1.0
                cum += tlen
        else:
            out = spec[None, :, :]
    if add_pos_encoding:
        T = out.shape[2]
        pos_dim = min(64, out.shape[1])
        pe = sinusoidal_position_encoding(T, pos_dim)  # pos_dim x T
        pe_channel = np.tile(pe.mean(axis=0, keepdims=True), (out.shape[1], 1))
        out = np.concatenate([out, pe_channel[None, :, :]], axis=0)
    return out.astype(np.float32)

class SpecResNetLite(nn.Module):
    def __init__(self, in_channels: int = 1, n_mels: int = N_MELS, emb_dim: int = 512):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.se1 = SEBlock(64)
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            SEBlock(128)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,1)),
            SEBlock(256)
        )
        self.fc = nn.Linear(256, emb_dim)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.se1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = x.flatten(1)
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)
        return x

def split_vector_into_frames(vec: np.ndarray, num_frames: int, overlap: float = 0.0, pca_per_chunk: Optional[PCA] = None) -> List[np.ndarray]:
    if vec is None or vec.size == 0:
        return [np.zeros(1, dtype=np.float32) for _ in range(num_frames)]
    D = vec.shape[0]
    if D < num_frames:
        out = []
        for i in range(num_frames):
            idx = int(round(i * D / num_frames))
            out.append(np.array([vec[idx]], dtype=np.float32))
        return out
    win = int(np.ceil(D / (num_frames - (num_frames - 1)*overlap)))
    hop = int(np.ceil(win * (1 - overlap))) if overlap < 1.0 else max(1, win)
    frames = []
    start = 0
    for i in range(num_frames):
        end = min(D, start + win)
        if end <= start:
            chunk = vec[start:start+1]
        else:
            chunk = vec[start:end]
        if pca_per_chunk is not None:
            try:
                chunk_proj = pca_per_chunk.transform(chunk.reshape(1, -1)).reshape(-1)
            except Exception:
                chunk_proj = np.mean(chunk, axis=0).astype(np.float32)
            frames.append(chunk_proj)
        else:
            frames.append(np.mean(chunk, axis=0).astype(np.float32))
        start += hop
        if start >= D:
            start = max(0, D - win)
    return frames


# noinspection PyTypeChecker
def fit_pca_on_vectors(vectors: np.ndarray, n_components: int, whiten: bool = True, incremental: bool = False) -> PCA:
    if incremental:
        ipca = IncrementalPCA(n_components=n_components)
        ipca.fit(vectors)
        return ipca
    else:
        pca = PCA(n_components=n_components, whiten=whiten, random_state=0)
        pca.fit(vectors)
        return pca

def fit_kmeans_on_patches(all_patch_embeds: np.ndarray, n_clusters: int = 256, use_faiss: bool = False) -> MiniBatchKMeans:
    if use_faiss and _FAISS_AVAILABLE:
        d = all_patch_embeds.shape[1]
        km = faiss.Kmeans(d, n_clusters, niter=20, verbose=False)
        km.train(all_patch_embeds.astype(np.float32))
        centers = faiss.vector_to_array(km.centroids).reshape(n_clusters, d)
        mbk = MiniBatchKMeans(n_clusters=n_clusters, random_state=0)
        mbk.cluster_centers_ = centers
        mbk.n_clusters = n_clusters
        return mbk
    else:
        mbk = MiniBatchKMeans(n_clusters=n_clusters, batch_size=4096, random_state=0)
        mbk.fit(all_patch_embeds)
        return mbk

def build_faiss_hnsw(embs: np.ndarray, efConstruction: int = 200, M: int = 32):
    if not _FAISS_AVAILABLE:
        raise RuntimeError("FAISS is not available in this environment.")
    d = embs.shape[1]
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = efConstruction
    index.add(embs.astype(np.float32))
    return index

class HybridMelPipeline:
    def __init__(self,
                 backbone_extractor: BackboneFeatureExtractor,
                 netvlad: Optional[NetVLAD] = None,
                 kmeans: Optional[MiniBatchKMeans] = None,
                 pca_models: Optional[Dict[str, PCA]] = None,
                 per_bin_stats: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
                 n_mels: int = N_MELS,
                 hand_transform_net: Optional[HandFrameNet] = None,
                 learned_proj_models: Optional[Dict[str, LearnedMelProj]] = None):
        self.backbone = backbone_extractor
        self.netvlad = netvlad
        self.kmeans = kmeans
        self.pca_models = pca_models or {}
        self.per_bin_stats = per_bin_stats or {}
        self.n_mels = n_mels
        in_channels = 1 + 3 + 1
        self.spec_net = SpecResNetLite(in_channels=in_channels, n_mels=n_mels).to(DEVICE).eval()
        self.hand_transform_net = hand_transform_net
        self.learned_proj_models = learned_proj_models or {}
        self.cache: Dict[str, np.ndarray] = {}
        self.stream_gate = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 3), nn.Sigmoid()).to(DEVICE).eval()

    def _compute_stream_quality_scores(self, spec_list: List[np.ndarray]) -> np.ndarray:
        scores = []
        for s in spec_list:
            energy = float(np.mean(np.abs(s)))
            var = float(np.var(s))
            sparsity = float(np.mean(s == 0))
            scores.append([energy, var, sparsity])
        arr = np.array(scores, dtype=np.float32)
        mean_stats = arr.mean(axis=0)  # shape (3,)
        with torch.no_grad():
            t = torch.tensor(mean_stats).float().unsqueeze(0).to(DEVICE)
            w = self.stream_gate(t).squeeze(0).cpu().numpy()
        return w  # len 3
    def extract_for_image(self, img_bgr: np.ndarray, kp_method: str = 'orb', use_cache: bool=True, tta: bool = False) -> np.ndarray:
        key = None
        if use_cache:
            key = str(hash(img_bgr.data.tobytes()))
            if key in self.cache:
                return self.cache[key]
        imgs = [img_bgr]
        if tta:
            imgs.append(cv2.flip(img_bgr, 1))
        emb_list = []
        for im in imgs:
            global_vec, mid_map = self.backbone.extract(im)
            patches, coords = detect_keypoints_and_crops(im, method=kp_method, top_k=MAX_PATCHES, patch_size=PATCH_SIZE)
            patch_embeds = self.backbone.patch_embed_batch(patches, augment=False)
            coords_pixels = coords
            if self.netvlad is not None and patch_embeds.shape[0] > 0:
                p_emb_t = torch.tensor(patch_embeds[None, :]).float().to(DEVICE)
                with torch.no_grad():
                    vlad_t = self.netvlad(p_emb_t)
                local_vec = vlad_t.cpu().numpy().reshape(-1)
            else:
                if (self.kmeans is not None) and (patch_embeds.shape[0] > 0):
                    local_vec = compute_vlad_residuals({'embeds': patch_embeds, 'coords': coords_pixels, 'H': im.shape[0], 'W': im.shape[1]},
                                                         self.kmeans, pca_whiten=self.pca_models.get('local_pca'), spatial_bins=[(1,1),(2,2)])
                else:
                    local_vec = patch_embeds.mean(axis=0) if patch_embeds.shape[0] > 0 else np.zeros(512, dtype=np.float32)
            hand_frames = handcrafted_multi_scale_frames(im, transform_net=self.hand_transform_net)
            gvec_frames = split_vector_into_frames(global_vec, num_frames=SPEC_T_GLOB, overlap=0.1)
            spec_g = project_frames_to_melspec(gvec_frames, self.pca_models.get('gcnn'), n_mels=self.n_mels, T_target=SPEC_T_GLOB,
                                                  per_bin_stats=self.per_bin_stats.get('gcnn'), learned_proj=self.learned_proj_models.get('gcnn'))
            local_frames = split_vector_into_frames(local_vec, num_frames=SPEC_T_LOCAL, overlap=0.2)
            spec_local = project_frames_to_melspec(local_frames, self.pca_models.get('local'), n_mels=self.n_mels, T_target=SPEC_T_LOCAL,
                                                      per_bin_stats=self.per_bin_stats.get('local'), learned_proj=self.learned_proj_models.get('local'))
            spec_hand = project_frames_to_melspec(hand_frames, self.pca_models.get('hand'), n_mels=self.n_mels, T_target=SPEC_T_HAND,
                                                      per_bin_stats=self.per_bin_stats.get('hand'), learned_proj=self.learned_proj_models.get('hand'),
                                                      specaugment=False)
            stacked = assemble_spectrogram_with_tags([spec_g, spec_local, spec_hand], add_tag=True, one_hot_stream_channels=True, interleave=False, add_pos_encoding=True)
            stream_scores = self._compute_stream_quality_scores([spec_g, spec_local, spec_hand])
            stacked_mod = stacked.copy()
            num_streams = 3
            for i in range(num_streams):
                if 1 + i < stacked_mod.shape[0]:
                    stacked_mod[1 + i] = stacked_mod[1 + i] * float(stream_scores[i])
            c_in = stacked_mod.shape[0]
            if self.spec_net.conv1.in_channels != c_in:
                emb_dim = self.spec_net.fc.out_features if hasattr(self.spec_net.fc, 'out_features') else 512
                self.spec_net = SpecResNetLite(in_channels=c_in, n_mels=self.n_mels, emb_dim=emb_dim).to(DEVICE).eval()
            t = torch.tensor(stacked_mod).unsqueeze(0).float().to(DEVICE)
            with torch.no_grad():
                emb = self.spec_net(t).cpu().numpy().reshape(-1)
            emb_list.append(emb)
        if len(emb_list) > 1:
            emb_all = np.mean(np.stack(emb_list), axis=0)
        else:
            emb_all = emb_list[0]
        emb_all = emb_all / (np.linalg.norm(emb_all) + 1e-12)
        if use_cache and key is not None:
            self.cache[key] = emb_all
        return emb_all

class ImageAdapter(nn.Module):
    def __init__(self,
                 backbone_extractor: BackboneFeatureExtractor,
                 netvlad: Optional[NetVLAD] = None,
                 kmeans: Optional[MiniBatchKMeans] = None,
                 pca_models: Optional[Dict[str, PCA]] = None,
                 per_bin_stats: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
                 n_mels: int = N_MELS,
                 hand_transform_net: Optional[HandFrameNet] = None,
                 learned_proj_models: Optional[Dict[str, Any]] = None,
                 max_patches: int = MAX_PATCHES,
                 differentiable_backbone: bool = False,
                 device: Union[str, torch.device] = DEVICE):
        super().__init__()
        self.device = torch.device(device)
        self.backbone_extractor = backbone_extractor
        self.backbone_model = getattr(backbone_extractor, 'model', None)
        self.features_only = getattr(backbone_extractor, 'features_only', False)
        self.differentiable_backbone = differentiable_backbone and isinstance(self.backbone_model, nn.Module) and self.features_only
        self._netvlad = netvlad
        if self._netvlad is not None:
            self.register_module("netvlad", self._netvlad)
        self.kmeans = kmeans
        self.pca_models = pca_models or {}
        self.per_bin_stats = per_bin_stats or {}
        self.n_mels = n_mels
        self.hand_transform_net = hand_transform_net
        if self.hand_transform_net is not None:
            self.register_module("hand_transform_net", self.hand_transform_net)
        self.learned_proj_models = learned_proj_models or {}
        for k, m in list(self.learned_proj_models.items()):
            if isinstance(m, nn.Module):
                self.register_module(f"learned_proj_{k}", m)
        self.max_patches = max_patches
        self.stream_gate = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 3), nn.Sigmoid()).to(self.device)
        self.register_module("stream_gate", self.stream_gate)
        in_ch = 1 + 3 + 1
        self.spec_net = SpecResNetLite(in_channels=in_ch, n_mels=self.n_mels).to(self.device)
        self.register_module("spec_net", self.spec_net)
        if (self.kmeans is not None) and (self._netvlad is not None):
            try:
                self._netvlad.init_from_kmeans(self.kmeans)
            except Exception:
                pass

    def _ensure_netvlad(self, mid_dim: int):
        if self._netvlad is None:
            ghost = globals().get('GHOST_CLUSTER_COUNT', 0)
            self._netvlad = NetVLAD(num_clusters=NETVLAD_CLUSTERS, dim=mid_dim, ghost_clusters=ghost)
            self.register_module("netvlad", self._netvlad)
        else:
            if getattr(self._netvlad, 'dim', None) != mid_dim:
                ghost = globals().get('GHOST_CLUSTER_COUNT', 0)
                self._netvlad = NetVLAD(num_clusters=self._netvlad.num_clusters, dim=mid_dim, ghost_clusters=ghost)
                self._modules.pop('netvlad', None)
                self.register_module("netvlad", self._netvlad)

    def _coords_to_grid(self, coords: List[Tuple[int,int]], img_size: Tuple[int,int]):
        if len(coords) == 0:
            return None
        H, W = img_size
        xs = [(float(x)/(W - 1))*2.0 - 1.0 for (x,y) in coords]  # normalized -1..1
        ys = [(float(y)/(H - 1))*2.0 - 1.0 for (x,y) in coords]
        grid = torch.tensor(list(zip(xs, ys)), dtype=torch.float32, device=self.device).view(1, len(coords), 1, 2)
        return grid  # shape (1, N, 1, 2)

    def _sample_midmap(self, mid_map_t: torch.Tensor, coords: List[Tuple[int,int]], img_size: Tuple[int,int]) -> np.ndarray:
        if mid_map_t is None or len(coords) == 0:
            return np.zeros((0, mid_map_t.shape[1] if mid_map_t is not None else 512), dtype=np.float32)
        if mid_map_t.dim() == 3:
            fm = mid_map_t.unsqueeze(0)  # 1 x C x Hf x Wf
        else:
            fm = mid_map_t
        grid = self._coords_to_grid(coords, img_size)  # 1 x N x 1 x 2
        if grid is None:
            return np.zeros((0, fm.shape[1]), dtype=np.float32)
        sampled = F.grid_sample(fm, grid, mode='bilinear', padding_mode='border', align_corners=True)  # 1 x C x N x 1
        sampled = sampled.squeeze(-1).squeeze(0).permute(1,0).contiguous()  # N x C
        return sampled.detach().cpu().numpy()

    def _compute_stream_scores(self, spec_list: List[np.ndarray]) -> np.ndarray:
        scores = []
        for s in spec_list:
            energy = float(np.mean(np.abs(s)))
            var = float(np.var(s))
            sparsity = float(np.mean(s == 0))
            scores.append([energy, var, sparsity])
        arr = np.array(scores, dtype=np.float32)
        mean_stats = arr.mean(axis=0)
        with torch.no_grad():
            t = torch.tensor(mean_stats).float().unsqueeze(0).to(self.device)
            w = self.stream_gate(t).squeeze(0).cpu().numpy()
        return w

    def _backbone_forward_tensor(self, img_bgr: np.ndarray):
        if not self.differentiable_backbone:
            return None, None
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (self.backbone_extractor.input_size, self.backbone_extractor.input_size))
        t = torch.from_numpy(img_resized).permute(2,0,1).float().to(self.device) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(3,1,1)
        t = (t - mean) / std
        t = t.unsqueeze(0)
        feats = self.backbone_model(t)
        if isinstance(feats, (list, tuple)):
            final = feats[-1]
            to_fuse = feats[-3:] if len(feats) >= 3 else feats[-2:]
            fused = self.backbone_extractor._fuse_feature_maps(to_fuse)
            g = F.adaptive_avg_pool2d(final, (1,1)).squeeze(-1).squeeze(-1)  # B x C
            return g.squeeze(0), fused.squeeze(0)
        return None, None

    def forward(self, batch_images: List[np.ndarray], kp_method: str = 'orb', use_cache: bool = True, tta: bool = False, return_embedding: bool = True) -> torch.Tensor:
        outputs_emb = []
        outputs_spec = []
        for img in batch_images:
            if self.differentiable_backbone:
                global_vec_t, mid_map_t = self._backbone_forward_tensor(img)
                if global_vec_t is None:
                    global_vec, mid_map_np = self.backbone_extractor.extract(img)
                    mid_map_t = torch.tensor(mid_map_np, dtype=torch.float32, device=self.device)
                    global_vec_t = torch.tensor(global_vec, dtype=torch.float32, device=self.device)
            else:
                global_vec, mid_map_np = self.backbone_extractor.extract(img)
                mid_map_t = torch.tensor(mid_map_np, dtype=torch.float32, device=self.device)
                global_vec_t = torch.tensor(global_vec, dtype=torch.float32, device=self.device)
            patches, coords = detect_keypoints_and_crops(img, method=kp_method, top_k=self.max_patches, patch_size=PATCH_SIZE)
            if len(coords) == 0:
                H, W = img.shape[:2]
                stride = max(8, PATCH_SIZE // 2)
                xs = list(range(PATCH_SIZE//2, W - PATCH_SIZE//2 + 1, stride))
                ys = list(range(PATCH_SIZE//2, H - PATCH_SIZE//2 + 1, stride))
                coords = [(x,y) for y in ys for x in xs][:self.max_patches]
            mid_dim = mid_map_t.shape[0] if mid_map_t.dim() == 3 else mid_map_t.shape[1]
            self._ensure_netvlad(mid_dim)
            self._netvlad.to(self.device)
            sampled_feats = self._sample_midmap(mid_map_t, coords, img_size=(img.shape[0], img.shape[1]))  # numpy (N, D)
            if sampled_feats.size == 0:
                sampled_feats = np.zeros((1, mid_dim), dtype=np.float32)
            p_emb_t = torch.tensor(sampled_feats[None, :, :], dtype=torch.float32, device=self.device)  # 1 x N x D
            vlad_t = self._netvlad(p_emb_t)  # 1 x K*D
            local_vec = vlad_t.squeeze(0).detach().cpu().numpy()
            hand_frames = handcrafted_multi_scale_frames(img, transform_net=self.hand_transform_net)
            gvec_frames = split_vector_into_frames(global_vec_t.detach().cpu().numpy(), num_frames=SPEC_T_GLOB, overlap=0.1)
            spec_g = project_frames_to_melspec(gvec_frames, self.pca_models.get('gcnn'), n_mels=self.n_mels, T_target=SPEC_T_GLOB,
                                                  per_bin_stats=self.per_bin_stats.get('gcnn'), learned_proj=self.learned_proj_models.get('gcnn'), specaugment=False)
            local_frames = split_vector_into_frames(local_vec, num_frames=SPEC_T_LOCAL, overlap=0.2)
            spec_local = project_frames_to_melspec(local_frames, self.pca_models.get('local'), n_mels=self.n_mels, T_target=SPEC_T_LOCAL,
                                                      per_bin_stats=self.per_bin_stats.get('local'), learned_proj=self.learned_proj_models.get('local'), specaugment=False)
            spec_hand = project_frames_to_melspec(hand_frames, self.pca_models.get('hand'), n_mels=self.n_mels, T_target=SPEC_T_HAND,
                                                      per_bin_stats=self.per_bin_stats.get('hand'), learned_proj=self.learned_proj_models.get('hand'), specaugment=False)
            stacked = assemble_spectrogram_with_tags([spec_g, spec_local, spec_hand], add_tag=True, one_hot_stream_channels=True, interleave=False, add_pos_encoding=True)
            stream_scores = self._compute_stream_scores([spec_g, spec_local, spec_hand])
            stacked_mod = stacked.copy()
            for i in range(3):
                if 1 + i < stacked_mod.shape[0]:
                    stacked_mod[1 + i] = stacked_mod[1 + i] * float(stream_scores[i])
            t_spec = torch.tensor(stacked_mod, dtype=torch.float32, device=self.device).unsqueeze(0)  # 1 x C x n_mels x T
            c_in = t_spec.shape[1]
            if self.spec_net.conv1.in_channels != c_in:
                adapter = nn.Conv2d(c_in, self.spec_net.conv1.in_channels, kernel_size=1, bias=False).to(self.device)
                old_spec = self.spec_net
                class _WrappedSpec(nn.Module):
                    def __init__(self, adapter, base):
                        super().__init__()
                        self.adapter = adapter
                        self.base = base
                    def forward(self, x):
                        return self.base(self.adapter(x))
                wrapped = _WrappedSpec(adapter, old_spec).to(self.device)
                self._modules.pop('spec_net', None)
                self.spec_net = wrapped
                self.register_module("spec_net", self.spec_net)
            with torch.no_grad() if not self.training else contextlib.nullcontext():
                emb_t = self.spec_net(t_spec)  # 1 x emb_dim
            emb_np = emb_t.squeeze(0).cpu().numpy()
            emb_np = emb_np / (np.linalg.norm(emb_np) + 1e-12)
            outputs_emb.append(emb_np)
            outputs_spec.append(torch.tensor(stacked_mod, dtype=torch.float32, device=self.device))
        if return_embedding:
            emb_stack = np.stack(outputs_emb, axis=0).astype(np.float32)
            return torch.tensor(emb_stack, dtype=torch.float32, device=self.device)
        else:
            return torch.stack(outputs_spec, dim=0).to(self.device)

def logsumexp(a: List[float]) -> float:
    if not a:
        return float("-inf")
    m = max(a)
    if m == float("-inf"):
        return float("-inf")
    s = sum(math.exp(x - m) for x in a)
    return m + math.log(s)

class TrieNode:
    __slots__ = ("children", "is_word", "token")
    def __init__(self):
        self.children: Dict[str, "TrieNode"] = {}
        self.is_word: bool = False
        self.token: Optional[str] = None

class Trie:
    def __init__(self):
        self.root = TrieNode()
    def insert(self, token: str):
        node = self.root
        for ch in token:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_word = True
        node.token = token

    def longest_match_from(self, s: str, i: int, max_len: int) -> List[Tuple[str, int]]:
        out = []
        node = self.root
        L = len(s)
        j = i
        steps = 0
        while j < L and steps < max_len:
            ch = s[j]
            if ch not in node.children:
                break
            node = node.children[ch]
            j += 1
            steps += 1
            if node.is_word and node.token is not None:
                out.append((node.token, j - i))
        return out

class TextAdapterAdvanced:
    def __init__(
        self,
        vocab_size: int = 32000,
        max_subword_chars: int = 32,
        alpha: float = 1.0,
        beta: float = 0.5,
        byte_fallback: bool = True,
        unk_token: str = "<unk>",
        whitespace_marker: str = "▁",
    ):
        self.vocab_size = vocab_size
        self.max_subword_chars = max_subword_chars
        self.alpha = alpha
        self.beta = beta
        self.byte_fallback = byte_fallback
        self.unk_token = unk_token
        self.whitespace_marker = whitespace_marker
        self.vocab: Dict[str, float] = {}
        self.merge_freqs: Dict[str, float] = {}
        self.trie = Trie()
        self.max_merge_freq = 1.0
        self._rng = random.Random(12345)

    def normalize_with_map(self, text: str, apply_nfkc: bool = True) -> Tuple[str, List[int]]:
        if apply_nfkc:
            text = unicodedata.normalize("NFKC", text)
        norm_chars = []
        norm_to_orig = []
        i = 0
        L = len(text)
        while i < L:
            ch = text[i]
            if ch.isspace():
                norm_chars.append(" ")
                norm_to_orig.append(i)
                j = i + 1
                while j < L and text[j].isspace():
                    j += 1
                i = j
            else:
                norm_chars.append(ch)
                norm_to_orig.append(i)
                i += 1
        while norm_chars and norm_chars[0] == " ":
            norm_chars.pop(0)
            norm_to_orig.pop(0)
        while norm_chars and norm_chars[-1] == " ":
            norm_chars.pop()
            norm_to_orig.pop()
        normalized = "".join(norm_chars)
        return normalized, norm_to_orig

    def build_initial_candidates(
        self, corpus: Iterable[str], candidate_limit: Optional[int] = None, max_len: Optional[int] = None
    ):
        if max_len is None:
            max_len = min(self.max_subword_chars, 12)
        if candidate_limit is None:
            candidate_limit = min(self.vocab_size * 4, 200000)
        counts = Counter()
        for doc in corpus:
            norm, _ = self.normalize_with_map(doc)
            if not norm:
                continue
            words = norm.split(" ")
            for w in words:
                if not w:
                    continue
                marked = self.whitespace_marker + w
                L = len(marked)
                for i in range(L):
                    for l in range(1, min(max_len, L - i) + 1):
                        counts[marked[i : i + l]] += 1
        most_common = counts.most_common(candidate_limit)
        total = sum(cnt for _, cnt in most_common) + _EPS
        self.vocab = {tok: max(cnt / total, _EPS) for tok, cnt in most_common}
        for tok in list(self.vocab.keys()):
            for ch in tok:
                if ch not in self.vocab:
                    self.vocab[ch] = _EPS
        self.vocab[self.unk_token] = _EPS
        for tok, cnt in most_common:
            self.merge_freqs[tok] = float(cnt)
        self.max_merge_freq = max(self.merge_freqs.values()) if self.merge_freqs else 1.0
        self._rebuild_trie()

    def _rebuild_trie(self):
        self.trie = Trie()
        for tok in self.vocab.keys():
            self.trie.insert(tok)

    def train_unigram_em(
        self,
        corpus: Iterable[str],
        epochs: int = 10,
        pruning_threshold: float = 1e-6,
        min_vocab_size: Optional[int] = None,
        verbose: bool = True,
    ):
        if min_vocab_size is None:
            min_vocab_size = max(100, int(0.1 * self.vocab_size))
        for epoch in range(1, epochs + 1):
            expected_counts = Counter()
            total_loglik = 0.0
            docs_processed = 0
            for doc in corpus:
                norm, _ = self.normalize_with_map(doc)
                if not norm:
                    continue
                pieces = [self.whitespace_marker + w for w in norm.split(" ") if w != ""]
                s = " ".join(pieces)
                L = len(s)
                log_forward = [float("-inf")] * (L + 1)
                log_forward[0] = 0.0  # log(1)
                token_positions = [[] for _ in range(L)]
                for i in range(L):
                    matches = self.trie.longest_match_from(s, i, self.max_subword_chars)
                    token_positions[i] = matches
                for i in range(L):
                    if log_forward[i] == float("-inf"):
                        continue
                    for tok, l in token_positions[i]:
                        j = i + l
                        p = self.vocab.get(tok, _EPS)
                        val = log_forward[i] + math.log(p + _EPS)
                        if log_forward[j] == float("-inf"):
                            log_forward[j] = val
                        else:
                            log_forward[j] = logsumexp([log_forward[j], val])
                logZ = log_forward[L]
                total_loglik += logZ
                docs_processed += 1
                if logZ == float("-inf"):
                    continue
                log_backward = [float("-inf")] * (L + 1)
                log_backward[L] = 0.0
                for i in range(L - 1, -1, -1):
                    vals = []
                    for tok, l in token_positions[i]:
                        j = i + l
                        p = self.vocab.get(tok, _EPS)
                        vals.append(math.log(p + _EPS) + log_backward[j])
                    if vals:
                        log_backward[i] = logsumexp(vals)
                    else:
                        log_backward[i] = float("-inf")
                for i in range(L):
                    if log_forward[i] == float("-inf"):
                        continue
                    for tok, l in token_positions[i]:
                        j = i + l
                        lp = math.log(self.vocab.get(tok, _EPS) + _EPS)
                        log_marg = log_forward[i] + lp + log_backward[j] - logZ
                        marg = math.exp(log_marg) if log_marg > -1000 else 0.0
                        if marg > 0.0:
                            expected_counts[tok] += marg
            total_counts = sum(expected_counts.values()) + _EPS
            if total_counts == 0:
                if verbose:
                    print(f"EM epoch {epoch}: zero total expected counts — stopping")
                break
            new_vocab = {}
            for tok, cnt in expected_counts.items():
                new_vocab[tok] = max(cnt / total_counts, _EPS)
            new_vocab.setdefault(self.unk_token, _EPS)
            self.vocab = new_vocab
            if pruning_threshold is not None:
                keep = {tok for tok, p in self.vocab.items() if p >= pruning_threshold}
                if len(keep) < min_vocab_size:
                    top_tokens = sorted(self.vocab.items(), key=lambda kv: -kv[1])[:min_vocab_size]
                    keep = {tok for tok, _ in top_tokens}
                self.vocab = {tok: p for tok, p in self.vocab.items() if tok in keep}
            self._rebuild_trie()
            if verbose:
                avg_loglik = total_loglik / max(1, docs_processed)
                print(f"EM epoch {epoch}: docs {docs_processed}, avg_loglik={avg_loglik:.4f}, vocab_size={len(self.vocab)}")
            if len(self.vocab) > self.vocab_size:
                top = sorted(self.vocab.items(), key=lambda kv: -kv[1])[: self.vocab_size]
                self.vocab = {tok: p for tok, p in top}
                self._rebuild_trie()
                if verbose:
                    print(f"Pruned vocab down to target {self.vocab_size}")
        self.merge_freqs = {tok: float(p) for tok, p in self.vocab.items()}
        self.max_merge_freq = max(self.merge_freqs.values()) if self.merge_freqs else 1.0

    def tokenize_viterbi(self, text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
        norm, norm_to_orig = self.normalize_with_map(text)
        if not norm:
            return [], []
        pieces = [self.whitespace_marker + w for w in norm.split(" ") if w != ""]
        s = " ".join(pieces)
        L = len(s)

        # give explicit types so static checkers know what prev and token_positions hold
        token_positions: List[List[Tuple[str, int]]] = [[] for _ in range(L)]
        for i in range(L):
            matches = self.trie.longest_match_from(s, i, self.max_subword_chars)
            for tok, l in matches:
                token_positions[i].append((tok, l))

        def token_logscore(tok: str) -> float:
            p = self.vocab.get(tok, _EPS)
            unig_log = math.log(p + _EPS)
            merge_raw = self.merge_freqs.get(tok, 0.0)
            merge_norm = merge_raw / (self.max_merge_freq + _EPS)
            merge_norm = max(merge_norm, _EPS)
            merge_log = math.log(merge_norm)
            return self.alpha * unig_log + self.beta * merge_log

        # annotate prev as a list of optional (start_index, token) pairs
        prev: List[Optional[Tuple[int, str]]] = [None] * (L + 1)
        best_log: List[float] = [float("-inf")] * (L + 1)
        best_log[0] = 0.0

        for i in range(L):
            if best_log[i] == float("-inf"):
                continue
            for tok, l in token_positions[i]:
                j = i + l
                sc = best_log[i] + token_logscore(tok)
                if sc > best_log[j]:
                    best_log[j] = sc
                    prev[j] = (i, tok)
            if not token_positions[i]:
                single = s[i: i + 1]
                tok = single if single in self.vocab else self.unk_token
                j = i + 1
                sc = best_log[i] + token_logscore(tok)
                if sc > best_log[j]:
                    best_log[j] = sc
                    prev[j] = (i, tok)

        if prev[L] is None:
            if self.byte_fallback:
                return self._byte_tokenize(text)
            return [self.unk_token], [(0, len(text))]

        toks: List[str] = []
        spans_norm: List[Tuple[int, int]] = []
        idx = L
        while idx > 0:
            p = prev[idx]
            if p is None:
                return self._byte_tokenize(text) if self.byte_fallback else ([self.unk_token], [(0, len(text))])
            i, tok = p
            toks.append(tok)
            spans_norm.append((i, idx))
            idx = i
        toks.reverse()
        spans_norm.reverse()

        s_to_norm_idx: List[Optional[int]] = []
        norm_char_idx = 0
        for w in norm.split(" "):
            if w == "":
                continue
            s_to_norm_idx.append(None)
            for ch in w:
                s_to_norm_idx.append(norm_to_orig[norm_char_idx])
                norm_char_idx += 1
            s_to_norm_idx.append(None)
        if s_to_norm_idx and s_to_norm_idx[-1] is None:
            s_to_norm_idx.pop()

        spans_orig: List[Tuple[int, int]] = []
        for a, b in spans_norm:
            orig_indices = [s_to_norm_idx[k] for k in range(a, b) if k < len(s_to_norm_idx)]
            orig_indices = [x for x in orig_indices if x is not None]
            if not orig_indices:
                spans_orig.append((0, len(text)))
            else:
                start = orig_indices[0]
                end = orig_indices[-1] + 1  # end-exclusive
                spans_orig.append((start, end))
        return toks, spans_orig

    def tokenize_beam(self, text: str, beam_width: int = 4) -> List[Tuple[List[str], float]]:
        norm, norm_to_orig = self.normalize_with_map(text)
        if not norm:
            return []
        pieces = [self.whitespace_marker + w for w in norm.split(" ") if w != ""]
        s = " ".join(pieces)
        L = len(s)
        token_positions = [[] for _ in range(L)]
        for i in range(L):
            token_positions[i] = self.trie.longest_match_from(s, i, self.max_subword_chars)

        def token_logscore(tok: str) -> float:
            p = self.vocab.get(tok, _EPS)
            unig_log = math.log(p + _EPS)
            merge_raw = self.merge_freqs.get(tok, 0.0)
            merge_norm = merge_raw / (self.max_merge_freq + _EPS)
            merge_norm = max(merge_norm, _EPS)
            merge_log = math.log(merge_norm)
            return self.alpha * unig_log + self.beta * merge_log
        beam = [(0, [], 0.0)]
        for pos in range(L):
            new_beam = []
            for bpos, btoks, bscore in beam:
                if bpos != pos:
                    continue
                if token_positions[pos]:
                    for tok, l in token_positions[pos]:
                        new_beam.append((pos + l, btoks + [tok], bscore + token_logscore(tok)))
                else:
                    tok = s[pos : pos + 1] if s[pos : pos + 1] in self.vocab else self.unk_token
                    new_beam.append((pos + 1, btoks + [tok], bscore + token_logscore(tok)))
            grouped = defaultdict(list)
            for p, toks, sc in new_beam:
                grouped[p].append((toks, sc))
            beam = []
            for p, candidates in grouped.items():
                candidates.sort(key=lambda x: -x[1])
                for toks, sc in candidates[:beam_width]:
                    beam.append((p, toks, sc))
        results = [(toks, score) for pos, toks, score in beam if pos == L]
        results.sort(key=lambda x: -x[1])
        return results

    def sample_tokenize(self, text: str, temperature: float = 1.0, top_k: Optional[int] = None) -> Tuple[List[str], List[Tuple[int, int]]]:
        norm, norm_to_orig = self.normalize_with_map(text)
        if not norm:
            return [], []
        pieces = [self.whitespace_marker + w for w in norm.split(" ") if w != ""]
        s = " ".join(pieces)
        L = len(s)
        token_positions = [[] for _ in range(L)]
        for i in range(L):
            token_positions[i] = self.trie.longest_match_from(s, i, self.max_subword_chars)
        log_backward = [float("-inf")] * (L + 1)
        log_backward[L] = 0.0
        for i in range(L - 1, -1, -1):
            vals = []
            for tok, l in token_positions[i]:
                j = i + l
                p = self.vocab.get(tok, _EPS)
                vals.append(math.log(p + _EPS) + log_backward[j])
            if vals:
                log_backward[i] = logsumexp(vals)
            else:
                tok = s[i : i + 1] if s[i : i + 1] in self.vocab else self.unk_token
                j = i + 1
                log_backward[i] = math.log(self.vocab.get(tok, _EPS) + _EPS) + log_backward[j]
        toks = []
        spans_norm = []
        i = 0
        while i < L:
            cands = []
            for tok, l in token_positions[i]:
                j = i + l
                lp = math.log(self.vocab.get(tok, _EPS) + _EPS)
                logp = lp + log_backward[j] - log_backward[i]
                cands.append((tok, l, logp))
            if not cands:
                tok = s[i : i + 1] if s[i : i + 1] in self.vocab else self.unk_token
                toks.append(tok)
                spans_norm.append((i, i + 1))
                i += 1
                continue
            max_logp = max(lp for (_, _, lp) in cands)
            weights = [math.exp((lp - max_logp) / max(temperature, 1e-8)) for (_, _, lp) in cands]
            if top_k is not None and top_k < len(weights):
                zipped = list(zip(cands, weights))
                zipped.sort(key=lambda x: -x[1])
                zipped = zipped[:top_k]
                cands, weights = zip(*zipped)
                cands = [c for c in cands]
                weights = list(weights)
            total_w = sum(weights)
            r = self._rng.random() * total_w
            upto = 0.0
            chosen_idx = 0
            for idx, w in enumerate(weights):
                upto += w
                if r <= upto:
                    chosen_idx = idx
                    break
            tok, l, _ = cands[chosen_idx]
            toks.append(tok)
            spans_norm.append((i, i + l))
            i += l
        s_to_norm_idx = []
        norm_char_idx = 0
        for w in norm.split(" "):
            if w == "":
                continue
            s_to_norm_idx.append(None)  # marker
            for ch in w:
                s_to_norm_idx.append(norm_to_orig[norm_char_idx])
                norm_char_idx += 1
            s_to_norm_idx.append(None)  # separator space
        if s_to_norm_idx and s_to_norm_idx[-1] is None:
            s_to_norm_idx.pop()
        spans_orig = []
        for a, b in spans_norm:
            orig_indices = [s_to_norm_idx[k] for k in range(a, b) if k < len(s_to_norm_idx)]
            orig_indices = [x for x in orig_indices if x is not None]
            if not orig_indices:
                spans_orig.append((0, len(text)))
            else:
                spans_orig.append((orig_indices[0], orig_indices[-1] + 1))
        return toks, spans_orig

    def run_bpe_merges(self, corpus: Iterable[str], target_vocab_size: Optional[int] = None, verbose: bool = True):
        if target_vocab_size is None:
            target_vocab_size = self.vocab_size
        def greedy_tokenize_marked(s: str) -> List[str]:
            i = 0
            L = len(s)
            out = []
            while i < L:
                matches = self.trie.longest_match_from(s, i, self.max_subword_chars)
                if matches:
                    tok, l = max(matches, key=lambda x: x[1])
                    out.append(tok)
                    i += l
                else:
                    single = s[i : i + 1]
                    out.append(single if single in self.vocab else self.unk_token)
                    i += 1
            return out
        tokenized_docs = []
        pair_counts = Counter()
        for doc in corpus:
            norm, _ = self.normalize_with_map(doc)
            if not norm:
                continue
            s = " ".join([self.whitespace_marker + w for w in norm.split(" ") if w != ""])
            toks = greedy_tokenize_marked(s)
            tokenized_docs.append(toks)
            for a, b in zip(toks, toks[1:]):
                pair_counts[(a, b)] += 1
        heap = [(-cnt, a, b) for (a, b), cnt in pair_counts.items()]
        heapq.heapify(heap)
        merges_done = 0
        while heap and (len(self.vocab) < target_vocab_size):
            negcnt, a, b = heapq.heappop(heap)
            cnt = -negcnt
            new_tok = a + b
            if new_tok in self.vocab:
                continue
            new_pair_counts = Counter()
            updated_docs = []
            for toks in tokenized_docs:
                out = []
                i = 0
                while i < len(toks):
                    if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
                        out.append(new_tok)
                        i += 2
                    else:
                        out.append(toks[i])
                        i += 1
                updated_docs.append(out)
                for x, y in zip(out, out[1:]):
                    new_pair_counts[(x, y)] += 1
            tokenized_docs = updated_docs
            self.vocab[new_tok] = self.vocab.get(a, _EPS) + self.vocab.get(b, _EPS)
            self.merge_freqs[new_tok] = float(cnt)
            self.max_merge_freq = max(self.max_merge_freq, self.merge_freqs[new_tok])
            heap = [(-c, x, y) for (x, y), c in new_pair_counts.items()]
            heapq.heapify(heap)
            merges_done += 1
            if verbose and merges_done % 50 == 0:
                print(f"Merges done {merges_done}, vocab size {len(self.vocab)}")
            if merges_done % 200 == 0:
                self._rebuild_trie()
        self._rebuild_trie()
        if verbose:
            print(f"BPE merges finished: merges={merges_done}, final vocab size={len(self.vocab)}")

    def _byte_tokenize(self, text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
        b = text.encode("utf-8", errors="surrogatepass")
        tokens = []
        spans = []
        pos = 0
        for byte in b:
            tok = f"<byte:{byte:02x}>"
            tokens.append(tok)
            spans.append((pos, pos + 1))
            pos += 1
        return tokens, spans

    def _byte_detokenize(self, tokens: List[str]) -> str:
        b = bytearray()
        for tok in tokens:
            if tok.startswith("<byte:") and tok.endswith(">"):
                hexv = tok[len("<byte:") : -1]
                b.append(int(hexv, 16))
            else:
                b.extend(tok.encode("utf-8", errors="surrogatepass"))
        return b.decode("utf-8", errors="surrogatepass")

    def detokenize(self, tokens: List[str]) -> str:
        if tokens and all(tok.startswith("<byte:") for tok in tokens):
            return self._byte_detokenize(tokens)
        s = "".join(tokens)
        s = s.replace(self.whitespace_marker, " ")
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def save(self, path: str):
        obj = {
            "vocab_size": self.vocab_size,
            "max_subword_chars": self.max_subword_chars,
            "alpha": self.alpha,
            "beta": self.beta,
            "byte_fallback": self.byte_fallback,
            "unk_token": self.unk_token,
            "whitespace_marker": self.whitespace_marker,
            "vocab": self.vocab,
            "merge_freqs": self.merge_freqs,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "TextAdapterAdvanced":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        ta = cls(
            vocab_size=obj.get("vocab_size", 32000),
            max_subword_chars=obj.get("max_subword_chars", 32),
            alpha=obj.get("alpha", 1.0),
            beta=obj.get("beta", 0.5),
            byte_fallback=obj.get("byte_fallback", True),
            unk_token=obj.get("unk_token", "<unk>"),
            whitespace_marker=obj.get("whitespace_marker", "▁"),
        )
        ta.vocab = {k: float(v) for k, v in obj.get("vocab", {}).items()}
        ta.merge_freqs = {k: float(v) for k, v in obj.get("merge_freqs", {}).items()}
        ta.max_merge_freq = max(ta.merge_freqs.values()) if ta.merge_freqs else 1.0
        ta._rebuild_trie()
        return ta

class TextAdapterAdvancedModule(nn.Module):
    def __init__(
        self,
        ta: TextAdapterAdvanced,
        text_embed_dim: int = 768,
        n_mels: int = 80,
        upsample: int = 16,
        unk_token: str = "<unk>",
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.ta = ta
        self.text_embed_dim = text_embed_dim
        self.n_mels = n_mels
        self.upsample = upsample
        self.unk_token = unk_token
        self._rebuild_vocab_index()
        self.token_emb = nn.Embedding(self.vocab_size, text_embed_dim)
        self.proj = nn.Linear(text_embed_dim, n_mels)
        if device is not None:
            self.to(device)

    def _rebuild_vocab_index(self):
        toks = sorted(self.ta.vocab.keys())
        if self.unk_token not in toks:
            toks.append(self.unk_token)
        self.token_to_id = {t: i for i, t in enumerate(toks)}
        self.vocab_size = len(toks)
        self.id_to_token = toks

    def tokens_to_ids(self, tokens: List[str]) -> List[int]:
        return [self.token_to_id.get(t, self.token_to_id.get(self.unk_token, 0)) for t in tokens]

    def tokens_list_to_embedding(self, tokens: List[str]) -> torch.Tensor:
        ids = torch.tensor(self.tokens_to_ids(tokens), dtype=torch.long, device=self.token_emb.weight.device)
        if ids.numel() == 0:
            ids = torch.tensor([self.token_to_id.get(self.unk_token, 0)], dtype=torch.long, device=self.token_emb.weight.device)
        emb = self.token_emb(ids)  # (L, D)
        return emb

    def tokens_batch_to_mels(self, batch_tokens: List[List[str]]) -> torch.Tensor:
        device = self.token_emb.weight.device
        emb_list = []
        for toks in batch_tokens:
            emb = self.tokens_list_to_embedding(toks)  # (L, D)
            pooled = emb.mean(dim=0)  # (D,)
            emb_list.append(pooled)
        B = len(emb_list)
        D = emb_list[0].size(0)
        stacked = torch.stack(emb_list, dim=0).to(device)  # (B, D)
        base = self.proj(stacked).unsqueeze(-1)  # (B, n_mels, 1)
        mel = base.repeat(1, 1, self.upsample)  # (B, n_mels, upsample)
        return mel

    def forward(self, text_input: Union[str, List[str], torch.Tensor]) -> torch.Tensor:
        if isinstance(text_input, torch.Tensor):
            x = text_input
            if x.dim() == 2:
                x = x.unsqueeze(0)  # (1, L, D)
            if x.dim() != 3:
                raise ValueError("Expected text tensor to have dim 2 or 3")
            pooled = x.mean(dim=1)  # (B, D)
            base = self.proj(pooled).unsqueeze(-1)
            return base.repeat(1, 1, self.upsample)
        if isinstance(text_input, str):
            batch = [text_input]
        elif isinstance(text_input, list):
            batch = text_input
        else:
            raise TypeError("Unsupported text_input type for TextAdapterAdvancedModule")
        batch_tokens = []
        for s in batch:
            toks, _spans = self.ta.tokenize_viterbi(s)
            batch_tokens.append(toks)
        mel = self.tokens_batch_to_mels(batch_tokens)  # (B, n_mels, upsample)
        return mel

class TextAdapter(nn.Module):
    def __init__(
        self,
        text_embed_dim: int = 768,
        n_mels: int = 80,
        upsample: int = 16,
        advanced_adapter: Optional[nn.Module] = None,  # instance of TextAdapterAdvancedModule (recommended)
        char_vocab_size: int = 256,
        char_pad_idx: int = 0,
    ):
        super().__init__()
        self.text_embed_dim = text_embed_dim
        self.n_mels = n_mels
        self.upsample = upsample
        self.proj = nn.Linear(text_embed_dim, n_mels)
        self.advanced_adapter = advanced_adapter
        self._char_embed = None
        self._char_vocab_size = char_vocab_size
        self._char_pad_idx = char_pad_idx

    def _ensure_char_embed(self, device: torch.device):
        if self._char_embed is None:
            emb = nn.Embedding(self._char_vocab_size, self.text_embed_dim, padding_idx=self._char_pad_idx)
            self._char_embed = emb
            self.add_module("_char_embed", self._char_embed)
        if next(self._char_embed.parameters(), None) is not None:
            self._char_embed.to(device)

    def _embed_raw_strings_with_chars(self, batch: List[str], device: torch.device) -> torch.Tensor:
        self._ensure_char_embed(device)
        emb_list = []
        for s in batch:
            b = list(s.encode("utf-8", errors="surrogatepass"))
            if len(b) == 0:
                b = [self._char_pad_idx]
            ids = torch.tensor(b, dtype=torch.long, device=device)
            ids = ids.clamp(0, self._char_vocab_size - 1)
            e = self._char_embed(ids)    # (L, D)
            pooled = e.mean(dim=0)       # (D,)
            emb_list.append(pooled)
        stacked = torch.stack(emb_list, dim=0)  # (B, D)
        base = self.proj(stacked).unsqueeze(-1)  # (B, n_mels, 1)
        mel = base.repeat(1, 1, self.upsample)   # (B, n_mels, upsample)
        return mel

    def forward(self, text_input: Union[torch.Tensor, str, List[str]]) -> torch.Tensor:
        if isinstance(text_input, torch.Tensor):
            x = text_input
            if x.dim() == 2:
                x = x.unsqueeze(0)  # (1, L, D)
            if x.dim() != 3:
                raise ValueError("TextAdapter expected tensor of dim 2 or 3 for embedded input.")
            pooled = x.mean(dim=1)  # (B, D)
            base = self.proj(pooled).unsqueeze(-1)  # (B, n_mels, 1)
            return base.repeat(1, 1, self.upsample)
        if isinstance(text_input, str):
            batch = [text_input]
        elif isinstance(text_input, list):
            if not all(isinstance(x, str) for x in text_input):
                raise TypeError("If forwarding a list to TextAdapter, all elements must be str or pass a tensor.")
            batch = text_input
        else:
            raise TypeError("TextAdapter.forward accepts Tensor, str, or List[str].")
        if self.advanced_adapter is not None:
            target_dev = next(self.proj.parameters()).device
            try:
                if isinstance(self.advanced_adapter, nn.Module):
                    self.advanced_adapter.to(target_dev)
            except Exception:
                pass
            mel = self.advanced_adapter(batch)
            if not isinstance(mel, torch.Tensor):
                raise TypeError(f"Advanced adapter must return a torch.Tensor (B, n_mels, T). Got {type(mel)}")
            if mel.dim() == 2:
                mel = mel.unsqueeze(0)
            if mel.dim() != 3:
                raise ValueError(f"Advanced adapter returned tensor with unexpected dims: {mel.shape}")
            return mel
        device = next(self.proj.parameters()).device
        mel = self._embed_raw_strings_with_chars(batch, device=device)
        return mel

class TabularAdapter(nn.Module):
    def __init__(self, in_dim: int = 64, n_mels: int = 80, seq_len: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, n_mels * seq_len), nn.GELU())
        self.n_mels = n_mels
        self.seq_len = seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        out = self.net(x)
        return out.view(B, self.n_mels, self.seq_len)

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 5, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=kernel//2)
        self.norm = nn.GroupNorm(1, out_ch)
        self.act = nn.GELU()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))

class ConvEncoder(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int = 512, base: int = 128, n_layers: int = 3):
        super().__init__()
        layers = []
        cur = in_ch
        for i in range(n_layers):
            out = base * (2**i) if i < n_layers - 1 else embed_dim
            layers.append(nn.Sequential(ConvBlock(cur, out, kernel=7, stride=2), ConvBlock(out, out, kernel=3)))
            cur = out
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skips: List[torch.Tensor] = []
        cur = x
        for l in self.layers:
            cur = l(cur)
            skips.append(cur)
        return cur, skips

class ConvDecoder(nn.Module):
    def __init__(self, out_ch: int, embed_dim: int = 512, base: int = 128, n_layers: int = 3):
        super().__init__()
        blocks = []
        cur = embed_dim
        for i in range(n_layers):
            out = base * (2**(n_layers - 1 - i)) if i < n_layers - 1 else out_ch
            blocks.append(nn.Sequential(
                nn.ConvTranspose1d(cur, out, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(1, out),
                nn.GELU(),
                ConvBlock(out, out, kernel=3)
            ))
            cur = out
        self.blocks = nn.ModuleList(blocks)

    def forward(self, z: torch.Tensor, skips: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        cur = z
        if skips is None:
            skips = []
        for i, b in enumerate(self.blocks):
            cur = b(cur)
            if i < len(skips):
                s = skips[-(i + 1)]
                if s.shape == cur.shape:
                    cur = cur + s
        return cur

class GroupedResidualVQ(nn.Module):
    def __init__(
        self,
        dim: int,
        groups: int = 8,
        K: int = 256,
        levels: int = 3,
        use_ema: bool = True,
        decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super().__init__()
        assert dim % groups == 0, "dim must be divisible by groups"
        self.dim = dim
        self.groups = groups
        self.group_dim = dim // groups
        self.levels = levels
        self.K = K
        self.use_ema = use_ema
        self.decay = decay
        self.eps = eps

        cb = torch.randn(groups, levels, K, self.group_dim) * 0.1
        self.codebooks = nn.Parameter(cb)

        self.register_buffer("ema_count", torch.zeros(groups, levels, K))
        self.register_buffer("ema_mean", torch.zeros(groups, levels, K, self.group_dim))

    def forward(
        self, z: torch.Tensor, structured_dropout_p: float = 0.0
    ) -> Tuple[torch.Tensor, List[List[Optional[torch.Tensor]]], torch.Tensor]:
        B, T, D = z.shape
        gdim = self.group_dim
        zg = z.view(B * T, self.groups, gdim)

        active_levels = self.levels
        if self.training and structured_dropout_p > 0.0:
            drop = int(round(structured_dropout_p * self.levels))
            active_levels = max(1, self.levels - drop)
        all_indices: List[List[Optional[torch.Tensor]]] = [
            [None for _ in range(self.levels)] for _ in range(self.groups)
        ]
        residual = zg
        embeds_accum = torch.zeros_like(residual)
        for lvl in range(active_levels):
            cb_lvl = self.codebooks[:, lvl, :, :]
            chosen_per_group: List[torch.Tensor] = []
            indices_per_group: List[torch.Tensor] = []
            for g in range(self.groups):
                r_g = residual[:, g, :]
                cb_g = cb_lvl[g]
                dists = torch.cdist(r_g, cb_g)
                idx_flat = torch.argmin(dists, dim=1).long()
                idx_bt = idx_flat.view(B, T)
                indices_per_group.append(idx_bt)
                chosen = torch.index_select(cb_g, 0, idx_flat)
                chosen_per_group.append(chosen.view(B, T, gdim))
                if self.use_ema and self.training:
                    with torch.no_grad():
                        onehot = F.one_hot(idx_flat, num_classes=self.K).type_as(r_g)
                        counts = onehot.sum(dim=0)  # (K,)
                        emb_sums = onehot.t().float() @ r_g
                        self.ema_count[g, lvl] = (
                            self.decay * self.ema_count[g, lvl]
                            + (1.0 - self.decay) * counts.to(self.ema_count.device)
                        )
                        self.ema_mean[g, lvl] = (
                            self.decay * self.ema_mean[g, lvl]
                            + (1.0 - self.decay) * emb_sums.view(self.K, gdim).to(self.ema_mean.device)
                        )
                        n = self.ema_count[g, lvl].unsqueeze(1).clamp_min(self.eps)
                        self.codebooks.data[g, lvl].copy_(self.ema_mean[g, lvl] / n)
            chosen_stack = torch.stack(chosen_per_group, dim=2)
            embeds_accum = embeds_accum + chosen_stack
            residual = residual - chosen_stack.view(B * T, self.groups, gdim)
            for g in range(self.groups):
                all_indices[g][lvl] = indices_per_group[g].long()
        quantized = embeds_accum.view(B, T, D)
        quantized_st = quantized + (z - quantized).detach()
        return quantized_st, all_indices, quantized

    def commitment_loss(self, z: torch.Tensor, quantized: torch.Tensor, beta: float = 0.25) -> torch.Tensor:
        return beta * F.mse_loss(quantized.detach(), z)

    def codebook_diversity_loss(self) -> torch.Tensor:
        flat_counts = self.ema_count.sum(dim=(0, 1)) + 1e-9
        p = flat_counts / flat_counts.sum()
        entropy = -(p * (p + 1e-12).log()).sum()
        return -entropy

class UNet1D(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 64, depth: int = 5, cond_dim: int = 80):
        super().__init__()
        self.inc = nn.Conv1d(in_ch, base, 3, padding=1)
        self.downs = nn.ModuleList()
        cur = base
        for _ in range(depth - 1):
            self.downs.append(nn.Sequential(nn.Conv1d(cur, cur*2, 4, stride=2, padding=1), nn.GELU()))
            cur *= 2
        self.mid = nn.Sequential(nn.Conv1d(cur, cur, 3, padding=1), nn.GELU())
        self.ups = nn.ModuleList()
        for _ in range(depth - 1):
            self.ups.append(nn.Sequential(nn.ConvTranspose1d(cur, cur//2, 4, stride=2, padding=1), nn.GELU()))
            cur //= 2
        self.outc = nn.Conv1d(base, in_ch, 3, padding=1)
        self.cond_proj = nn.Conv1d(cond_dim, base, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        base = self.inc(x)
        c = self.cond_proj(cond)
        if c.shape[-1] != base.shape[-1]:
            c = F.interpolate(c, size=base.shape[-1], mode='linear', align_corners=False)
        h = base + c
        skips = []
        cur = h
        for d in self.downs:
            cur = d(cur)
            skips.append(cur)
        cur = self.mid(cur)
        for u in self.ups:
            cur = u(cur)
            if len(skips) > 0:
                cur = cur + skips.pop()
        out = self.outc(cur)
        return out

class DiffusionVocoder(nn.Module):
    def __init__(self, cond_dim: int = 80):
        super().__init__()
        self.net = UNet1D(in_ch=1, base=128, depth=5, cond_dim=cond_dim)

    def forward(self, noisy: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(noisy, cond)

class Invertible1x1Conv(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        W = torch.linalg.qr(torch.randn(c, c))[0]
        self.register_parameter("W", nn.Parameter(W))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, T)
        W = self.W
        out = torch.einsum("ij,bjt->bit", W, x)
        logdet = x.shape[-1] * torch.slogdet(W)[1]
        return out, logdet

    def reverse(self, y: torch.Tensor) -> torch.Tensor:
        W_inv = torch.inverse(self.W)
        out = torch.einsum("ij,bjt->bit", W_inv, y)
        return out

class AffineCoupling(nn.Module):
    def __init__(self, c: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c//2, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, c//2 * 2, 3, padding=1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_a, x_b = x.chunk(2, dim=1)
        out = self.net(x_a)
        s, t = out.chunk(2, dim=1)
        s = torch.tanh(s)
        y_b = x_b * torch.exp(s) + t
        y = torch.cat([x_a, y_b], dim=1)
        logdet = s.sum(dim=(1,2))
        return y, logdet

    def reverse(self, y: torch.Tensor) -> torch.Tensor:
        y_a, y_b = y.chunk(2, dim=1)
        out = self.net(y_a)
        s, t = out.chunk(2, dim=1)
        s = torch.tanh(s)
        x_b = (y_b - t) * torch.exp(-s)
        x = torch.cat([y_a, x_b], dim=1)
        return x

class FlowVocoder(nn.Module):
    def __init__(self, in_channels: int = 1, n_flows: int = 6):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(nn.ModuleList([Invertible1x1Conv(in_channels), AffineCoupling(in_channels)]))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        total_logdet = x.new_zeros(x.shape[0])
        cur = x
        for inv1x1, coup in self.flows:
            cur, ld1 = inv1x1(cur)
            cur, ldc = coup(cur)
            total_logdet = total_logdet + ld1 + ldc
        return cur, total_logdet

    def reverse(self, z: torch.Tensor) -> torch.Tensor:
        cur = z
        for inv1x1, coup in reversed(self.flows):
            cur = coup.reverse(cur)
            cur = inv1x1.reverse(cur)
        return cur

class GANGenerator(nn.Module):
    def __init__(self, n_mels: int = 80, upsample_scales: Optional[List[int]] = None, channels: int = 512):
        super().__init__()
        if upsample_scales is None:
            upsample_scales = [8, 8, 2]
        self.conv_in = nn.Conv1d(n_mels, channels, kernel_size=7, padding=3)
        self.ups = nn.ModuleList()
        cur = channels
        for s in upsample_scales:
            self.ups.append(nn.Sequential(
                nn.ConvTranspose1d(cur, cur//2, kernel_size=s*2, stride=s, padding=s//2),
                nn.GELU()
            ))
            cur //= 2
        self.out_conv = nn.Conv1d(cur, 1, kernel_size=7, padding=3)

    def forward(self, mel: torch.Tensor, coarse_wave: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(mel)
        if coarse_wave.shape[-1] != x.shape[-1]:
            cw = F.interpolate(coarse_wave, size=x.shape[-1], mode='linear', align_corners=False)
        else:
            cw = coarse_wave
        x = x + cw
        for u in self.ups:
            x = u(x)
        out = self.out_conv(x)
        return out


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = nn.Sequential(
            nn.Conv1d(1, 16, 15, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(16, 64, 41, stride=4, padding=20, groups=4),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 256, 41, stride=4, padding=20, groups=16),
            nn.LeakyReLU(0.2),
            nn.Conv1d(256, 1, 3, padding=1)
        )
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [self.d1(x)]

def stft_mag(x: torch.Tensor, n_fft: int = 1024, hop_length: int = 256) -> torch.Tensor:
    st = torch.stft(x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
                    window=torch.hann_window(n_fft, device=x.device), return_complex=True)
    mag = torch.abs(st)
    return mag

def multi_scale_stft_loss(y: torch.Tensor, y_hat: torch.Tensor, scales: Optional[List[int]] = None) -> torch.Tensor:
    if scales is None:
        scales = [1024, 512, 256]
    loss = 0.0
    for n in scales:
        hop = max(1, n // 4)
        m1 = stft_mag(y, n_fft=n, hop_length=hop)
        m2 = stft_mag(y_hat, n_fft=n, hop_length=hop)
        loss = loss + F.l1_loss(torch.log1p(m2), torch.log1p(m1))
    return loss / len(scales)
class MagicTokenizer(nn.Module):
    @magicwindow_log
    def __init__(self, transformer: nn.Module, cfg: Optional[Dict[str, Any]] = None):
        super().__init__()
        if cfg is None:
            cfg = {}
        self.n_mels = cfg.get("n_mels", 80)
        self.embed_dim = cfg.get("embed_dim", 512)
        self.filter_kernel = cfg.get("filter_kernel", 1024)
        self.hop = cfg.get("hop", 256)
        self.backbone_extractor = BackboneFeatureExtractor()
        self.tokenizer_filter = LearnableFilterbank(n_mels=self.n_mels, kernel_size=self.filter_kernel, hop=self.hop)
        self.image_adapter = ImageAdapter(n_mels=self.n_mels, backbone_extractor=self.backbone_extractor)
        self.text_adapter = TextAdapter(n_mels=self.n_mels)
        self.tab_adapter = TabularAdapter(n_mels=self.n_mels)

        self.encoder = ConvEncoder(in_ch=self.n_mels, embed_dim=self.embed_dim, n_layers=cfg.get("encoder_layers", 3))
        self.decoder = ConvDecoder(out_ch=self.n_mels, embed_dim=self.embed_dim, n_layers=cfg.get("encoder_layers", 3))

        self.rvq = GroupedResidualVQ(dim=self.embed_dim, groups=cfg.get("rvq_groups", 8), K=cfg.get("rvq_K", 256), levels=cfg.get("rvq_levels", 3))
        self.to_transformer = nn.Linear(self.embed_dim, self.embed_dim)
        self.from_transformer = nn.Linear(self.embed_dim, self.embed_dim)

        self.transformer = transformer
        self.diffusion = DiffusionVocoder(cond_dim=self.n_mels)
        self.flow = FlowVocoder(in_channels=1, n_flows=cfg.get("flow_steps", 6))
        self.refiner = GANGenerator(n_mels=self.n_mels)
        self.msd = MultiScaleDiscriminator()

    @magicwindow_log
    def encode(self, raw: Union[torch.Tensor, str, List[str]], modality: str = "audio",
               structured_dropout_p: float = 0.0) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Robust encode that accepts:
          - audio: Tensor (B, L) or (L,)
          - image: Tensor(s)
          - text: str, list[str], or tensor/list of per-sample mels
        Returns:
          - emb: Tensor (B, T_seq, D) (ready for transformer)
          - meta: dict with indices/skips/mels_shape
        """

        # helper to coerce text_adapter output into (B, n_mels, T) tensor
        def _coerce_to_batched_mels(mels_or_list):
            # If already a tensor: ensure shape (B, n_mels, T)
            if isinstance(mels_or_list, torch.Tensor):
                m = mels_or_list
                if m.dim() == 2:
                    # single-sample (n_mels, T) -> (1, n_mels, T)
                    m = m.unsqueeze(0)
                if m.dim() == 3:
                    return m.float()
                raise ValueError(f"Unexpected mels tensor shape: {tuple(m.shape)}")

            # If list/tuple: each element should be (n_mels, T) tensor-like
            if isinstance(mels_or_list, (list, tuple)):
                tensors = []
                for item in mels_or_list:
                    if isinstance(item, torch.Tensor):
                        t = item
                    else:
                        # try to coerce numpy or other array-like into tensor
                        t = torch.as_tensor(item)
                    # if (1, n_mels, T) -> squeeze
                    if t.dim() == 3 and t.size(0) == 1:
                        t = t.squeeze(0)
                    if t.dim() != 2:
                        raise ValueError(
                            f"Each element returned by adapter must be shape (n_mels, T). Got {tuple(t.shape)}")
                    tensors.append(t.float())

                # pad to same time length
                maxT = max(t.size(1) for t in tensors)
                B = len(tensors)
                n_mels = tensors[0].size(0)
                batched = tensors[0].new_zeros((B, n_mels, maxT))
                for i, t in enumerate(tensors):
                    L = t.size(1)
                    batched[i, :, :L] = t
                return batched

            raise TypeError(f"text_adapter returned unsupported type: {type(mels_or_list)}")

        # dispatch by modality
        if modality == "audio":
            mels = self.tokenizer_filter(raw)
        elif modality == "image":
            mels = self.image_adapter(raw)
        elif modality == "text":
            # text_adapter may accept: single string, list[str], or token ids, and may return:
            # - Tensor (n_mels, T) or (B, n_mels, T)
            # - list of per-sample tensors
            # - (less commonly) other structures
            # Call it and then coerce the result into a batched tensor.
            try:
                mels_out = self.text_adapter(raw)
            except Exception:
                # If the adapter raises for lists, try per-sample fallback
                if isinstance(raw, (list, tuple)):
                    per = []
                    for s in raw:
                        per.append(self.text_adapter(s))
                    mels_out = per
                else:
                    mels_out = self.text_adapter(raw)

            mels = _coerce_to_batched_mels(mels_out)

        elif modality == "tabular":
            mels = self.tab_adapter(raw)
        else:
            raise ValueError("unsupported modality")

        # final sanity check: must be (B, n_mels, T)
        if not isinstance(mels, torch.Tensor) or mels.dim() != 3:
            raise ValueError(
                f"encode: expected mels tensor shape (B, n_mels, T) after coercion, got {type(mels)} {getattr(mels, 'shape', None)}")

        # proceed with encoder -> rvq -> transformer projection
        z, skips = self.encoder(mels)  # encoder likely returns (B, D, T')
        # ensure shape (B, T', D)
        z = z.permute(0, 2, 1).contiguous()
        qst, indices, qsum = self.rvq(z, structured_dropout_p=structured_dropout_p)
        emb = self.to_transformer(qst)
        meta = {"indices": indices, "skips": skips, "mels_shape": mels.shape}
        return emb, meta

    @magicwindow_log
    def decode_from_embeddings(self, embeddings: torch.Tensor, meta: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        z = self.from_transformer(embeddings)
        z = z.permute(0, 2, 1).contiguous()
        skips = meta.get("skips", None) if meta else None
        mel_hat = self.decoder(z, skips=skips)
        return mel_hat

    @magicwindow_log
    def decode_from_indices(self, indices: List[List[torch.LongTensor]], use_vocoder: Optional[bool] = False) -> torch.Tensor:
        G, L = self.rvq.groups, self.rvq.levels
        if not (len(indices) == G and all(len(indices[g]) == L for g in range(G))):
            raise ValueError("indices must be shaped List[groups][levels] each (B,T) LongTensor")
        device = self.rvq.codebooks.device
        B, T = indices[0][0].shape
        group_embs = []
        for g in range(G):
            grp_sum = torch.zeros((B, T, self.rvq.group_dim), device=device)
            for l in range(L):
                idx = indices[g][l].reshape(-1)
                cb = self.rvq.codebooks[g, l]
                chosen = cb[idx].view(B, T, -1)
                grp_sum += chosen
            group_embs.append(grp_sum)
        quantized = torch.cat(group_embs, dim=-1)
        emb = self.to_transformer(quantized)
        mel_hat = self.decode_from_embeddings(emb, meta={"skips": None})
        if not use_vocoder:
            return mel_hat
        z_sample = torch.randn(B, 1, mel_hat.shape[-1], device=device)
        coarse = self.flow.reverse(z_sample)
        wave = self.refiner(mel_hat, coarse)
        return wave

    @magicwindow_log
    def sample_fast(self, indices: List[List[torch.LongTensor]]) -> torch.Tensor:
        mel_hat = self.decode_from_indices(indices, use_vocoder=False)
        B = mel_hat.shape[0]
        z_sample = torch.randn(B, 1, mel_hat.shape[-1], device=mel_hat.device)
        coarse = self.flow.reverse(z_sample)
        refined = self.refiner(mel_hat, coarse)
        return refined

    @magicwindow_log
    def diffusion_step(self, noisy_wave: torch.Tensor, cond_mel: torch.Tensor) -> torch.Tensor:
        pred = self.diffusion(noisy_wave, cond_mel)
        return pred

class MagicMoE(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int = 2,
        alpha: float = 1.0,
        router_jitter: float = 1e-5,
        gator=None,
        gator_top_k: int = 3,
        gator_threshold: float = 0.65,
        gator_embedding_dim: Optional[int] = None,
        load_balance_coeff: float = 1e-2,
        gator_router_alpha: float = 8.0,
    ):
        try:
            MagicWindow(None, "MagicMoE.__init__:entry", inputs={"hidden_dim": hidden_dim, "num_experts": num_experts})
        except Exception:
            pass
        try:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.expert_dim = expert_dim
            self.num_experts = num_experts
            self.top_k = top_k
            self.alpha = alpha
            self.router_jitter = router_jitter

            self.shared_expert = nn.Sequential(nn.Linear(hidden_dim, expert_dim), nn.ReLU(), nn.Linear(expert_dim, hidden_dim))
            self.experts = nn.ModuleList([PhimoeBlockSparseTop2MLP(None, hidden_dim=hidden_dim, ffn_dim=expert_dim) for _ in range(num_experts)])
            self.router = nn.Linear(hidden_dim, num_experts, bias=False)

            self.gate_up_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, 2 * expert_dim))
            self.down_proj = nn.Parameter(torch.empty(num_experts, expert_dim, hidden_dim))
            nn.init.xavier_uniform_(self.gate_up_proj)
            nn.init.xavier_uniform_(self.down_proj)

            self.gator = gator
            self.gator_top_k = gator_top_k
            self.gator_threshold = gator_threshold
            self.gator_embedding_dim = gator_embedding_dim if gator_embedding_dim is not None else hidden_dim
            if self.gator is not None:
                self.gator_expert_module = GatorExpert(hidden_dim=hidden_dim, doc_dim=self.gator_embedding_dim)
            else:
                self.gator_expert_module = None
            if self.gator_embedding_dim != hidden_dim:
                self._gator_doc_to_hidden = nn.Linear(self.gator_embedding_dim, hidden_dim, bias=False)
            else:
                self._gator_doc_to_hidden = None

            self.grouped_expert_weights = None
            self.load_balance_coeff = load_balance_coeff
            self.gator_router_alpha = gator_router_alpha

            self._mode = "train"
            self._inference_cache = {}

            try:
                MagicWindow(None, "MagicMoE.__init__:exit", outputs={"num_experts": self.num_experts})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def set_mode(self, mode: str):
        try:
            MagicWindow(None, "MagicMoE.set_mode:entry", inputs={"mode": mode})
        except Exception:
            pass
        try:
            if mode not in {"train", "inference"}:
                raise ValueError("mode must be 'train' or 'inference'")
            self._mode = mode
            try:
                MagicWindow(None, "MagicMoE.set_mode:exit", outputs={"mode": self._mode})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE.set_mode:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def set_grouped_expert_weights(self, weights_tensor: torch.Tensor):
        try:
            MagicWindow(None, "MagicMoE.set_grouped_expert_weights:entry", inputs={"weights_shape": getattr(weights_tensor, "shape", None)})
        except Exception:
            pass
        try:
            assert weights_tensor.ndim == 3 and weights_tensor.shape[0] == self.num_experts
            self.grouped_expert_weights = weights_tensor.to(next(self.parameters()).device)
            try:
                MagicWindow(None, "MagicMoE.set_grouped_expert_weights:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE.set_grouped_expert_weights:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def prepare_inference(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None):
        try:
            MagicWindow(None, "MagicMoE.prepare_inference:entry", inputs={"device": str(device), "dtype": str(dtype)})
        except Exception:
            pass
        try:
            if device is None:
                device = next(self.parameters()).device
            if dtype is None:
                dtype = self.gate_up_proj.dtype
            cache = {}
            cache["gate_up_proj"] = self.gate_up_proj.to(device=device, dtype=dtype).contiguous()
            cache["down_proj"] = self.down_proj.to(device=device, dtype=dtype).contiguous()
            cache["device"] = device
            cache["dtype"] = dtype
            self._inference_cache = cache
            try:
                MagicWindow(None, "MagicMoE.prepare_inference:exit", outputs={"device": str(device)})
            except Exception:
                pass
            return cache
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE.prepare_inference:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def clear_inference_cache(self):
        try:
            MagicWindow(None, "MagicMoE.clear_inference_cache:entry", inputs={})
        except Exception:
            pass
        try:
            self._inference_cache = {}
            try:
                MagicWindow(None, "MagicMoE.clear_inference_cache:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE.clear_inference_cache:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _run_gator_retrieval(self, hidden_states: torch.Tensor, device: torch.device):
        try:
            MagicWindow(None, "MagicMoE._run_gator_retrieval:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            B, S, H = hidden_states.shape
            seq_queries = hidden_states.mean(dim=1)
            q_np = seq_queries.detach().cpu().numpy().astype("float32")
            ids_np, vecs_np = self.gator.get_top_docs(q_np, n_docs=self.gator_top_k)
            doc_vectors = torch.from_numpy(vecs_np).to(device=device, dtype=hidden_states.dtype)
            try:
                MagicWindow(None, "MagicMoE._run_gator_retrieval:exit", outputs={"ids_shape": getattr(ids_np, "shape", None)})
            except Exception:
                pass
            return ids_np, doc_vectors
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE._run_gator_retrieval:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _compute_expected_load(self, selected_experts: torch.LongTensor, routing_weights: torch.Tensor):
        try:
            MagicWindow(None, "MagicMoE._compute_expected_load:entry", inputs={"selected_shape": getattr(selected_experts, "shape", None)})
        except Exception:
            pass
        try:
            device = selected_experts.device
            E = self.num_experts
            expected_load = torch.zeros(E, device=device, dtype=routing_weights.dtype)
            T = selected_experts.size(0)
            for k in range(selected_experts.size(1)):
                idx = selected_experts[:, k]
                vals = routing_weights[:, k]
                expected_load = expected_load.scatter_add(0, idx, vals)
            try:
                MagicWindow(None, "MagicMoE._compute_expected_load:exit", outputs={"expected_load_len": expected_load.numel()})
            except Exception:
                pass
            return expected_load
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE._compute_expected_load:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _dispatch_forward(self, x_flat, selected_experts, routing_weights):
        try:
            MagicWindow(None, "MagicMoE._dispatch_forward:entry", inputs={"x_flat_shape": getattr(x_flat, "shape", None)})
        except Exception:
            pass
        try:
            if self.grouped_expert_weights is not None:
                T = x_flat.size(0)
                top_k = selected_experts.size(1)
                tokens_per_expert = torch.histc(selected_experts.flatten().to(torch.float32), bins=self.num_experts, min=0, max=self.num_experts - 1).to(torch.long)
                flatten_indices = selected_experts.view(-1)
                sorted_indices = torch.argsort(flatten_indices)
                permuted_tokens = x_flat.index_select(0, sorted_indices // top_k)
                expert_perm_out = sequential_gemm(permuted_tokens, self.grouped_expert_weights.to(permuted_tokens.device, permuted_tokens.dtype), tokens_per_expert)
                unpermuted_tokens = torch.zeros((selected_experts.numel(), expert_perm_out.size(1)), dtype=expert_perm_out.dtype, device=expert_perm_out.device)
                unpermuted_tokens.index_copy_(0, sorted_indices, expert_perm_out)
                unpermuted_tokens = unpermuted_tokens.view(-1, selected_experts.size(1), expert_perm_out.size(1))
                final = (unpermuted_tokens * routing_weights.unsqueeze(-1)).sum(dim=1)
                T = x_flat.size(0)
                E = self.num_experts
                H = final.size(-1)
                expert_outs = torch.zeros((E, T, H), device=final.device, dtype=final.dtype)
                for k in range(selected_experts.size(1)):
                    sel = selected_experts[:, k]
                    rows = unpermuted_tokens[:, k, :]
                    Tidx = torch.arange(T, device=rows.device)
                    expert_outs[sel, Tidx, :] = rows
                try:
                    MagicWindow(None, "MagicMoE._dispatch_forward:exit", outputs={"final_shape": getattr(final, "shape", None)})
                except Exception:
                    pass
                return final, expert_outs
            else:
                final, expert_outs = moe_forward(x_flat, selected_experts, routing_weights, self.experts)
                try:
                    MagicWindow(None, "MagicMoE._dispatch_forward:exit", outputs={"final_shape": getattr(final, "shape", None)})
                except Exception:
                    pass
                return final, expert_outs
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE._dispatch_forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, past_values, return_aux: bool = False):
        try:
            MagicWindow(None, "MagicMoE.forward:entry", inputs={"past_values_shape": getattr(past_values, "shape", None), "return_aux": return_aux})
        except Exception:
            pass
        try:
            hidden_states = past_values
            B, S, H = hidden_states.shape
            x_flat = hidden_states.view(-1, H)
            T = x_flat.size(0)

            router_logits = self.router(x_flat)

            token_best_doc_idx = None
            doc_vectors = None
            best_sim = None

            if self.gator is not None:
                device = x_flat.device
                try:
                    ids_np, doc_vectors = self._run_gator_retrieval(hidden_states, device=device)
                    if self._gator_doc_to_hidden is not None:
                        doc_vectors_hidden = self._gator_doc_to_hidden(doc_vectors.view(-1, doc_vectors.size(-1))).view(B, self.gator_top_k, H)
                    elif doc_vectors.size(-1) != H:
                        if doc_vectors.size(-1) > H:
                            doc_vectors_hidden = doc_vectors[..., :H]
                        else:
                            pad_size = H - doc_vectors.size(-1)
                            pad = torch.zeros(B, self.gator_top_k, pad_size, device=device, dtype=doc_vectors.dtype)
                            doc_vectors_hidden = torch.cat([doc_vectors, pad], dim=-1)
                    else:
                        doc_vectors_hidden = doc_vectors

                    x_norm = F.normalize(x_flat, dim=-1)
                    seq_indices = (torch.arange(T, device=device) // S).long()
                    seq_doc_vectors = doc_vectors_hidden[seq_indices]
                    docs_norm = F.normalize(seq_doc_vectors, dim=-1)
                    cos_sim = torch.einsum("th,tkh->tk", x_norm, docs_norm)
                    best_sim, best_idx = cos_sim.max(dim=-1)
                    token_best_doc_idx = best_idx
                    gator_idx = self.num_experts - 1
                    router_logits[:, gator_idx] = router_logits[:, gator_idx] + self.gator_router_alpha * best_sim.to(router_logits.dtype)
                except Exception:
                    token_best_doc_idx = None
                    doc_vectors = None
                    best_sim = None

            routing_weights, selected_experts = sparsemixer(router_logits, jitter_eps=self.router_jitter, training=(self._mode == "train"), top_k=self.top_k)

            expected_load = self._compute_expected_load(selected_experts, routing_weights)
            load_loss = None
            if self.load_balance_coeff and self.load_balance_coeff > 0:
                T_total = float(T)
                target = T_total / float(self.num_experts)
                load_loss = ((expected_load - target) ** 2).mean() * self.load_balance_coeff

            final_flat, expert_outs = self._dispatch_forward(x_flat, selected_experts, routing_weights)

            if self.gator is not None and token_best_doc_idx is not None and self.gator_expert_module is not None and doc_vectors is not None:
                gator_idx = self.num_experts - 1
                assigned_mask = (selected_experts == gator_idx).any(dim=-1)
                if assigned_mask.any():
                    tok_idx = torch.nonzero(assigned_mask, as_tuple=False).squeeze(-1)
                    seq_idx = (tok_idx // S).long()
                    best_doc_idx = token_best_doc_idx[tok_idx].to(torch.long)
                    per_token_docs = doc_vectors[seq_idx, best_doc_idx]
                    token_inputs = x_flat[tok_idx]
                    gator_out = self.gator_expert_module(token_inputs, per_token_docs)
                    prev_gator_raw = expert_outs[gator_idx, tok_idx]
                    mask_slots = (selected_experts[tok_idx] == gator_idx)
                    per_token_weights = (routing_weights[tok_idx] * mask_slots.float()).sum(dim=-1).unsqueeze(-1)
                    final_flat.index_add_(0, tok_idx, -prev_gator_raw * per_token_weights)
                    final_flat.index_add_(0, tok_idx, gator_out * per_token_weights)

            out_flat = final_flat + self.shared_expert(x_flat)
            out = out_flat.view(B, S, H)

            if return_aux:
                aux = {
                    "load_loss": load_loss,
                    "expected_load": expected_load,
                    "selected_experts": selected_experts,
                    "routing_weights": routing_weights,
                }
                try:
                    MagicWindow(None, "MagicMoE.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
                except Exception:
                    pass
                return out, aux

            try:
                MagicWindow(None, "MagicMoE.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "MagicMoE.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

_USE_SDP_ATTENTION = hasattr(F, "scaled_dot_product_attention")

class MagicMultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int = 0,
        qk_head_dim: Optional[int] = None,
        v_head_dim: Optional[int] = None,
        num_key_value_heads: Optional[int] = None,
        kv_lora_rank: Optional[int] = None,
        q_lora_rank: Optional[int] = None,
        rope_interleave: bool = False,
        attention_bias: bool = False,
        use_sinks: bool = False,
    ):
        try:
            MagicWindow(None, "MagicMultiHeadAttention.__init__:entry", inputs={
                "d_model": d_model, "n_heads": n_heads, "layer_idx": layer_idx
            })
        except Exception:
            pass

        try:
            super().__init__()
            cfg = SimpleNamespace()
            cfg.num_attention_heads = n_heads
            cfg.num_key_value_heads = num_key_value_heads or n_heads
            cfg.hidden_size = d_model
            cfg.head_dim = (d_model // n_heads) if qk_head_dim is None else qk_head_dim
            cfg.qk_head_dim = qk_head_dim or cfg.head_dim
            cfg.v_head_dim = v_head_dim or cfg.qk_head_dim
            cfg.qk_rope_head_dim = getattr(cfg, "qk_rope_head_dim", cfg.qk_head_dim)
            cfg.qk_nope_head_dim = max(0, cfg.qk_head_dim - cfg.qk_rope_head_dim)
            cfg.rope_interleave = rope_interleave
            cfg.kv_lora_rank = kv_lora_rank
            cfg.q_lora_rank = q_lora_rank
            cfg.attention_bias = attention_bias
            cfg.attention_dropout = 0.0
            cfg.use_sinks = use_sinks
            cfg._attn_implementation = "eager"
            self.attn = MagicAttention(cfg, layer_idx)
            self.num_key_value_groups = self.attn.num_key_value_groups
            self.num_key_value_heads = self.attn.num_key_value_heads
            self.qk_head_dim = self.attn.qk_head_dim
            self.v_head_dim = self.attn.v_head_dim
            self.layer_idx = layer_idx
            try:
                MagicWindow(None, "MagicMultiHeadAttention.__init__:exit", outputs={
                    "num_heads": n_heads, "qk_head_dim": self.qk_head_dim
                })
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicMultiHeadAttention.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(
            self,
            hidden_states: torch.Tensor,
            key_value_states: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            rotary: Optional[nn.Module] = None,
            rel_bias: Optional[Callable] = None,
            past_key_value: Optional[Any] = None,
            use_cache: bool = False,
            is_cross: bool = False,
            position_ids: Optional[torch.LongTensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            **kwargs
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:

        global q_pos
        try:
            MagicWindow(None, "MagicMultiHeadAttention.forward:entry", inputs={
                "hidden_shape": getattr(hidden_states, "shape", None),
                "is_cross": is_cross,
                "use_cache": use_cache
            })
        except Exception:
            pass

        try:
            B, T, D = hidden_states.shape

            if rotary is not None:
                q_pos = position_ids if position_ids is not None else torch.arange(T,
                                                                                   device=hidden_states.device).unsqueeze(
                    0).expand(B, T)
                cos, sin = rotary(hidden_states, q_pos)
                position_embeddings = (cos, sin)
            else:
                device, dtype = hidden_states.device, hidden_states.dtype
                position_embeddings = (
                    torch.zeros(B, T, 0, device=device, dtype=dtype),
                    torch.zeros(B, T, 0, device=device, dtype=dtype)
                )

            if is_cross and key_value_states is not None:
                try:
                    out, attn_weights = self.attn.forward(
                        key_value_states if False else hidden_states,
                        position_embeddings,
                        attn_mask,
                        past_key_value,
                        cache_position
                    )
                    try:
                        MagicWindow(None, "MagicMultiHeadAttention.forward:exit",
                                    outputs={"out_shape": getattr(out, "shape", None)})
                    except Exception:
                        pass
                    return out, None, attn_weights
                except Exception:
                    q_proj_fn = getattr(self.attn, "q_proj", None) or getattr(self.attn, "q_b_proj", None)
                    if q_proj_fn is None:
                        raise RuntimeError(
                            "Underlying Attention does not expose q_proj/q_b_proj for fallback cross-attn; please use an Attention variant that supports cross-attn directly.")
                    q = q_proj_fn(hidden_states) if getattr(self.attn, "q_proj",
                                                            None) is not None else self.attn.q_b_proj(
                        self.attn.q_a_layernorm(self.attn.q_a_proj(hidden_states)))
                    q = q.view(B, T, self.attn.num_heads, self.attn.qk_head_dim).transpose(1, 2)

                    if hasattr(self.attn, "k_proj") and self.attn.k_proj is not None:
                        k = self.attn.k_proj(key_value_states).view(B, key_value_states.shape[1],
                                                                    self.attn.num_key_value_heads,
                                                                    self.attn.head_dim).transpose(1, 2)
                    else:
                        if hasattr(self.attn, "kv_a_proj_with_mqa") and self.attn.kv_a_proj_with_mqa is not None:
                            compressed_kv = self.attn.kv_a_proj_with_mqa(key_value_states)
                            k_pass_raw, k_rot_raw = torch.split(compressed_kv,
                                                                [self.attn.kv_lora_rank, self.attn.qk_rope_head_dim],
                                                                dim=-1)
                            k_pass_full = self.attn.kv_b_proj(self.attn.kv_a_layernorm(k_pass_raw))
                            k_pass_full = k_pass_full.view(B, key_value_states.shape[1], self.attn.num_heads, (
                                        self.attn.qk_nope_head_dim + self.attn.v_head_dim)).transpose(1, 2)
                            k, _ = torch.split(k_pass_full, [self.attn.qk_nope_head_dim, self.attn.v_head_dim], dim=-1)
                        else:
                            raise RuntimeError("Cannot derive k_proj from Attention instance for cross-attn fallback.")
                    if hasattr(self.attn, "v_proj") and self.attn.v_proj is not None:
                        v = self.attn.v_proj(key_value_states).view(B, key_value_states.shape[1],
                                                                    self.attn.num_key_value_heads,
                                                                    self.attn.v_head_dim).transpose(1, 2)
                    else:
                        if 'value_states' in locals():
                            v = value_states
                        else:
                            raise RuntimeError("Cannot derive v_proj for cross-attn fallback.")
                    if rotary is not None:
                        cos_q, sin_q = rotary(hidden_states, q_pos)
                        seq_k = k.shape[2]
                        pos_k = cache_position if cache_position is not None else torch.arange(seq_k,
                                                                                               device=hidden_states.device).unsqueeze(
                            0).expand(B, seq_k)
                        cos_k, sin_k = rotary(key_value_states, pos_k)
                        q_rot = q[..., -self.attn.qk_rope_head_dim:]
                        q_pass = q[..., : q.shape[-1] - q_rot.shape[-1]] if q.shape[-1] != q_rot.shape[-1] else None
                        q_rot, _ = apply_rotary_pos_emb(q_rot, q_rot, cos_q, sin_q)
                        if k.shape[-1] >= q_rot.shape[-1]:
                            k_rot = k[..., : q_rot.shape[-1]]
                            _, k_rot = apply_rotary_pos_emb(k_rot, k_rot, cos_k, sin_k)
                            if k.shape[-1] != k_rot.shape[-1]:
                                k = torch.cat([k_rot, k[..., k_rot.shape[-1]:]], dim=-1)
                            else:
                                k = k_rot
                    attn_out, attn_weights = eager_attention_forward(
                        self.attn,
                        q,
                        k,
                        v,
                        attn_mask,
                        scaling=float(self.attn.qk_head_dim ** -0.5),
                        dropout=self.attn.attention_dropout if self.attn.training else 0.0
                    )
                    attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
                    out = self.attn.o_proj(attn_out)
                    try:
                        MagicWindow(None, "MagicMultiHeadAttention.forward:exit",
                                    outputs={"out_shape": getattr(out, "shape", None)})
                    except Exception:
                        pass
                    return out, None, attn_weights
            else:
                out, attn_weights = self.attn.forward(
                    hidden_states,
                    position_embeddings,
                    attn_mask,
                    past_key_value,
                    cache_position
                )
                present = None
                if isinstance(past_key_value, tuple) and use_cache:
                    try:
                        k_proj_fn = getattr(self.attn, "k_proj", None)
                        v_proj_fn = getattr(self.attn, "v_proj", None)
                        if k_proj_fn is not None and v_proj_fn is not None:
                            k_cur = k_proj_fn(hidden_states).view(B, T, self.attn.num_key_value_heads,
                                                                  self.attn.head_dim).transpose(1, 2)
                            v_cur = v_proj_fn(hidden_states).view(B, T, self.attn.num_key_value_heads,
                                                                  self.attn.v_head_dim).transpose(1, 2)
                            past_k, past_v = past_key_value
                            k_cat = torch.cat([past_k, k_cur], dim=2)
                            v_cat = torch.cat([past_v, v_cur], dim=2)
                            present = (k_cat, v_cat)
                    except Exception:
                        present = None
                try:
                    MagicWindow(None, "MagicMultiHeadAttention.forward:exit", outputs={
                        "out_shape": getattr(out, "shape", None),
                        "attn_weights_shape": getattr(attn_weights, "shape", None)
                    })
                except Exception:
                    pass
                return out, present, attn_weights
        except Exception as e:
            try:
                MagicWindow(None, "MagicMultiHeadAttention.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class SimpleAdapter(nn.Module):
    def __init__(self, input_dim: int, d_model: int):
        try:
            MagicWindow(None, "SimpleAdapter.__init__:entry", inputs={"input_dim": input_dim, "d_model": d_model})
        except Exception:
            pass
        try:
            super().__init__()
            self.proj = nn.Linear(input_dim, d_model)
            try:
                MagicWindow(None, "SimpleAdapter.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "SimpleAdapter.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "SimpleAdapter.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            out = self.proj(x)
            try:
                MagicWindow(None, "SimpleAdapter.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "SimpleAdapter.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class AutoEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        norm_type: str = "rmsnorm",
        attn_module: Optional[nn.Module] = None,
        ffn_module: Optional[nn.Module] = None,
        use_moe: bool = False,
        moe_params: Optional[dict] = None,
        rotary: Optional[RotaryPositionalEncoding] = None,
        rel_bias: Optional[RelativePositionBias] = None,
        domain_adapter: Optional[nn.Module] = None,
        use_cache: bool = False,
        activation_checkpoint: bool = False,
        return_dict: bool = False,
    ):
        try:
            MagicWindow(None, "AutoEncoderLayer.__init__:entry", inputs={"d_model": d_model, "n_heads": n_heads})
        except Exception:
            pass
        try:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_ff = d_ff
            self.norm1 = get_norm(norm_type, d_model)
            self.norm2 = get_norm(norm_type, d_model)
            self.attn = attn_module if attn_module is not None else MagicMultiHeadAttention(d_model, n_heads)
            self.rotary = rotary
            self.rel_bias = rel_bias
            self.use_moe = use_moe
            if use_moe:
                moep = moe_params or {}
                self.ffn = MagicMoE(d_model, d_ff, **moep)
            else:
                self.ffn = ffn_module if ffn_module is not None else SwiGLUFFN(d_model, d_ff)
            self.domain_adapter = domain_adapter
            self.use_cache = use_cache
            self.activation_checkpoint = activation_checkpoint
            self.return_dict = return_dict
            try:
                MagicWindow(None, "AutoEncoderLayer.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "AutoEncoderLayer.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _block(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
               image_latents: Optional[torch.Tensor] = None,
               past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        try:
            MagicWindow(None, "AutoEncoderLayer._block:entry", inputs={
                "hidden_shape": getattr(hidden_states, "shape", None),
                "has_image_latents": image_latents is not None
            })
        except Exception:
            pass
        try:
            if self.domain_adapter is not None and image_latents is not None:
                hidden_states = hidden_states + self.domain_adapter(image_latents)
            position_embeddings = None
            try:
                if getattr(self, "rotary", None) is not None:
                    bsz, seqlen, _ = hidden_states.shape
                    pos_ids = torch.arange(seqlen, device=hidden_states.device, dtype=torch.long).unsqueeze(0).expand(
                        bsz, -1)
                    position_embeddings = self.rotary(hidden_states, pos_ids)
                    if position_embeddings is not None and not (
                            isinstance(position_embeddings, tuple) and len(position_embeddings) == 2):
                        if hasattr(self.rotary, "precompute_cos_sin"):
                            try:
                                self.rotary.precompute_cos_sin(seqlen, device=hidden_states.device)
                                cos = getattr(self.rotary, "_cached_cos", None)
                                sin = getattr(self.rotary, "_cached_sin", None)
                                if cos is not None and sin is not None:
                                    position_embeddings = (
                                        cos[:seqlen].unsqueeze(0).expand(bsz, -1, -1).to(dtype=hidden_states.dtype),
                                        sin[:seqlen].unsqueeze(0).expand(bsz, -1, -1).to(dtype=hidden_states.dtype),
                                    )
                                else:
                                    position_embeddings = None
                            except Exception:
                                position_embeddings = None
                        else:
                            position_embeddings = None
            except Exception as e:
                print("[Runner][WARN] rotary computation failed in encoder layer:", e)
                position_embeddings = None
            residual = hidden_states
            h = self.norm1(hidden_states)
            attn_out, present_kv, attn_w = self.attn(
                h,
                attn_mask=attention_mask,
                position_embeddings=position_embeddings,
                rotary=getattr(self, "rotary", None),
                rel_bias=self.rel_bias,
                past_key_value=past_key_value,
                use_cache=self.use_cache,
                is_cross=False,
                cache_position=None,
            )
            hidden_states = residual + attn_out
            residual = hidden_states
            h2 = self.norm2(hidden_states)
            ff_out = self.ffn(h2)
            hidden_states = residual + ff_out
            try:
                MagicWindow(None, "AutoEncoderLayer._block:exit",
                            outputs={"out_shape": getattr(hidden_states, "shape", None)})
            except Exception:
                pass
            return hidden_states, present_kv, attn_w
        except Exception as e:
            try:
                MagicWindow(None, "AutoEncoderLayer._block:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, image_latents: Optional[torch.Tensor] = None, past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        try:
            MagicWindow(None, "AutoEncoderLayer.forward:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            if self.activation_checkpoint and self.training:
                out, pk, aw = torch.utils.checkpoint.checkpoint(self._block, hidden_states, attention_mask if attention_mask is not None else torch.tensor([], device=hidden_states.device), image_latents if image_latents is not None else torch.tensor([], device=hidden_states.device), past_key_value if past_key_value is not None else torch.tensor([], device=hidden_states.device))
            else:
                out, pk, aw = self._block(hidden_states, attention_mask, image_latents, past_key_value)

            if self.return_dict:
                res = {"hidden_states": out, "present_key_value": pk, "attn": aw}
            else:
                res = (out, pk, aw)

            try:
                MagicWindow(None, "AutoEncoderLayer.forward:exit", outputs={"result_summary": summarize(res)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "AutoEncoderLayer.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class AutoDecoderLayer(AutoEncoderLayer):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, cross_attn_module: Optional[nn.Module] = None, cross_rotary: Optional[RotaryPositionalEncoding] = None, cross_rel_bias: Optional[RelativePositionBias] = None, **kwargs):
        try:
            MagicWindow(None, "AutoDecoderLayer.__init__:entry", inputs={"d_model": d_model, "n_heads": n_heads})
        except Exception:
            pass
        try:
            super().__init__(d_model, n_heads, d_ff, **kwargs)
            self.cross_attn = cross_attn_module if cross_attn_module is not None else MagicMultiHeadAttention(d_model, n_heads)
            self.cross_rotary = cross_rotary
            self.cross_rel_bias = cross_rel_bias
            try:
                MagicWindow(None, "AutoDecoderLayer.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "AutoDecoderLayer.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def _block(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            encoder_attention_mask: Optional[torch.Tensor] = None,
            image_latents: Optional[torch.Tensor] = None,
            past_key_value: Optional[
                Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
            cache_position: Optional[torch.LongTensor] = None,
    ):
        try:
            MagicWindow(None, "AutoDecoderLayer._block:entry",
                        inputs={"hidden_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            self_past = None
            cross_past = None
            if past_key_value is not None:
                if isinstance(past_key_value, tuple) and len(past_key_value) == 2:
                    self_past = past_key_value[0]
                    cross_past = past_key_value[1]
                else:
                    self_past = past_key_value

            if self.domain_adapter is not None and image_latents is not None:
                hidden_states = hidden_states + self.domain_adapter(image_latents)

            position_embeddings_self = None
            try:
                if getattr(self, "rotary", None) is not None:
                    bsz, seqlen, _ = hidden_states.shape
                    if cache_position is not None:
                        if cache_position.dim() == 2 and cache_position.shape[1] == seqlen:
                            pos_ids = cache_position
                        else:
                            start = cache_position.view(-1, 1) if cache_position.dim() == 2 else cache_position
                            if start.numel() == bsz:
                                pos_ids = start.unsqueeze(1) + torch.arange(0, seqlen, device=hidden_states.device,
                                                                            dtype=torch.long).unsqueeze(0)
                            else:
                                pos_ids = torch.arange(seqlen, device=hidden_states.device, dtype=torch.long).unsqueeze(
                                    0).expand(bsz, -1)
                    else:
                        pos_ids = torch.arange(seqlen, device=hidden_states.device, dtype=torch.long).unsqueeze(
                            0).expand(bsz, -1)
                    position_embeddings_self = self.rotary(hidden_states, pos_ids)
                    if position_embeddings_self is not None and not (
                            isinstance(position_embeddings_self, tuple) and len(position_embeddings_self) == 2):
                        if hasattr(self.rotary, "precompute_cos_sin"):
                            try:
                                self.rotary.precompute_cos_sin(seqlen, device=hidden_states.device)
                                cos = getattr(self.rotary, "_cached_cos", None)
                                sin = getattr(self.rotary, "_cached_sin", None)
                                if cos is not None and sin is not None:
                                    position_embeddings_self = (
                                        cos[:seqlen].unsqueeze(0).expand(bsz, -1, -1).to(dtype=hidden_states.dtype),
                                        sin[:seqlen].unsqueeze(0).expand(bsz, -1, -1).to(dtype=hidden_states.dtype),
                                    )
                                else:
                                    position_embeddings_self = None
                            except Exception:
                                position_embeddings_self = None
                        else:
                            position_embeddings_self = None
            except Exception as e:
                print("[Runner][WARN] rotary (self) computation failed in decoder layer:", e)
                position_embeddings_self = None
            residual = hidden_states
            h = self.norm1(hidden_states)
            self_out, present_self_kv, self_attn_w = self.attn(
                h,
                attn_mask=attention_mask,
                rotary=getattr(self, "rotary", None),
                rel_bias=self.rel_bias,
                past_key_value=self_past,
                use_cache=self.use_cache,
                is_cross=False,
                position_embeddings=position_embeddings_self,
                cache_position=cache_position,
            )
            hidden_states = residual + self_out
            present_cross_kv = None
            cross_attn_w = None
            if encoder_hidden_states is not None:
                position_embeddings_cross = None
                try:
                    if getattr(self, "cross_rotary", None) is not None:
                        b_enc, seqlen_enc, _ = encoder_hidden_states.shape
                        pos_ids_enc = torch.arange(seqlen_enc, device=encoder_hidden_states.device,
                                                   dtype=torch.long).unsqueeze(0).expand(b_enc, -1)
                        position_embeddings_cross = self.cross_rotary(encoder_hidden_states, pos_ids_enc)
                        if position_embeddings_cross is not None and not (
                                isinstance(position_embeddings_cross, tuple) and len(position_embeddings_cross) == 2):
                            if hasattr(self.cross_rotary, "precompute_cos_sin"):
                                try:
                                    self.cross_rotary.precompute_cos_sin(seqlen_enc,
                                                                         device=encoder_hidden_states.device)
                                    cos = getattr(self.cross_rotary, "_cached_cos", None)
                                    sin = getattr(self.cross_rotary, "_cached_sin", None)
                                    if cos is not None and sin is not None:
                                        position_embeddings_cross = (
                                            cos[:seqlen_enc].unsqueeze(0).expand(b_enc, -1, -1).to(
                                                dtype=encoder_hidden_states.dtype),
                                            sin[:seqlen_enc].unsqueeze(0).expand(b_enc, -1, -1).to(
                                                dtype=encoder_hidden_states.dtype),
                                        )
                                    else:
                                        position_embeddings_cross = None
                                except Exception:
                                    position_embeddings_cross = None
                            else:
                                position_embeddings_cross = None
                except Exception as e:
                    print("[Runner][WARN] rotary (cross) computation failed in decoder layer:", e)
                    position_embeddings_cross = None
                residual = hidden_states
                hd = self.norm2(hidden_states)
                cross_out, present_cross_kv, cross_attn_w = self.cross_attn(
                    hd,
                    key_value_states=encoder_hidden_states,
                    attn_mask=encoder_attention_mask,
                    rotary=getattr(self, "cross_rotary", None),
                    rel_bias=self.cross_rel_bias,
                    past_key_value=cross_past,
                    use_cache=self.use_cache,
                    is_cross=True,
                    position_embeddings=position_embeddings_cross,
                    cache_position=None,
                )
                hidden_states = residual + cross_out
            residual = hidden_states
            h2 = self.norm2(hidden_states)
            ff_out = self.ffn(h2)
            hidden_states = residual + ff_out
            present = (present_self_kv, present_cross_kv)
            attn = (self_attn_w, cross_attn_w)
            try:
                MagicWindow(None, "AutoDecoderLayer._block:exit",
                            outputs={"out_shape": getattr(hidden_states, "shape", None)})
            except Exception:
                pass
            return hidden_states, present, attn
        except Exception as e:
            try:
                MagicWindow(None, "AutoDecoderLayer._block:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, encoder_hidden_states: Optional[torch.Tensor] = None, encoder_attention_mask: Optional[torch.Tensor] = None, image_latents: Optional[torch.Tensor] = None, past_key_value: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None, cache_position: Optional[torch.LongTensor] = None):
        try:
            MagicWindow(None, "AutoDecoderLayer.forward:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            if self.activation_checkpoint and self.training:
                out, present, attn = torch.utils.checkpoint.checkpoint(
                    self._block,
                    hidden_states,
                    attention_mask if attention_mask is not None else torch.tensor([], device=hidden_states.device),
                    encoder_hidden_states if encoder_hidden_states is not None else torch.tensor([], device=hidden_states.device),
                    encoder_attention_mask if encoder_attention_mask is not None else torch.tensor([], device=hidden_states.device),
                    image_latents if image_latents is not None else torch.tensor([], device=hidden_states.device),
                    past_key_value if past_key_value is not None else torch.tensor([], device=hidden_states.device),
                    cache_position if cache_position is not None else torch.tensor([], dtype=torch.long, device=hidden_states.device),
                )
            else:
                out, present, attn = self._block(hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask, image_latents, past_key_value, cache_position)

            if self.return_dict:
                res = {"hidden_states": out, "present_key_value": present, "attentions": attn}
            else:
                res = (out, present, attn)
            try:
                MagicWindow(None, "AutoDecoderLayer.forward:exit", outputs={"result_summary": summarize(res)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "AutoDecoderLayer.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


class EncoderStack(nn.Module):
    def __init__(self, layer: AutoEncoderLayer, num_layers: int):
        try:
            MagicWindow(None, "EncoderStack.__init__:entry", inputs={"num_layers": num_layers})
        except Exception:
            pass
        try:
            super().__init__()
            self.layers = nn.ModuleList([layer] + [type(layer)(**{k: v for k, v in layer.__dict__.items() if False}) for _ in range(num_layers - 1)])
            try:
                MagicWindow(None, "EncoderStack.__init__:exit", outputs={"num_layers": num_layers})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "EncoderStack.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    @classmethod
    def from_layer_proto(cls, layer_proto: AutoEncoderLayer, num_layers: int):
        try:
            MagicWindow(None, "EncoderStack.from_layer_proto:entry", inputs={"num_layers": num_layers})
        except Exception:
            pass
        try:
            import copy
            layers = [copy.deepcopy(layer_proto) for _ in range(num_layers)]
            inst = cls.__new__(cls)
            super(EncoderStack, inst).__init__()
            inst.layers = nn.ModuleList(layers)
            try:
                MagicWindow(None, "EncoderStack.from_layer_proto:exit", outputs={"num_layers": num_layers})
            except Exception:
                pass
            return inst
        except Exception as e:
            try:
                MagicWindow(None, "EncoderStack.from_layer_proto:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, image_latents: Optional[torch.Tensor] = None, past_key_values: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None, return_dict: bool = False):
        try:
            MagicWindow(None, "EncoderStack.forward:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            all_hidden_states = [] if return_dict else None
            presents = []
            h = hidden_states
            for i, layer in enumerate(self.layers):
                past = None
                if past_key_values is not None:
                    past = past_key_values[i]
                h, present, attn = layer(h, attention_mask=attention_mask, image_latents=image_latents, past_key_value=past)
                presents.append(present)
                if return_dict:
                    all_hidden_states.append(h)
            if return_dict:
                res = {"last_hidden_state": h, "hidden_states": all_hidden_states, "presents": presents}
            else:
                res = (h, presents)
            try:
                MagicWindow(None, "EncoderStack.forward:exit", outputs={"last_shape": getattr(h, "shape", None)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "EncoderStack.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


class DecoderStack(nn.Module):
    def __init__(self, layer: AutoDecoderLayer, num_layers: int):
        try:
            MagicWindow(None, "DecoderStack.__init__:entry", inputs={"num_layers": num_layers})
        except Exception:
            pass
        try:
            super().__init__()
            import copy
            self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
            try:
                MagicWindow(None, "DecoderStack.__init__:exit", outputs={"num_layers": num_layers})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "DecoderStack.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        image_latents: Optional[torch.Tensor] = None,
        past_key_values: Optional[Union[List[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]], Any]] = None,
        cache_positions: Optional[Union[torch.LongTensor, List[Optional[torch.LongTensor]]]] = None,
        return_dict: bool = False,
    ):
        try:
            MagicWindow(None, "DecoderStack.forward:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            all_hidden_states = [] if return_dict else None
            presents = []
            h = hidden_states
            past_is_kvcache = (past_key_values is not None) and not isinstance(past_key_values, (list, tuple))
            for i, layer in enumerate(self.layers):
                past = None
                if past_key_values is not None:
                    if past_is_kvcache:
                        past = past_key_values
                    else:
                        past = past_key_values[i]
                layer_cache_pos = None
                if cache_positions is not None:
                    if isinstance(cache_positions, list):
                        layer_cache_pos = cache_positions[i]
                    else:
                        layer_cache_pos = cache_positions
                h, present, attn = layer(
                    h,
                    attention_mask=attention_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    image_latents=image_latents,
                    past_key_value=past,
                    cache_position=layer_cache_pos,
                )
                presents.append(present)
                if return_dict:
                    all_hidden_states.append(h)
            if return_dict:
                res = {"last_hidden_state": h, "hidden_states": all_hidden_states, "presents": presents}
            else:
                res = (h, presents)
            try:
                MagicWindow(None, "DecoderStack.forward:exit", outputs={"last_shape": getattr(h, "shape", None)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "DecoderStack.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    try:
        MagicWindow(None, "cosine_beta_schedule:entry", inputs={"timesteps": timesteps, "s": s})
    except Exception:
        pass
    try:
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        res = torch.clip(betas, 0.0001, 0.9999)
        try:
            MagicWindow(None, "cosine_beta_schedule:exit", outputs={"betas_shape": getattr(res, "shape", None)})
        except Exception:
            pass
        return res
    except Exception as e:
        try:
            MagicWindow(None, "cosine_beta_schedule:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, hidden: int = None):
        try:
            MagicWindow(None, "TimeEmbedding.__init__:entry", inputs={"dim": dim, "hidden": hidden})
        except Exception:
            pass
        try:
            super().__init__()
            self.dim = dim
            self.hidden = hidden or dim * 4
            self.mlp = nn.Sequential(
                nn.Linear(dim, self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, dim * 2),
            )
            try:
                MagicWindow(None, "TimeEmbedding.__init__:exit", outputs={"dim": dim})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "TimeEmbedding.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "TimeEmbedding.forward:entry", inputs={"t_shape": getattr(t, "shape", None)})
        except Exception:
            pass
        try:
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=t.device) / float(half)
            )
            args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
            emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
            if emb.shape[-1] != self.dim:
                if emb.shape[-1] < self.dim:
                    emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
                else:
                    emb = emb[:, : self.dim]
            out = self.mlp(emb)
            try:
                MagicWindow(None, "TimeEmbedding.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "TimeEmbedding.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        try:
            MagicWindow(None, "PositionalEmbedding.__init__:entry", inputs={"d_model": d_model, "max_len": max_len})
        except Exception:
            pass
        try:
            super().__init__()
            self.d_model = d_model
            self.max_len = max_len
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0)  # (1, max_len, d_model)
            self.register_buffer("pe", pe)
            self.learned = nn.Parameter(torch.zeros(1, max_len, d_model))
            try:
                MagicWindow(None, "PositionalEmbedding.__init__:exit", outputs={"max_len": self.max_len})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "PositionalEmbedding.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "PositionalEmbedding.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            seq_len = x.size(1)
            if seq_len <= self.max_len:
                pos = self.pe[:, :seq_len, :] + self.learned[:, :seq_len, :]
                out = x + pos
            else:
                learned = F.interpolate(
                    self.learned.permute(0, 2, 1), size=seq_len, mode="linear", align_corners=False
                ).permute(0, 2, 1)
                pe = F.interpolate(self.pe.permute(0, 2, 1), size=seq_len, mode="linear", align_corners=False).permute(0, 2, 1)
                pos = pe + learned
                out = x + pos
            try:
                MagicWindow(None, "PositionalEmbedding.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "PositionalEmbedding.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int, cond_dim: int):
        try:
            MagicWindow(None, "AdaLayerNorm.__init__:entry", inputs={"dim": dim, "cond_dim": cond_dim})
        except Exception:
            pass
        try:
            super().__init__()
            self.dim = dim
            self.layer_norm = nn.LayerNorm(dim, elementwise_affine=False)
            self.to_scale_shift = nn.Linear(cond_dim, dim * 2)
            try:
                MagicWindow(None, "AdaLayerNorm.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "AdaLayerNorm.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        try:
            MagicWindow(None, "AdaLayerNorm.forward:entry", inputs={"x_shape": getattr(x, "shape", None), "has_cond": cond is not None})
        except Exception:
            pass
        try:
            h = self.layer_norm(x)
            if cond is None:
                try:
                    MagicWindow(None, "AdaLayerNorm.forward:exit", outputs={"out_shape": getattr(h, "shape", None)})
                except Exception:
                    pass
                return h
            scale_shift = self.to_scale_shift(cond)
            scale, shift = scale_shift.chunk(2, dim=-1)
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
            out = h * (1 + scale) + shift
            try:
                MagicWindow(None, "AdaLayerNorm.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "AdaLayerNorm.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class GLUFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_mult: int = 4, dropout: float = 0.0):
        try:
            MagicWindow(None, "GLUFeedForward.__init__:entry", inputs={"dim": dim, "hidden_mult": hidden_mult})
        except Exception:
            pass
        try:
            super().__init__()
            hidden = dim * hidden_mult
            self.fc = nn.Linear(dim, hidden * 2)
            self.proj = nn.Linear(hidden, dim)
            self.dropout = nn.Dropout(dropout)
            try:
                MagicWindow(None, "GLUFeedForward.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "GLUFeedForward.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "GLUFeedForward.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            x_in = self.fc(x)
            a, b = x_in.chunk(2, dim=-1)
            out = self.proj(F.silu(a) * b.sigmoid())
            try:
                MagicWindow(None, "GLUFeedForward.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "GLUFeedForward.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class AttentionFactory:
    def __init__(self, dim: int, num_heads: int, causal: bool = False):
        try:
            MagicWindow(None, "AttentionFactory.__init__:entry", inputs={"dim": dim, "num_heads": num_heads, "causal": causal})
        except Exception:
            pass
        try:
            self.dim = dim
            self.num_heads = num_heads
            self.causal = causal

            self.use_scaled_dot = hasattr(F, "scaled_dot_product_attention")

            try:
                from performer_pytorch import SelfAttention as PerformerSelfAttention
                self.performer_attn = PerformerSelfAttention(dim, heads=num_heads, causal=causal)
            except Exception:
                self.performer_attn = None

            try:
                import flash_attn
                self.flash_attn = True
            except Exception:
                self.flash_attn = False

            self.fallback_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

            try:
                MagicWindow(None, "AttentionFactory.__init__:exit", outputs={"use_scaled_dot": self.use_scaled_dot, "has_performer": self.performer_attn is not None, "flash_attn": self.flash_attn})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "AttentionFactory.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        try:
            MagicWindow(None, "AttentionFactory.__call__:entry", inputs={"q_shape": getattr(q, "shape", None), "k_shape": getattr(k, "shape", None), "v_shape": getattr(v, "shape", None)})
        except Exception:
            pass
        try:
            if self.use_scaled_dot:
                try:
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=self.causal)
                    try:
                        MagicWindow(None, "AttentionFactory.__call__:exit", outputs={"out_shape": getattr(out, "shape", None)})
                    except Exception:
                        pass
                    return out, None
                except Exception:
                    pass
            if self.performer_attn is not None:
                try:
                    out = self.performer_attn(q)
                    try:
                        MagicWindow(None, "AttentionFactory.__call__:exit", outputs={"out_shape": getattr(out, "shape", None)})
                    except Exception:
                        pass
                    return out, None
                except Exception:
                    pass
            if self.flash_attn:
                try:
                    import flash_attn.flash_attn_interface as fa  # type: ignore
                    qkv = torch.stack([q, k, v], dim=2)
                    out = fa.flash_attn_func(qkv)
                    try:
                        MagicWindow(None, "AttentionFactory.__call__:exit", outputs={"out_shape": getattr(out, "shape", None)})
                    except Exception:
                        pass
                    return out, None
                except Exception:
                    self.flash_attn = False
            out, attn = self.fallback_attn(q, k, v, key_padding_mask=key_padding_mask)
            try:
                MagicWindow(None, "AttentionFactory.__call__:exit", outputs={"out_shape": getattr(out, "shape", None), "attn_shape": getattr(attn, "shape", None)})
            except Exception:
                pass
            return out, attn
        except Exception as e:
            try:
                MagicWindow(None, "AttentionFactory.__call__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, causal: bool = False):
        try:
            MagicWindow(None, "CrossAttention.__init__:entry", inputs={"dim": dim, "num_heads": num_heads, "causal": causal})
        except Exception:
            pass
        try:
            super().__init__()
            self.dim = dim
            self.num_heads = num_heads
            self.causal = causal
            self.to_q = nn.Linear(dim, dim)
            self.to_k = nn.Linear(dim, dim)
            self.to_v = nn.Linear(dim, dim)
            self.factory = AttentionFactory(dim, num_heads, causal=causal)
            try:
                MagicWindow(None, "CrossAttention.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "CrossAttention.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, q: torch.Tensor, context: Optional[torch.Tensor], mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        try:
            MagicWindow(None, "CrossAttention.forward:entry", inputs={"q_shape": getattr(q, "shape", None), "context_shape": getattr(context, "shape", None)})
        except Exception:
            pass
        try:
            if context is None:
                try:
                    MagicWindow(None, "CrossAttention.forward:exit", outputs={"out_shape": getattr(q, "shape", None)})
                except Exception:
                    pass
                return q
            q_proj = self.to_q(q)
            k_proj = self.to_k(context)
            v_proj = self.to_v(context)
            out, _ = self.factory(q_proj, k_proj, v_proj, key_padding_mask=mask)
            try:
                MagicWindow(None, "CrossAttention.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "CrossAttention.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class DifformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, cond_dim: int, dropout: float = 0.0, use_cross_attn: bool = True):
        try:
            MagicWindow(None, "DifformerBlock.__init__:entry", inputs={"dim": dim, "num_heads": num_heads})
        except Exception:
            pass
        try:
            super().__init__()
            self.dim = dim
            self.self_attn_proj_q = nn.Linear(dim, dim)
            self.self_attn_proj_k = nn.Linear(dim, dim)
            self.self_attn_proj_v = nn.Linear(dim, dim)
            self.self_factory = AttentionFactory(dim, num_heads, causal=False)
            self.cross_attn = CrossAttention(dim, num_heads) if use_cross_attn else None
            self.ada_ln1 = AdaLayerNorm(dim, cond_dim)
            self.ada_ln2 = AdaLayerNorm(dim, cond_dim)
            self.ff = GLUFeedForward(dim)
            self.dropout = nn.Dropout(dropout)
            try:
                MagicWindow(None, "DifformerBlock.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "DifformerBlock.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor], context: Optional[torch.Tensor] = None, context_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        try:
            MagicWindow(None, "DifformerBlock.forward:entry", inputs={"x_shape": getattr(x, "shape", None), "has_context": context is not None})
        except Exception:
            pass
        try:
            h = self.ada_ln1.forward(x, cond)
            q = self.self_attn_proj_q(h)
            k = self.self_attn_proj_k(h)
            v = self.self_attn_proj_v(h)
            attn_out, _ = self.self_factory(q, k, v)
            x = x + self.dropout(attn_out)
            if self.cross_attn is not None and context is not None:
                h2 = self.ada_ln2.forward(x, cond)
                cross = self.cross_attn.forward(h2, context, mask=context_mask)
                x = x + self.dropout(cross)
            h3 = self.ada_ln2.forward(x, cond)
            ff = self.ff.forward(h3)
            x = x + self.dropout(ff)
            try:
                MagicWindow(None, "DifformerBlock.forward:exit", outputs={"out_shape": getattr(x, "shape", None)})
            except Exception:
                pass
            return x
        except Exception as e:
            try:
                MagicWindow(None, "DifformerBlock.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class SimpleVAEEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int):
        try:
            MagicWindow(None, "SimpleVAEEncoder.__init__:entry", inputs={"in_dim": in_dim, "latent_dim": latent_dim})
        except Exception:
            pass
        try:
            super().__init__()
            self.to_latent = nn.Linear(in_dim, latent_dim * 2)
            try:
                MagicWindow(None, "SimpleVAEEncoder.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "SimpleVAEEncoder.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            MagicWindow(None, "SimpleVAEEncoder.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            h = self.to_latent(x)
            m, lv = h.chunk(2, dim=-1)
            try:
                MagicWindow(None, "SimpleVAEEncoder.forward:exit", outputs={"m_shape": getattr(m, "shape", None), "lv_shape": getattr(lv, "shape", None)})
            except Exception:
                pass
            return m, lv
        except Exception as e:
            try:
                MagicWindow(None, "SimpleVAEEncoder.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class SimpleVAEDecoder(nn.Module):
    def __init__(self, latent_dim: int, out_dim: int):
        try:
            MagicWindow(None, "SimpleVAEDecoder.__init__:entry", inputs={"latent_dim": latent_dim, "out_dim": out_dim})
        except Exception:
            pass
        try:
            super().__init__()
            self.to_out = nn.Linear(latent_dim, out_dim)
            try:
                MagicWindow(None, "SimpleVAEDecoder.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "SimpleVAEDecoder.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "SimpleVAEDecoder.forward:entry", inputs={"z_shape": getattr(z, "shape", None)})
        except Exception:
            pass
        try:
            out = self.to_out(z)
            try:
                MagicWindow(None, "SimpleVAEDecoder.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "SimpleVAEDecoder.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class MagicDifformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        seq_len: int = 128,
        depth: int = 8,
        num_heads: int = 8,
        timesteps: int = 1000,
        device: str = "cpu",
        use_cross_attn: bool = True,
        use_vae: bool = False,
        latent_dim: int = 128,
    ):
        try:
            MagicWindow(None, "MagicDifformer.__init__:entry", inputs={"input_dim": input_dim, "seq_len": seq_len})
        except Exception:
            pass
        try:
            super().__init__()
            self.device = torch.device(device)
            self.input_dim = input_dim
            self.seq_len = seq_len
            self.depth = depth
            self.num_heads = num_heads
            self.timesteps = timesteps
            self.use_vae = use_vae
            self.input_proj = nn.Linear(input_dim, input_dim)
            self.pos_emb = PositionalEmbedding(input_dim, max_len=max(2048, seq_len))
            self.time_emb = TimeEmbedding(dim=input_dim // 2)
            cond_dim = (input_dim // 2) * 2
            blocks = []
            for _ in range(depth):
                blocks.append(DifformerBlock(dim=input_dim, num_heads=num_heads, cond_dim=cond_dim, use_cross_attn=use_cross_attn))
            self.blocks = nn.ModuleList(blocks)
            self.to_noise = nn.Linear(input_dim, input_dim)
            if use_vae:
                self.vae_enc = SimpleVAEEncoder(input_dim, latent_dim)
                self.vae_dec = SimpleVAEDecoder(latent_dim, input_dim)
            else:
                self.vae_enc = None
                self.vae_dec = None
            betas = cosine_beta_schedule(timesteps)
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)
            alphas_cumprod_prev = torch.cat([torch.tensor([1.0], dtype=alphas_cumprod.dtype), alphas_cumprod[:-1]])
            self.register_buffer("betas", betas)
            self.register_buffer("alphas", alphas)
            self.register_buffer("alphas_cumprod", alphas_cumprod)
            self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
            self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
            self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - alphas_cumprod))
            self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
            posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
            self.register_buffer("posterior_variance", posterior_variance)
            self.to(self.device)
            try:
                MagicWindow(None, "MagicDifformer.__init__:exit", outputs={"device": str(self.device)})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: Optional[torch.Tensor] = None, context_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        try:
            MagicWindow(None, "MagicDifformer.forward:entry", inputs={"x_shape": getattr(x, "shape", None), "t_shape": getattr(t, "shape", None), "has_context": context is not None})
        except Exception:
            pass
        try:
            h = self.input_proj(x)
            h = self.pos_emb.forward(h)

            t_emb = self.time_emb.forward(t)

            for block in self.blocks:
                h = block(h, cond=t_emb, context=context, context_mask=context_mask)

            noise_pred = self.to_noise(h)
            out = {"trans_out": noise_pred}
            try:
                MagicWindow(None, "MagicDifformer.forward:exit", outputs={"out_shape": getattr(noise_pred, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        try:
            MagicWindow(None, "MagicDifformer.q_sample:entry", inputs={"x_start_shape": getattr(x_start, "shape", None), "t_shape": getattr(t, "shape", None)})
        except Exception:
            pass
        try:
            if noise is None:
                noise = torch.randn_like(x_start)
            sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
            sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
            res = sqrt_alpha * x_start + sqrt_one_minus * noise
            try:
                MagicWindow(None, "MagicDifformer.q_sample:exit", outputs={"out_shape": getattr(res, "shape", None)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.q_sample:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def p_mean_variance(self, x: torch.Tensor, t: torch.Tensor, context: Optional[torch.Tensor] = None, guidance_scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            MagicWindow(None, "MagicDifformer.p_mean_variance:entry", inputs={"x_shape": getattr(x, "shape", None), "t_shape": getattr(t, "shape", None)})
        except Exception:
            pass
        try:
            noise_pred = self.forward(x, t, context=context)["trans_out"]
            betas_t = self.betas[t].view(-1, 1, 1)
            sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
            sqrt_recip_alpha_t = self.sqrt_recip_alphas[t].view(-1, 1, 1)

            x0_pred = (x - sqrt_one_minus_alpha_t * noise_pred) / sqrt_recip_alpha_t

            posterior_mean = (
                betas_t * x0_pred + (1 - betas_t) * x
            ) / (1 - betas_t + 1e-8)

            posterior_variance_t = self.posterior_variance[t].view(-1, 1, 1)

            try:
                MagicWindow(None, "MagicDifformer.p_mean_variance:exit", outputs={"mean_shape": getattr(posterior_mean, "shape", None)})
            except Exception:
                pass
            return posterior_mean, posterior_variance_t
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.p_mean_variance:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def p_sample(self, x: torch.Tensor, t: torch.Tensor, context: Optional[torch.Tensor] = None, guidance_scale: float = 1.0) -> torch.Tensor:
        try:
            MagicWindow(None, "MagicDifformer.p_sample:entry", inputs={"x_shape": getattr(x, "shape", None), "t_shape": getattr(t, "shape", None)})
        except Exception:
            pass
        try:
            mean, var = self.p_mean_variance(x, t, context=context, guidance_scale=guidance_scale)
            nonzero_mask = (t > 0).float().view(-1, 1, 1)
            noise = torch.randn_like(x)
            res = mean + nonzero_mask * torch.sqrt(var) * noise
            try:
                MagicWindow(None, "MagicDifformer.p_sample:exit", outputs={"out_shape": getattr(res, "shape", None)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.p_sample:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def sample_parallel(self, batch_size: int, seq_len: int, device: Optional[torch.device] = None, guidance: float = 1.0, ras: bool = False, ras_ratio: float = 0.5) -> torch.Tensor:
        try:
            MagicWindow(None, "MagicDifformer.sample_parallel:entry", inputs={"batch_size": batch_size, "seq_len": seq_len, "ras": ras})
        except Exception:
            pass
        try:
            device = device or self.device
            x = torch.randn(batch_size, seq_len, self.input_dim, device=device)
            for i in reversed(range(self.timesteps)):
                t = torch.full((batch_size,), i, device=device, dtype=torch.long)
                if ras and i < self.timesteps - 1:
                    with torch.no_grad():
                        noise_pred = self.forward(x, t)["trans_out"]
                        focus = noise_pred.pow(2).mean(dim=-1)
                        k = max(1, int(seq_len * ras_ratio))
                        topk = torch.topk(focus, k=k, dim=-1).indices
                        mask = torch.zeros_like(focus, dtype=torch.bool)
                        batch_idx = torch.arange(batch_size, device=device).unsqueeze(-1)
                        mask[batch_idx, topk] = True
                    x_prev = self.p_sample(x, t)
                    mask = mask.unsqueeze(-1)
                    x = torch.where(mask, x_prev, x)
                else:
                    x = self.p_sample(x, t)
            try:
                MagicWindow(None, "MagicDifformer.sample_parallel:exit", outputs={"out_shape": getattr(x, "shape", None)})
            except Exception:
                pass
            return x
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.sample_parallel:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def sample_blockwise(self, batch_size: int, total_len: int, block_size: int = 32, device: Optional[torch.device] = None, guidance: float = 1.0, inner_steps: int = 50) -> torch.Tensor:
        try:
            MagicWindow(None, "MagicDifformer.sample_blockwise:entry", inputs={"batch_size": batch_size, "total_len": total_len, "block_size": block_size})
        except Exception:
            pass
        try:
            device = device or self.device
            out = torch.zeros(batch_size, total_len, self.input_dim, device=device)
            for start in range(0, total_len, block_size):
                end = min(start + block_size, total_len)
                cur_len = end - start
                x_block = torch.randn(batch_size, cur_len, self.input_dim, device=device)
                context = out[:, :start, :].detach() if start > 0 else None
                timesteps_to_run = torch.linspace(self.timesteps - 1, 0, steps=inner_steps, dtype=torch.long, device=device)
                for ti in timesteps_to_run:
                    t = torch.full((batch_size,), int(ti.item()), device=device, dtype=torch.long)
                    x_block = self.p_sample(x_block, t, context=context)
                out[:, start:end, :] = x_block
            try:
                MagicWindow(None, "MagicDifformer.sample_blockwise:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.sample_blockwise:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def sample(self, *args, mode: str = "parallel", **kwargs) -> torch.Tensor:
        try:
            MagicWindow(None, "MagicDifformer.sample:entry", inputs={"mode": mode})
        except Exception:
            pass
        try:
            if mode == "parallel":
                res = self.sample_parallel(*args, **kwargs)
            elif mode == "blockwise":
                res = self.sample_blockwise(*args, **kwargs)
            else:
                raise ValueError(f"Unknown sampling mode: {mode}")
            try:
                MagicWindow(None, "MagicDifformer.sample:exit", outputs={"out_shape": getattr(res, "shape", None)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.sample:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def loss(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        try:
            MagicWindow(None, "MagicDifformer.loss:entry", inputs={"x_start_shape": getattr(x_start, "shape", None), "t_shape": getattr(t, "shape", None)})
        except Exception:
            pass
        try:
            if noise is None:
                noise = torch.randn_like(x_start)
            x_noisy = self.q_sample(x_start, t, noise=noise)
            noise_pred = self.forward(x_noisy, t)["trans_out"]
            res = F.mse_loss(noise_pred, noise)
            try:
                MagicWindow(None, "MagicDifformer.loss:exit", outputs={"loss_value": float(res.detach().cpu().item()) if res.numel() == 1 else None})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MagicDifformer.loss:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

def make_magic_difformer(init_args: Dict[str, Any]) -> Callable:
    try:
        MagicWindow(None, "make_magic_difformer:entry", inputs={"init_args": summarize(init_args)})
    except Exception:
        pass
    try:
        input_dim = init_args.get("input_dim", 512)
        seq_len = init_args.get("seq_len", 128)
        depth = init_args.get("depth", 8)
        num_heads = init_args.get("num_heads", 8)
        timesteps = init_args.get("timesteps", 1000)
        device = init_args.get("device", "cpu")
        use_cross_attn = init_args.get("use_cross_attn", True)
        use_vae = init_args.get("use_vae", False)
        latent_dim = init_args.get("latent_dim", 128)
        model = MagicDifformer(
            input_dim=input_dim,
            seq_len=seq_len,
            depth=depth,
            num_heads=num_heads,
            timesteps=timesteps,
            device=device,
            use_cross_attn=use_cross_attn,
            use_vae=use_vae,
            latent_dim=latent_dim,
        )
        def fn(x: torch.Tensor = None, t: torch.Tensor = None, context: torch.Tensor = None, mode: str = "forward"):
            try:
                MagicWindow(None, "make_magic_difformer.fn:entry", inputs={"mode": mode, "x_repr": getattr(x, "shape", x), "t_repr": getattr(t, "shape", t)})
            except Exception:
                pass
            if mode == "forward":
                if x is None or t is None:
                    raise ValueError("x and t are required for forward mode")
                return model.forward(x.to(model.device), t.to(model.device), context=context)
            elif mode == "sample":
                batch_size = x
                total_len = t if t is not None else model.seq_len
                return model.sample(batch_size, total_len, mode="parallel")
            else:
                raise ValueError("Unknown mode")
        fn.model = model
        try:
            MagicWindow(None, "make_magic_difformer:exit", outputs={"model_summary": summarize({"input_dim": input_dim, "seq_len": seq_len})})
        except Exception:
            pass
        return fn
    except Exception as e:
        try:
            MagicWindow(None, "make_magic_difformer:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

class MagicTransformer(nn.Module):
    def __init__(
        self,
        encoder_proto: Optional[Any] = None,
        decoder_proto: Optional[Any] = None,
        num_encoder_layers: Optional[int] = None,
        num_decoder_layers: Optional[int] = None,
        encoder_stack: Optional[Any] = None,
        decoder_stack: Optional[Any] = None,
        *,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2048,
        rotary: Optional[nn.Module] = None,
        cross_rotary: Optional[nn.Module] = None,
        difformer: Optional[nn.Module] = None,
        default_difformer_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self._device = torch.device(device) if device is not None else None
        num_encoder_layers = 12 if num_encoder_layers is None else num_encoder_layers
        num_decoder_layers = 12 if num_decoder_layers is None else num_decoder_layers
        if encoder_stack is not None:
            self.encoder = encoder_stack
        elif encoder_proto is not None and num_encoder_layers > 0:
            self.encoder = EncoderStack.from_layer_proto(encoder_proto, num_encoder_layers)
        else:
            proto_enc = AutoEncoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff)
            self.encoder = EncoderStack.from_layer_proto(proto_enc, num_encoder_layers)
        if decoder_stack is not None:
            self.decoder = decoder_stack
        elif decoder_proto is not None and num_decoder_layers > 0:
            import copy
            self.decoder = DecoderStack(copy.deepcopy(decoder_proto), num_decoder_layers)
        else:
            proto_dec = AutoDecoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff)
            self.decoder = DecoderStack(proto_dec, num_decoder_layers)
        self._provided_rotary = rotary
        self._provided_cross_rotary = cross_rotary
        if rotary is not None:
            self.set_rotary(rotary, cross_rotary=cross_rotary)
        self.difformers: nn.ModuleDict = nn.ModuleDict()
        if difformer is not None:
            self.set_named_difformer("main", difformer)
        else:
            proto_for_dif = encoder_proto or decoder_proto
            df_kwargs = dict(default_difformer_kwargs or {})
            df_kwargs.setdefault("depth", 12)
            created = self._try_create_default_difformer(proto_for_dif, **df_kwargs)
            if created is not None:
                self.set_named_difformer("main", created)
    def set_rotary(self, rotary: Optional[nn.Module], cross_rotary: Optional[nn.Module] = None):
        try:
            MagicWindow(None, "MagicTransformer.set_rotary:entry", inputs={"has_rotary": rotary is not None, "has_cross_rotary": cross_rotary is not None})
        except Exception:
            pass
        try:
            self._provided_rotary = rotary
            self._provided_cross_rotary = cross_rotary
            try:
                for layer in getattr(self.encoder, "layers", []):
                    layer.rotary = rotary
            except Exception:
                pass
            try:
                for layer in getattr(self.decoder, "layers", []):
                    layer.rotary = rotary
                    if cross_rotary is not None:
                        layer.cross_rotary = cross_rotary
            except Exception:
                pass
            try:
                MagicWindow(None, "MagicTransformer.set_rotary:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.set_rotary:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def set_named_difformer(self, name: str, dif_module: nn.Module, replace: bool = True):
        try:
            MagicWindow(None, "MagicTransformer.set_named_difformer:entry", inputs={"name": name, "replace": replace})
        except Exception:
            pass
        try:
            if not isinstance(name, str):
                raise ValueError("difformer name must be a string")
            if (name in self.difformers) and (not replace):
                try:
                    MagicWindow(None, "MagicTransformer.set_named_difformer:exit_noop", outputs={})
                except Exception:
                    pass
                return
            self.difformers[name] = dif_module
            try:
                MagicWindow(None, "MagicTransformer.set_named_difformer:exit", outputs={"registered": name})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.set_named_difformer:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def get_named_difformer(self, name: str = "main") -> Optional[nn.Module]:
        try:
            MagicWindow(None, "MagicTransformer.get_named_difformer:entry", inputs={"name": name})
        except Exception:
            pass
        try:
            mod = self.difformers[name] if name in self.difformers else None
            try:
                MagicWindow(None, "MagicTransformer.get_named_difformer:exit", outputs={"found": mod is not None})
            except Exception:
                pass
            return mod
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.get_named_difformer:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def clone_named_difformer(self, src_name: str = "main", dst_name: str = None) -> Optional[nn.Module]:
        try:
            MagicWindow(None, "MagicTransformer.clone_named_difformer:entry", inputs={"src": src_name, "dst": dst_name})
        except Exception:
            pass
        try:
            if dst_name is None:
                raise ValueError("dst_name required")
            src = self.get_named_difformer(src_name)
            if src is None:
                try:
                    MagicWindow(None, "MagicTransformer.clone_named_difformer:exit_none", outputs={})
                except Exception:
                    pass
                return None
            cloned = copy.deepcopy(src)
            self.set_named_difformer(dst_name, cloned, replace=True)
            try:
                MagicWindow(None, "MagicTransformer.clone_named_difformer:exit", outputs={"dst": dst_name})
            except Exception:
                pass
            return cloned
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.clone_named_difformer:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def _try_create_default_difformer(self, proto: Optional[Any], **kwargs) -> Optional[nn.Module]:
        try:
            MagicWindow(None, "MagicTransformer._try_create_default_difformer:entry", inputs={"proto_repr": summarize(proto), "kwargs": summarize(kwargs)})
        except Exception:
            pass
        try:
            input_dim = int(getattr(proto, "d_model", None) or getattr(proto, "hidden_size", None) or kwargs.get("input_dim", 512))
            seq_len = int(getattr(proto, "seq_len", None) or kwargs.get("seq_len", 128))
            depth = int(kwargs.get("depth", 2))
            num_heads = int(getattr(proto, "n_heads", None) or kwargs.get("num_heads", 8))
            device = self._device or kwargs.get("device", "cpu")
            df = MagicDifformer(input_dim=input_dim, seq_len=seq_len, depth=depth, num_heads=num_heads, device=str(device), use_cross_attn=True)
            try:
                MagicWindow(None, "MagicTransformer._try_create_default_difformer:exit", outputs={"created": True})
            except Exception:
                pass
            return df
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer._try_create_default_difformer:error", extra={"exception": str(e)})
            except Exception:
                pass
            return None
    def run_encoder(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, image_latents: Optional[torch.Tensor] = None, return_dict: bool = True):
        try:
            MagicWindow(None, "MagicTransformer.run_encoder:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None)})
        except Exception:
            pass
        try:
            out = self.encoder(hidden_states, attention_mask=attention_mask, image_latents=image_latents, return_dict=return_dict)
            try:
                MagicWindow(None, "MagicTransformer.run_encoder:exit", outputs={"out_keys": list(out.keys()) if isinstance(out, dict) else None})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.run_encoder:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def run_decoder(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Any] = None,
        cache_positions: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ):
        try:
            MagicWindow(None, "MagicTransformer.run_decoder:entry", inputs={"hidden_shape": getattr(hidden_states, "shape", None), "has_past": past_key_values is not None})
        except Exception:
            pass
        try:
            out = self.decoder.forward(
                hidden_states,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                image_latents=None,
                past_key_values=past_key_values,
                cache_positions=cache_positions,
                return_dict=return_dict,
            )
            try:
                MagicWindow(None, "MagicTransformer.run_decoder:exit", outputs={"out_keys": list(out.keys()) if isinstance(out, dict) else None})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.run_decoder:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def apply_difformer(self, name: str, x: torch.Tensor, t: Optional[torch.Tensor] = None, context: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        try:
            MagicWindow(None, "MagicTransformer.apply_difformer:entry", inputs={"name": name, "x_shape": getattr(x, "shape", None), "has_t": t is not None})
        except Exception:
            pass
        try:
            dif = self.get_named_difformer(name)
            if dif is None:
                try:
                    MagicWindow(None, "MagicTransformer.apply_difformer:exit_missing", outputs={})
                except Exception:
                    pass
                return x
            try:
                if t is not None:
                    out = dif(x, t, context=context, **kwargs) if callable(dif) else dif.forward(x, t, context=context, **kwargs)
                else:
                    out = dif(x, context=context, **kwargs) if callable(dif) else dif.forward(x, context=context, **kwargs)
                if isinstance(out, dict):
                    res = out.get("trans_out", out.get("output", out))
                else:
                    res = out
                try:
                    MagicWindow(None, "MagicTransformer.apply_difformer:exit", outputs={"out_shape": getattr(res, "shape", None)})
                except Exception:
                    pass
                return res
            except Exception:
                try:
                    out = dif(x)
                    if isinstance(out, dict):
                        res = out.get("trans_out", out.get("output", out))
                    else:
                        res = out
                    try:
                        MagicWindow(None, "MagicTransformer.apply_difformer:exit_fallback", outputs={"out_shape": getattr(res, "shape", None)})
                    except Exception:
                        pass
                    return res
                except Exception as e2:
                    try:
                        MagicWindow(None, "MagicTransformer.apply_difformer:error", extra={"exception": str(e2)})
                    except Exception:
                        pass
                    return x
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.apply_difformer:outer_error", extra={"exception": str(e)})
            except Exception:
                pass
            return x
    def generate_with_kvcache(
        self,
        encoder_inputs: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        decoder_prefix: Optional[torch.Tensor] = None,
        max_new_tokens: int = 64,
        start_token_id: Optional[int] = None,
        tokenizer=None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        return_text: bool = True,
        difformer_name: str = "main",
        kvcache_class: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Optional[List[str]]]:
        try:
            MagicWindow(None, "MagicTransformer.generate_with_kvcache:entry", inputs={"encoder_shape": getattr(encoder_inputs, "shape", None), "max_new_tokens": max_new_tokens})
        except Exception:
            pass
        try:
            device = encoder_inputs.device
            B = encoder_inputs.size(0)
            enc_inp = encoder_inputs
            enc_out = self.run_encoder(enc_inp, attention_mask=encoder_attention_mask, return_dict=True)
            enc_h = enc_out["last_hidden_state"]
            t_dummy = torch.zeros(enc_h.shape[0], dtype=torch.long, device=device)
            enc_h = self.apply_difformer(difformer_name, enc_h, t=t_dummy, context=None)
            embed_module = getattr(self.encoder, "embed_tokens", None) or getattr(self.decoder, "embed_tokens", None)
            if decoder_prefix is None:
                if start_token_id is None:
                    start_token_id = 0
                decoder_prefix = torch.full((B, 1), start_token_id, dtype=torch.long, device=device)
            prefix_token_ids = None
            if decoder_prefix is not None and decoder_prefix.dtype in (torch.long, torch.int64, torch.int32):
                if embed_module is not None:
                    prefix_emb = embed_module(decoder_prefix)
                    prefix_token_ids = decoder_prefix
                else:
                    raise RuntimeError("No embed module available to convert token ids to embeddings")
            else:
                prefix_emb = decoder_prefix.to(device)
            prefix_len = prefix_emb.shape[1]
            max_cache_len = prefix_len + max_new_tokens
            kvcache_cls = kvcache_class or KVCache
            kvcache = None
            if kvcache_cls is not None:
                try:
                    kvcache = kvcache_cls()
                    for layer_idx, layer in enumerate(getattr(self.decoder, "layers", [])):
                        attn = getattr(layer, "attn", None)
                        if attn is None:
                            continue
                        kv_heads = getattr(attn, "num_key_value_heads", getattr(attn, "num_key_value_groups", getattr(attn, "num_heads", 1)))
                        head_dim = getattr(attn, "head_dim", getattr(attn, "qk_head_dim", getattr(attn, "v_head_dim", None)))
                        if hasattr(kvcache, "enable_prealloc_for_layer") and head_dim is not None:
                            try:
                                kvcache.enable_prealloc_for_layer(layer_idx, batch=B, heads=kv_heads, head_dim=head_dim, max_len=max_cache_len, device=device, dtype=prefix_emb.dtype)
                            except Exception:
                                pass
                except Exception:
                    kvcache = None
            prefix_positions = torch.arange(0, prefix_len, device=device, dtype=torch.long).unsqueeze(0).expand(B, prefix_len)
            dec_out = self.run_decoder(prefix_emb, attention_mask=None, encoder_hidden_states=enc_h, encoder_attention_mask=encoder_attention_mask, past_key_values=kvcache, cache_positions=prefix_positions, return_dict=True)
            last_hidden = dec_out["last_hidden_state"][:, -1:, :]
            if prefix_token_ids is not None:
                generated_ids = prefix_token_ids.clone()
            else:
                sid = start_token_id if start_token_id is not None else 0
                generated_ids = torch.full((B, prefix_len), sid, dtype=torch.long, device=device)
            def embed_token_ids(ids):
                if embed_module is None:
                    raise RuntimeError("embed module needed for token-based generation")
                return embed_module(ids)
            for step in range(max_new_tokens):
                if prefix_token_ids is not None:
                    last_token_ids = generated_ids[:, -1:].to(device)
                    last_emb = embed_token_ids(last_token_ids)
                else:
                    last_emb = last_hidden
                next_pos = prefix_len + step
                next_pos_tensor = torch.full((B, 1), next_pos, dtype=torch.long, device=device)
                dec_single = self.run_decoder(last_emb, attention_mask=None, encoder_hidden_states=enc_h, encoder_attention_mask=encoder_attention_mask, past_key_values=kvcache, cache_positions=next_pos_tensor, return_dict=True)
                last_hidden = dec_single["last_hidden_state"][:, -1:, :]
                lm_head = getattr(self, "lm_head", None)
                if lm_head is not None:
                    logits = lm_head(last_hidden)
                else:
                    logits = torch.zeros(last_hidden.size(0), 1, 1, device=device)
                probs = F.softmax(logits.squeeze(1) / max(temperature, 1e-8), dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                generated_ids = torch.cat([generated_ids, next_token], dim=1)
            if return_text and tokenizer is not None:
                texts = [tokenizer.decode(g, skip_special_tokens=True) for g in generated_ids]
                try:
                    MagicWindow(None, "MagicTransformer.generate_with_kvcache:exit", outputs={"generated_shape": getattr(generated_ids, "shape", None)})
                except Exception:
                    pass
                return generated_ids, texts
            try:
                MagicWindow(None, "MagicTransformer.generate_with_kvcache:exit", outputs={"generated_shape": getattr(generated_ids, "shape", None)})
            except Exception:
                pass
            return generated_ids, None
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.generate_with_kvcache:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def get_difformer_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        try:
            MagicWindow(None, "MagicTransformer.get_difformer_parameter_groups:entry", inputs={})
        except Exception:
            pass
        try:
            groups: Dict[str, List[nn.Parameter]] = {}
            typed_map = cast(Dict[str, nn.Module], self.difformers)
            for name, module in typed_map.items():
                groups[name] = list(module.parameters())
            try:
                MagicWindow(None, "MagicTransformer.get_difformer_parameter_groups:exit",
                            outputs={"num_groups": len(groups)})
            except Exception:
                pass
            return groups
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.get_difformer_parameter_groups:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def get_named_difformer_params(self, name: str) -> List[nn.Parameter]:
        try:
            MagicWindow(None, "MagicTransformer.get_named_difformer_params:entry", inputs={"name": name})
        except Exception:
            pass
        try:
            mod = self.get_named_difformer(name)
            params = list(mod.parameters()) if mod is not None else []
            try:
                MagicWindow(None, "MagicTransformer.get_named_difformer_params:exit", outputs={"param_count": len(params)})
            except Exception:
                pass
            return params
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.get_named_difformer_params:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def forward(
        self,
        encoder_inputs: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor],
        decoder_inputs: torch.Tensor,
        decoder_attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[List] = None,
        cache_positions: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ):
        try:
            MagicWindow(None, "MagicTransformer.forward:entry", inputs={"encoder_shape": getattr(encoder_inputs, "shape", None), "decoder_shape": getattr(decoder_inputs, "shape", None)})
        except Exception:
            pass
        try:
            enc_out = self.run_encoder(encoder_inputs, attention_mask=encoder_attention_mask, return_dict=True)
            enc_h = enc_out["last_hidden_state"]
            enc_h = self.apply_difformer("main", enc_h, t=torch.zeros(enc_h.shape[0], dtype=torch.long, device=enc_h.device), context=None)
            dec_out = self.run_decoder(decoder_inputs, decoder_attention_mask, enc_h, encoder_attention_mask, past_key_values=past_key_values, cache_positions=cache_positions, return_dict=True)
            res = {"encoder": enc_out, "decoder": dec_out}
            try:
                MagicWindow(None, "MagicTransformer.forward:exit", outputs={"encoder_last_shape": getattr(enc_h, "shape", None)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MagicTransformer.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

def _is_token_ids(x: torch.Tensor) -> bool:
    try:
        MagicWindow(None, "_is_token_ids:entry", inputs={"x_repr": summarize(getattr(x, "shape", x))})
    except Exception:
        pass
    try:
        res = x is not None and x.dtype in (torch.long, torch.int64, torch.int32)
        try:
            MagicWindow(None, "_is_token_ids:exit", outputs={"result": bool(res)})
        except Exception:
            pass
        return res
    except Exception as e:
        try:
            MagicWindow(None, "_is_token_ids:error", extra={"exception": str(e)})
        except Exception:
            pass
        raise

class LearnedCritic(nn.Module):
    def __init__(self, hidden_dim: int):
        try:
            MagicWindow(None, "LearnedCritic.__init__:entry", inputs={"hidden_dim": hidden_dim})
        except Exception:
            pass
        try:
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            try:
                MagicWindow(None, "LearnedCritic.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "LearnedCritic.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, encoder_h: torch.Tensor, decoder_h: torch.Tensor) -> torch.Tensor:
        try:
            MagicWindow(None, "LearnedCritic.forward:entry", inputs={"encoder_shape": getattr(encoder_h, "shape", None), "decoder_shape": getattr(decoder_h, "shape", None)})
        except Exception:
            pass
        try:
            enc_pool = encoder_h.mean(dim=1)
            dec_pool = decoder_h.mean(dim=1)
            combined = enc_pool + dec_pool
            out = self.mlp(combined).squeeze(-1)
            try:
                MagicWindow(None, "LearnedCritic.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "LearnedCritic.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

class InputDependentPromptModule(nn.Module):
    def __init__(self, input_dim: int, num_virtual_tokens: int = 10):
        try:
            MagicWindow(None, "InputDependentPromptModule.__init__:entry", inputs={"input_dim": input_dim, "num_virtual_tokens": num_virtual_tokens})
        except Exception:
            pass
        try:
            super().__init__()
            self.prompt_embeds = nn.Parameter(torch.randn(num_virtual_tokens, input_dim))
            try:
                MagicWindow(None, "InputDependentPromptModule.__init__:exit", outputs={})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "InputDependentPromptModule.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise

    def forward(self, x: torch.Tensor):
        try:
            MagicWindow(None, "InputDependentPromptModule.forward:entry", inputs={"x_shape": getattr(x, "shape", None)})
        except Exception:
            pass
        try:
            B = x.size(0)
            out = self.prompt_embeds.unsqueeze(0).expand(B, -1, -1)
            try:
                MagicWindow(None, "InputDependentPromptModule.forward:exit", outputs={"out_shape": getattr(out, "shape", None)})
            except Exception:
                pass
            return out
        except Exception as e:
            try:
                MagicWindow(None, "InputDependentPromptModule.forward:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise


class MAGIC(nn.Module):
    def __init__(
        self,
        transformer: Optional[MagicTransformer] = None,
        encoder_stack: Optional[Any] = None,
        decoder_stack: Optional[Any] = None,
        encoder_proto: Optional[Any] = None,
        decoder_proto: Optional[Any] = None,
        num_encoder_layers: int = 0,
        num_decoder_layers: int = 0,
        enc_to_dec_proj: Optional[nn.Linear] = None,
        tie_encoder_decoder: bool = False,
        vocab_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        num_virtual_tokens: int = 0,
    ):
        try:
            MagicWindow(None, "MAGIC.__init__:entry", inputs={"num_encoder_layers": num_encoder_layers, "num_decoder_layers": num_decoder_layers, "vocab_size": vocab_size})
        except Exception:
            pass
        try:
            super().__init__()
            self.device = device or torch.device("cpu")

            if transformer is None:
                self.transformer = MagicTransformer(
                    encoder_proto=encoder_proto,
                    decoder_proto=decoder_proto,
                    num_encoder_layers=num_encoder_layers,
                    num_decoder_layers=num_decoder_layers,
                    encoder_stack=encoder_stack,
                    decoder_stack=decoder_stack,
                    device=self.device,
                )
            else:
                self.transformer = transformer
            self.enc_to_dec_proj = enc_to_dec_proj
            self.d_model = getattr(self.transformer.decoder.layers[0], "d_model", None)
            if self.d_model is None:
                raise ValueError("decoder layer must expose d_model")
            self.transformer.lm_head = nn.Linear(self.d_model, vocab_size, bias=False) if vocab_size else None
            self.lm_head = self.transformer.lm_head
            self.critic = LearnedCritic(self.d_model).to(self.device)
            self.input_prompt_module = InputDependentPromptModule(self.d_model, num_virtual_tokens=num_virtual_tokens) if num_virtual_tokens > 0 else None
            for name in ["meta_prompt", "self_refine", "stochastic_scaffold", "gscp"]:
                if self.transformer.get_named_difformer(name) is None:
                    if self.transformer.get_named_difformer("main") is not None:
                        self.transformer.clone_named_difformer("main", name)
                    else:
                        created = self.transformer._try_create_default_difformer(None)
                        if created is not None:
                            self.transformer.set_named_difformer(name, created)
            if tie_encoder_decoder:
                self._tie_encoder_decoder_weights()
            try:
                MagicWindow(None, "MAGIC.__init__:exit", outputs={"d_model": self.d_model, "has_prompt_module": self.input_prompt_module is not None})
            except Exception:
                pass
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.__init__:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def _is_token_ids(self, x: torch.Tensor) -> bool:
        try:
            MagicWindow(None, "MAGIC._is_token_ids:entry", inputs={"x_shape": getattr(x, "shape", None), "x_dtype": getattr(getattr(x, "dtype", None), "name", str(getattr(x, "dtype", None)))})
        except Exception:
            pass
        try:
            res = x is not None and x.dtype in (torch.long, torch.int64, torch.int32)
            try:
                MagicWindow(None, "MAGIC._is_token_ids:exit", outputs={"result": bool(res)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC._is_token_ids:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def _embed_inputs_if_needed(self, module, inputs):
        try:
            MagicWindow(None, "MAGIC._embed_inputs_if_needed:entry", inputs={"has_module_embed": hasattr(module, "embed_tokens"), "inputs_shape": getattr(inputs, "shape", None)})
        except Exception:
            pass
        try:
            if inputs is None:
                try:
                    MagicWindow(None, "MAGIC._embed_inputs_if_needed:exit_none", outputs={})
                except Exception:
                    pass
                return None
            if self._is_token_ids(inputs) and hasattr(module, "embed_tokens"):
                res = module.embed_tokens(inputs)
                try:
                    MagicWindow(None, "MAGIC._embed_inputs_if_needed:exit_embedded", outputs={"out_shape": getattr(res, "shape", None)})
                except Exception:
                    pass
                return res
            try:
                MagicWindow(None, "MAGIC._embed_inputs_if_needed:exit_pass", outputs={"out_shape": getattr(inputs, "shape", None)})
            except Exception:
                pass
            return inputs
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC._embed_inputs_if_needed:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def forward(
            self,
            inputs: Dict[str, torch.Tensor],
            outputs: Optional[List[str]] = None,
            attention_masks: Optional[Dict[str, torch.Tensor]] = None,
            return_dict: bool = True,
            past_key_values: Optional[List] = None,
            cache_positions: Optional[torch.Tensor] = None,
            run_meta_prompt: bool = False,
            meta_instruction: Optional[str] = None,
            run_self_refine: bool = False,
            self_refine_iters: int = 1,
            run_stochastic_scaffold: bool = False,
            scaffold_samples: int = 5,
            run_gscp: bool = False,
            gscp_steps: int = 3,
            tokenizer=None,
            structured_dropout_p: float = 0.0,
    ):
        try:
            MagicWindow(None, "MAGIC.forward:entry", inputs={k: getattr(v, "shape", None) for k, v in inputs.items()})
        except Exception:
            pass
        device = next(self.parameters()).device
        results: Dict[str, Any] = {}
        if tokenizer is None:
            tokenizer = MagicTokenizer()
        encoded_features = []
        meta_dict: Dict[str, Any] = {}
        for modality, tensor in inputs.items():
            emb = tensor
            if self._is_token_ids(tensor) and hasattr(self.transformer.encoder, "embed_tokens"):
                emb = self._embed_inputs_if_needed(self.transformer.encoder, tensor)
            encoded_features.append(emb)
            meta_dict[modality] = {"original_shape": tensor.shape}
        max_len = max([f.shape[1] for f in encoded_features])
        padded_features = []
        for f in encoded_features:
            if f.shape[1] < max_len:
                pad_size = max_len - f.shape[1]
                pad_tensor = torch.zeros(f.shape[0], pad_size, f.shape[2], device=f.device, dtype=f.dtype)
                f = torch.cat([f, pad_tensor], dim=1)
            padded_features.append(f)
        enc_inp = torch.cat(padded_features, dim=2)
        if self.enc_to_dec_proj is not None:
            enc_inp = self.enc_to_dec_proj(enc_inp)
        if outputs is not None:
            decoder_inputs = enc_inp
        else:
            decoder_inputs = None
        enc_attention_mask = None
        dec_attention_mask = None
        if attention_masks is not None:
            enc_attention_mask = torch.cat([attention_masks.get(mod, None) for mod in inputs], dim=1)
            dec_attention_mask = torch.cat([attention_masks.get(mod, None) for mod in inputs], dim=1)
        outputs_dict = self.transformer.forward(
            enc_inp,
            enc_attention_mask,
            decoder_inputs,
            dec_attention_mask,
            past_key_values=past_key_values,
            cache_positions=cache_positions,
            return_dict=True,
        )
        enc_h = outputs_dict["encoder"]["last_hidden_state"]
        dec_out = outputs_dict["decoder"]
        last_hidden = dec_out["last_hidden_state"]
        presents = dec_out.get("presents", None)
        logits = self.lm_head(last_hidden) if self.lm_head is not None else last_hidden
        results.update({"logits": logits, "presents": presents, "encoder_last_hidden_state": enc_h})
        if outputs is not None:
            for modality in outputs:
                try:
                    if modality in {"text", "image", "audio", "mel", "spectrogram"}:
                        decoded = tokenizer.decode_from_embeddings(last_hidden, meta_dict.get(modality, {}))
                        results[modality] = decoded
                except Exception:
                    results[modality] = None
        if run_meta_prompt and meta_instruction is not None:
            try:
                results["meta_prompt"] = self.generate_meta_prompt(str(meta_instruction), tokenizer=tokenizer,
                                                                   candidates=5, gen_kwargs={})
            except Exception:
                results["meta_prompt"] = None
        if run_self_refine:
            try:
                results["self_refine"] = self.generate_self_refine(
                    last_hidden, attention_mask=dec_attention_mask, max_iters=self_refine_iters, tokenizer=tokenizer
                )
            except Exception:
                results["self_refine"] = None
        if run_stochastic_scaffold:
            try:
                results["stochastic_scaffold"] = self.generate_stochastic_scaffolds(last_hidden,
                                                                                    n_samples=scaffold_samples)
            except Exception:
                results["stochastic_scaffold"] = None
        if run_gscp:
            try:
                results["gscp"] = self.generate_gscp(last_hidden, plan_steps=gscp_steps)
            except Exception:
                results["gscp"] = None
        try:
            MagicWindow(None, "MAGIC.forward:exit", outputs={"logits_shape": getattr(logits, "shape", None)})
        except Exception:
            pass
        return results if return_dict else (logits, presents, enc_h)
    @torch.no_grad()
    def generate(self, *args, **kwargs):
        try:
            MagicWindow(None, "MAGIC.generate:entry", inputs={"args_len": len(args), "kwargs_keys": list(kwargs.keys())})
        except Exception:
            pass
        try:
            res = self.transformer.generate_with_kvcache(*args, **kwargs)
            try:
                MagicWindow(None, "MAGIC.generate:exit", outputs={"res_type": type(res).__name__})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.generate:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def generate_meta_prompt(self, instruction: str, tokenizer, candidates: int = 5, gen_kwargs=None) -> Optional[str]:
        try:
            MagicWindow(None, "MAGIC.generate_meta_prompt:entry", inputs={"instruction": instruction[:200], "candidates": candidates})
        except Exception:
            pass
        try:
            gen_kwargs = gen_kwargs or {}
            if tokenizer is None or not (callable(tokenizer) or hasattr(tokenizer, "encode") or hasattr(tokenizer, "decode")):
                try:
                    MagicWindow(None, "MAGIC.generate_meta_prompt:exit_invalid_tokenizer", outputs={})
                except Exception:
                    pass
                return None
            query = f"Create {candidates} prompt variations: {instruction}"
            tokenized = tokenizer(query, return_tensors="pt")
            if not isinstance(tokenized, dict) or "input_ids" not in tokenized:
                try:
                    MagicWindow(None, "MAGIC.generate_meta_prompt:exit_tokenize_fail", outputs={})
                except Exception:
                    pass
                return None
            prompt_ids = tokenized["input_ids"].to(self.device)
            cand_ids, cand_texts = self.generate(prompt_ids, tokenizer=tokenizer, difformer_name="meta_prompt", return_text=True, **gen_kwargs)
            if not cand_texts:
                try:
                    MagicWindow(None, "MAGIC.generate_meta_prompt:exit_no_text", outputs={})
                except Exception:
                    pass
                return None
            first_text = None
            if isinstance(cand_texts, list):
                if len(cand_texts) > 0:
                    if isinstance(cand_texts[0], list) and len(cand_texts[0]) > 0:
                        first_text = cand_texts[0][0]
                    else:
                        first_text = cand_texts[0]
            if not first_text:
                try:
                    MagicWindow(None, "MAGIC.generate_meta_prompt:exit_no_first_text", outputs={})
                except Exception:
                    pass
                return None
            meta_candidates = [c.strip() for c in first_text.splitlines() if c.strip()]
            if not meta_candidates:
                try:
                    MagicWindow(None, "MAGIC.generate_meta_prompt:exit_no_candidates", outputs={})
                except Exception:
                    pass
                return None
            scores: List[Tuple[str, float]] = []
            for c in meta_candidates:
                try:
                    c_ids = tokenizer(c, return_tensors="pt")["input_ids"].to(self.device)
                    enc_inp = self._embed_inputs_if_needed(self.transformer.encoder, c_ids)
                    enc_out = self.transformer.run_encoder(enc_inp, return_dict=True)
                    enc_h = enc_out["last_hidden_state"]
                    enc_h2 = self.transformer.apply_difformer("meta_prompt", enc_h, t=torch.zeros(enc_h.shape[0], dtype=torch.long, device=enc_h.device), context=None)
                    dec_out = self.transformer.run_decoder(self._embed_inputs_if_needed(self.transformer.decoder, c_ids), attention_mask=None, encoder_hidden_states=enc_h2, encoder_attention_mask=None, return_dict=True)
                    dec_h = dec_out["last_hidden_state"]
                    score = float(self.critic(enc_h2, dec_h).item())
                    scores.append((c, score))
                except Exception:
                    continue
            if not scores:
                try:
                    MagicWindow(None, "MAGIC.generate_meta_prompt:exit_fallback_first", outputs={"chosen": meta_candidates[0]})
                except Exception:
                    pass
                return meta_candidates[0]
            best = max(scores, key=lambda x: x[1])[0]
            try:
                MagicWindow(None, "MAGIC.generate_meta_prompt:exit", outputs={"chosen": best})
            except Exception:
                pass
            return best
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.generate_meta_prompt:error", extra={"exception": str(e)})
            except Exception:
                pass
            return None
    @torch.no_grad()
    def generate_self_refine(self, prompt_ids, attention_mask=None, max_iters=3, tokenizer=None, **gen_kwargs):
        try:
            MagicWindow(None, "MAGIC.generate_self_refine:entry", inputs={"prompt_shape": getattr(prompt_ids, "shape", None), "max_iters": max_iters})
        except Exception:
            pass
        try:
            out_ids, out_texts = self.generate(prompt_ids, tokenizer=tokenizer, difformer_name="self_refine", return_text=True, **gen_kwargs)
            answer = out_texts[0] if out_texts else ""
            for _ in range(max_iters):
                feedback_prompt = f"Review and improve: {answer}"
                fb_ids = tokenizer(feedback_prompt, return_tensors="pt")["input_ids"].to(self.device)
                fb_ids, fb_texts = self.generate(fb_ids, tokenizer=tokenizer, difformer_name="self_refine", return_text=True, **gen_kwargs)
                feedback = fb_texts[0] if fb_texts else ""
                if not feedback.strip() or "No improvement" in feedback:
                    break
                refinement_prompt = f"{answer}\n\nImprovements: {feedback}\n\nRewrite:"
                ref_ids = tokenizer(refinement_prompt, return_tensors="pt")["input_ids"].to(self.device)
                answer_ids, answer_texts = self.generate(ref_ids, tokenizer=tokenizer, difformer_name="self_refine", return_text=True, **gen_kwargs)
                answer = answer_texts[0] if answer_texts else ""
            try:
                MagicWindow(None, "MAGIC.generate_self_refine:exit", outputs={"final_answer_len": len(answer)})
            except Exception:
                pass
            return answer
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.generate_self_refine:error", extra={"exception": str(e)})
            except Exception:
                pass
            return ""
    @torch.no_grad()
    def generate_stochastic_scaffolds(self, input_ids, n_samples=5, **gen_kwargs):
        try:
            MagicWindow(None, "MAGIC.generate_stochastic_scaffolds:entry", inputs={"input_shape": getattr(input_ids, "shape", None), "n_samples": n_samples})
        except Exception:
            pass
        try:
            results = []
            for _ in range(n_samples):
                out_ids, out_texts = self.generate(input_ids, difformer_name="stochastic_scaffold", tokenizer=None, return_text=True, **gen_kwargs)
                results.append(out_texts[0] if out_texts else "")
            from collections import Counter
            most_common = Counter(results).most_common(1)
            rc = most_common[0][0] if most_common else (results[0] if results else "")
            try:
                MagicWindow(None, "MAGIC.generate_stochastic_scaffolds:exit", outputs={"chosen": rc})
            except Exception:
                pass
            return rc
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.generate_stochastic_scaffolds:error", extra={"exception": str(e)})
            except Exception:
                pass
            return ""
    @torch.no_grad()
    def generate_gscp(self, input_ids, plan_steps=3, **gen_kwargs):
        try:
            MagicWindow(None, "MAGIC.generate_gscp:entry", inputs={"input_shape": getattr(input_ids, "shape", None), "plan_steps": plan_steps})
        except Exception:
            pass
        try:
            current_input = input_ids
            intermediate_texts = []
            for _ in range(plan_steps):
                out_ids, out_texts = self.generate(current_input, difformer_name="gscp", tokenizer=None, return_text=True, **gen_kwargs)
                intermediate_texts.append(out_texts[0] if out_texts else "")
                try:
                    append_ids = out_ids[:, 1:]
                    current_input = torch.cat([current_input, append_ids], dim=1)
                except Exception:
                    break
            res = "\n".join(intermediate_texts)
            try:
                MagicWindow(None, "MAGIC.generate_gscp:exit", outputs={"steps": len(intermediate_texts)})
            except Exception:
                pass
            return res
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.generate_gscp:error", extra={"exception": str(e)})
            except Exception:
                pass
            return ""
    def get_difformer_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        try:
            MagicWindow(None, "MAGIC.get_difformer_parameter_groups:entry", inputs={})
        except Exception:
            pass
        try:
            groups = self.transformer.get_difformer_parameter_groups()
            try:
                MagicWindow(None, "MAGIC.get_difformer_parameter_groups:exit", outputs={"num_groups": len(groups)})
            except Exception:
                pass
            return groups
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.get_difformer_parameter_groups:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise
    def get_named_difformer_params(self, name: str) -> List[nn.Parameter]:
        try:
            MagicWindow(None, "MAGIC.get_named_difformer_params:entry", inputs={"name": name})
        except Exception:
            pass
        try:
            params = self.transformer.get_named_difformer_params(name)
            try:
                MagicWindow(None, "MAGIC.get_named_difformer_params:exit", outputs={"param_count": len(params)})
            except Exception:
                pass
            return params
        except Exception as e:
            try:
                MagicWindow(None, "MAGIC.get_named_difformer_params:error", extra={"exception": str(e)})
            except Exception:
                pass
            raise