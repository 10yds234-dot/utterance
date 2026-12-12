"""Background training, model loading, and evaluation workers for PySide6."""

from __future__ import annotations

import inspect
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PySide6.QtCore import QThread, Signal
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from app.core.device import resolve_device
from app.core.inference import StyleClassifier
from app.core.preprocessing import DatasetBundle


@dataclass
class TrainingConfig:
    model_name: str = "beomi/kcbert-base"
    max_len: int = 256
    epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    logging_steps: int = 20
    save_dir: str = "models/kcbert_austerlitz"
    device_preference: str = "auto"


@dataclass
class ModelMetadata:
    model_name: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    vocab_size: int
    total_params_m: float
    trainable_params_m: float
    approx_size_mb: float
    mean_token_len: float
    truncated_ratio: float
    device_used: str


@dataclass
class EvaluationResult:
    model_name: str
    accuracy: float
    f1: float
    eval_loss: Optional[float]
    train_seconds: Optional[float]
    confusion_matrix: List[List[int]]  # [[TN, FP], [FN, TP]]
    predictions_df: pd.DataFrame
    summary_line: str
    saved_dir: Optional[str] = None
    history: List[Dict[str, Any]] = field(default_factory=list)


class ModelLoadWorker(QThread):
    """Loads a saved model checkpoint or Hugging Face model off the UI thread."""

    finished_ok = Signal(object)  # StyleClassifier
    failed = Signal(str)

    def __init__(
        self,
        classifier: StyleClassifier,
        model_path: str,
        device_preference: str = "auto",
        max_length: int = 256,
    ) -> None:
        super().__init__()
        self._classifier = classifier
        self._model_path = model_path
        self._device_preference = device_preference
        self._max_length = max_length

    def run(self) -> None:
        try:
            self._classifier.load_model(
                self._model_path,
                device_preference=self._device_preference,
                max_length=self._max_length,
            )
            self.finished_ok.emit(self._classifier)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")


class InferenceWorker(QThread):
    """Runs batched inference off the UI thread."""

    progress = Signal(int, int)
    finished_ok = Signal(list)  # List[PredictionItem]
    failed = Signal(str)

    def __init__(
        self,
        classifier: StyleClassifier,
        texts: List[str],
        threshold: float = 0.5,
        batch_size: int = 32,
    ) -> None:
        super().__init__()
        self._classifier = classifier
        self._texts = texts
        self._threshold = threshold
        self._batch_size = batch_size

    def run(self) -> None:
        try:
            items = self._classifier.predict(
                self._texts,
                threshold=self._threshold,
                batch_size=self._batch_size,
                progress_cb=lambda done, total: self.progress.emit(done, total),
            )
            self.finished_ok.emit(items)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")


class EvaluationWorker(QThread):
    """Evaluates an already-loaded classifier on a labeled DataFrame."""

    progress = Signal(int, int)
    finished_ok = Signal(object)  # EvaluationResult
    failed = Signal(str)

    def __init__(
        self,
        classifier: StyleClassifier,
        eval_df: pd.DataFrame,
        threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self._classifier = classifier
        self._eval_df = eval_df.copy().reset_index(drop=True)
        self._threshold = threshold

    def run(self) -> None:
        try:
            texts = self._eval_df["document"].astype(str).tolist()
            y_true = self._eval_df["label"].astype(int).to_numpy()
            items = self._classifier.predict(
                texts,
                threshold=self._threshold,
                progress_cb=lambda done, total: self.progress.emit(done, total),
            )
            probs = np.array([it.prob_speech for it in items], dtype=float)
            preds = np.array([it.label_id for it in items], dtype=int)

            acc = float(accuracy_score(y_true, preds))
            f1 = float(f1_score(y_true, preds, zero_division=0))
            cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()

            res_df = self._eval_df.copy()
            res_df["pred"] = preds
            res_df["prob_speech"] = np.round(probs, 4)
            res_df["confidence"] = np.round(np.abs(probs - 0.5), 4)
            res_df["is_wrong"] = res_df["pred"] != res_df["label"]

            summary = (
                f"MODEL={self._classifier.model_name} | N_EVAL={len(res_df)} | "
                f"accuracy={acc:.4f} | f1={f1:.4f}"
            )
            result = EvaluationResult(
                model_name=self._classifier.model_name,
                accuracy=acc,
                f1=f1,
                eval_loss=None,
                train_seconds=None,
                confusion_matrix=cm,
                predictions_df=res_df,
                summary_line=summary,
                saved_dir=self._classifier.model_path,
            )
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")


class TrainingWorker(QThread):
    """Runs the full Hugging Face fine-tuning, evaluation, and saving pipeline."""

    log_message = Signal(str)
    stage_changed = Signal(str)
    metadata_ready = Signal(object)  # ModelMetadata
    step_progress = Signal(int, int, float, float)  # step, total_steps, epoch, elapsed_sec
    metric_logged = Signal(dict)  # {"step": ..., "epoch": ..., "loss": ..., "eval_loss": ..., ...}
    finished_ok = Signal(object)  # EvaluationResult
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(self, bundle: DatasetBundle, config: TrainingConfig) -> None:
        super().__init__()
        self._bundle = bundle
        self._config = config
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True
        self.log_message.emit("학습 중단 요청이 접수되었습니다. 현재 스텝 완료 후 안전하게 중단합니다...")

    def run(self) -> None:
        try:
            import torch
            from datasets import Dataset
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                DataCollatorWithPadding,
                Trainer,
                TrainerCallback,
                TrainingArguments,
                set_seed,
            )

            cfg = self._config
            set_seed(cfg.seed)
            device = resolve_device(cfg.device_preference)
            self.log_message.emit(f"연산 장치: {device.upper()} | 모델: {cfg.model_name}")

            if self._bundle.train_df.empty or self._bundle.test_df.empty:
                raise ValueError("학습 또는 시험 데이터셋이 비어 있습니다. 먼저 데이터를 전처리하세요.")

            # 1. 토크나이저 & 데이터셋 토큰화
            self.stage_changed.emit("토크나이저 로딩 및 데이터셋 토큰화 중...")
            self.log_message.emit(f"토크나이저 불러오는 중: {cfg.model_name}")
            tok = AutoTokenizer.from_pretrained(cfg.model_name)

            if self._stop_requested:
                self.cancelled.emit("토크나이저 로딩 후 학습이 취소되었습니다.")
                return

            def to_ds(df: pd.DataFrame) -> Dataset:
                ds = Dataset.from_pandas(df[["document", "label"]], preserve_index=False)
                ds = ds.map(
                    lambda b: tok(b["document"], truncation=True, max_length=cfg.max_len),
                    batched=True,
                )
                return ds.remove_columns(["document"]).rename_column("label", "labels")

            train_ds = to_ds(self._bundle.train_df)
            test_ds = to_ds(self._bundle.test_df)

            lens = [len(x) for x in train_ds["input_ids"]]
            mean_len = float(np.mean(lens)) if lens else 0.0
            trunc_ratio = float(np.mean([l >= cfg.max_len for l in lens])) if lens else 0.0
            self.log_message.emit(
                f"토큰 길이 평균: {mean_len:.1f} / 최대 길이({cfg.max_len}) 절삭 비율: {trunc_ratio:.3f}"
            )

            # 2. 모델 로드 & 구조 점검
            self.stage_changed.emit("사전학습 모델 불러오는 중...")
            model = AutoModelForSequenceClassification.from_pretrained(
                cfg.model_name, num_labels=2
            )
            model.config.id2label = {0: "서술문", 1: "발화문"}
            model.config.label2id = {"서술문": 0, "발화문": 1}

            n_all = sum(p.numel() for p in model.parameters())
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            mcfg = model.config
            meta = ModelMetadata(
                model_name=cfg.model_name,
                num_layers=int(getattr(mcfg, "num_hidden_layers", 0)),
                hidden_size=int(getattr(mcfg, "hidden_size", 0)),
                num_attention_heads=int(getattr(mcfg, "num_attention_heads", 0)),
                vocab_size=int(getattr(mcfg, "vocab_size", 0)),
                total_params_m=n_all / 1e6,
                trainable_params_m=n_train / 1e6,
                approx_size_mb=n_all * 4 / 1e6,
                mean_token_len=mean_len,
                truncated_ratio=trunc_ratio,
                device_used=device,
            )
            self.metadata_ready.emit(meta)
            self.log_message.emit(
                f"모델 구조: {meta.num_layers}층, 은닉 {meta.hidden_size}, 헤드 {meta.num_attention_heads}개, "
                f"파라미터 {meta.total_params_m:.1f}M (약 {meta.approx_size_mb:.0f}MB)"
            )

            if self._stop_requested:
                self.cancelled.emit("모델 로딩 후 학습이 취소되었습니다.")
                return

            # 3. TrainingArguments 버전 호환 구성
            steps_per_epoch = max(1, -(-len(train_ds) // cfg.batch_size))
            steps_total = steps_per_epoch * cfg.epochs
            warmup_steps = int(steps_total * cfg.warmup_ratio)

            ta_params = inspect.signature(TrainingArguments.__init__).parameters
            eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

            save_dir_path = Path(cfg.save_dir).expanduser().resolve()
            out_tmp = save_dir_path.parent / f".trainer_tmp_{save_dir_path.name}"

            ta_kwargs: Dict[str, Any] = {
                "output_dir": str(out_tmp),
                "num_train_epochs": cfg.epochs,
                "per_device_train_batch_size": cfg.batch_size,
                "per_device_eval_batch_size": cfg.batch_size * 2,
                "learning_rate": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "warmup_steps": warmup_steps,
                "fp16": (device == "cuda"),
                eval_key: "epoch",
                "save_strategy": "no",
                "logging_steps": max(1, cfg.logging_steps),
                "seed": cfg.seed,
                "report_to": "none",
                "disable_tqdm": True,
                "dataloader_pin_memory": (device == "cuda"),
            }
            if device == "cpu":
                if "use_cpu" in ta_params:
                    ta_kwargs["use_cpu"] = True
                elif "no_cuda" in ta_params:
                    ta_kwargs["no_cuda"] = True

            args = TrainingArguments(**ta_kwargs)

            def compute_metrics(eval_pred):
                preds = eval_pred.predictions.argmax(-1)
                return {
                    "accuracy": accuracy_score(eval_pred.label_ids, preds),
                    "f1": f1_score(eval_pred.label_ids, preds, zero_division=0),
                }

            history: List[Dict[str, Any]] = []
            t_start = time.time()
            worker = self

            class QtBridgeCallback(TrainerCallback):
                def on_step_end(self, _args, state, control, **kwargs):
                    elapsed = time.time() - t_start
                    total = max(1, state.max_steps or steps_total)
                    worker.step_progress.emit(
                        int(state.global_step),
                        int(total),
                        float(state.epoch or 0.0),
                        float(elapsed),
                    )
                    if worker._stop_requested:
                        control.should_training_stop = True
                    return control

                def on_log(self, _args, state, control, logs=None, **kwargs):
                    if not logs:
                        return
                    entry = dict(logs)
                    entry["step"] = int(state.global_step)
                    entry["epoch"] = float(state.epoch or 0.0)
                    history.append(entry)
                    worker.metric_logged.emit(entry)

                    parts = [f"step {state.global_step}", f"epoch {entry['epoch']:.2f}"]
                    if "loss" in entry:
                        parts.append(f"loss={entry['loss']:.4f}")
                    if "eval_loss" in entry:
                        parts.append(f"eval_loss={entry['eval_loss']:.4f}")
                    if "eval_accuracy" in entry:
                        parts.append(f"acc={entry['eval_accuracy']:.4f}")
                    if "eval_f1" in entry:
                        parts.append(f"f1={entry['eval_f1']:.4f}")
                    worker.log_message.emit(" | ".join(parts))

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=train_ds,
                eval_dataset=test_ds,
                data_collator=DataCollatorWithPadding(tok),
                compute_metrics=compute_metrics,
                callbacks=[QtBridgeCallback()],
            )

            # 4. 학습 실행
            self.stage_changed.emit(f"모델 학습 진행 중... (총 {steps_total} 스텝)")
            self.log_message.emit(
                f"학습 시작: train={len(train_ds)}, eval={len(test_ds)}, "
                f"epochs={cfg.epochs}, batch={cfg.batch_size}, lr={cfg.learning_rate}"
            )
            t0 = time.time()
            trainer.train()
            train_sec = time.time() - t0

            if self._stop_requested:
                self.cancelled.emit(f"사용자 요청으로 학습이 중단되었습니다 ({train_sec:.1f}초 경과).")
                return

            self.log_message.emit(f"학습 완료! 소요 시간: {train_sec / 60:.2f}분 ({train_sec:.1f}초)")
            if device == "cuda" and torch.cuda.is_available():
                max_gb = torch.cuda.max_memory_allocated() / 1e9
                self.log_message.emit(f"GPU 메모리 최대 사용량: {max_gb:.2f} GB")

            # 5. 최종 평가 및 오분류 분석
            self.stage_changed.emit("시험 데이터 평가 및 오분류 분석 중...")
            eval_res = trainer.evaluate()
            pred_out = trainer.predict(test_ds)
            logits_tensor = torch.tensor(pred_out.predictions).float()
            probs = logits_tensor.softmax(dim=-1)[:, 1].numpy()
            preds = pred_out.predictions.argmax(-1)
            y_true = pred_out.label_ids

            cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
            res_df = self._bundle.test_df.copy().reset_index(drop=True)
            res_df["pred"] = preds
            res_df["prob_speech"] = np.round(probs, 4)
            res_df["confidence"] = np.round(np.abs(probs - 0.5), 4)
            res_df["is_wrong"] = res_df["pred"] != res_df["label"]

            acc = float(eval_res.get("eval_accuracy", accuracy_score(y_true, preds)))
            f1 = float(eval_res.get("eval_f1", f1_score(y_true, preds, zero_division=0)))
            eval_loss = float(eval_res["eval_loss"]) if "eval_loss" in eval_res else None

            # 6. 모델 저장
            self.stage_changed.emit("학습된 모델 저장 중...")
            save_dir_path.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(save_dir_path))
            tok.save_pretrained(str(save_dir_path))
            self.log_message.emit(f"모델 저장 완료: {save_dir_path}")

            summary = (
                f"MODEL={cfg.model_name} | N_TRAIN={len(self._bundle.train_df)} | "
                f"MAX_LEN={cfg.max_len} | EPOCHS={cfg.epochs} | LR={cfg.learning_rate} | "
                f"accuracy={acc:.4f} | f1={f1:.4f} | 학습 {train_sec / 60:.1f}분"
            )
            self.log_message.emit(summary)

            result = EvaluationResult(
                model_name=cfg.model_name,
                accuracy=acc,
                f1=f1,
                eval_loss=eval_loss,
                train_seconds=train_sec,
                confusion_matrix=cm,
                predictions_df=res_df,
                summary_line=summary,
                saved_dir=str(save_dir_path),
                history=history,
            )
            self.stage_changed.emit("학습 및 평가 완료")
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=6)}")
