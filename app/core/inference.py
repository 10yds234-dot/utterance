"""Inference engine for Utterance (발화문) vs Narration (서술문) classification.

Supports both fine-tuned Hugging Face transformer models (e.g. kcbert_austerlitz)
and a zero-dependency rule-based fallback based on the original heuristic patterns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from app.core.device import resolve_device
from app.core.preprocessing import LABEL_NAMES, auto_label_sentence
from app.core.rules import ClassificationRules


@dataclass
class PredictionItem:
    index: int
    text: str
    prob_speech: float
    label_id: int
    label_name: str
    confidence: float
    source: str  # "모델" or rule description


class StyleClassifier:
    """Manages either a fine-tuned Transformer model or the rule-based fallback."""

    def __init__(self, rules: Optional[ClassificationRules] = None) -> None:
        self.mode: str = "rule"  # "rule" | "model"
        self.model_path: Optional[str] = None
        self.model_name: str = "규칙 기반 분석기 (기본)"
        self.device: str = "cpu"
        self.max_length: int = 256
        self.rules: ClassificationRules = rules if rules is not None else ClassificationRules()
        self._tokenizer = None
        self._model = None

    def set_rules(self, rules: ClassificationRules) -> None:
        """Update the heuristic rules used in rule-based classification mode."""
        self.rules = rules

    @property
    def is_neural(self) -> bool:
        return self.mode == "model" and self._model is not None and self._tokenizer is not None

    def use_rule_mode(self) -> None:
        """Switch back to lightweight rule-based classification."""
        self._model = None
        self._tokenizer = None
        self.mode = "rule"
        self.model_path = None
        self.model_name = "규칙 기반 분석기 (기본)"
        self.device = "cpu"

    def load_model(
        self,
        model_dir_or_id: str,
        *,
        device_preference: str = "auto",
        max_length: int = 256,
    ) -> None:
        """Load a saved local checkpoint directory or Hugging Face model ID."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        target = str(model_dir_or_id).strip()
        if not target:
            raise ValueError("모델 경로 또는 Hugging Face 모델 이름을 입력하세요.")

        resolved = resolve_device(device_preference)
        tok = AutoTokenizer.from_pretrained(target)
        model = AutoModelForSequenceClassification.from_pretrained(target)
        model.to(resolved)
        model.eval()

        self._tokenizer = tok
        self._model = model
        self.mode = "model"
        self.model_path = target
        path_obj = Path(target)
        self.model_name = path_obj.name if path_obj.exists() else target
        self.device = resolved
        self.max_length = max_length

    def predict(
        self,
        texts: List[str],
        *,
        threshold: float = 0.5,
        batch_size: int = 32,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> List[PredictionItem]:
        """Classify a list of sentences into 발화문(1) or 서술문(0)."""
        cleaned_texts = [t.strip() for t in texts if t and t.strip()]
        if not cleaned_texts:
            return []

        if not self.is_neural:
            return self._predict_rule(cleaned_texts, threshold=threshold, progress_cb=progress_cb)
        return self._predict_neural(
            cleaned_texts,
            threshold=threshold,
            batch_size=batch_size,
            progress_cb=progress_cb,
        )

    def _predict_rule(
        self,
        texts: List[str],
        *,
        threshold: float = 0.5,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> List[PredictionItem]:
        rule_prob_map = {
            "인용 전달절 제거": 0.92,
            "의문문": 0.90,
            "추임새/감탄사": 0.88,
            "발화 종결어미": 0.85,
            "대화·구어 명사 종결": 0.78,
            "서술 종결어미": 0.15,
            "명사형 서술문": 0.18,
            "단어/명사형 서술문": 0.22,
            "표제/항목": 0.05,
            "문장부호 없는 명사구/표제": 0.08,
        }

        compiled = self.rules.compile()
        results: List[PredictionItem] = []
        total = len(texts)
        for i, text in enumerate(texts):
            label, _, reason = auto_label_sentence(
                text,
                min_length=1,
                rules=self.rules,
                compiled=compiled,
            )
            if label == 2:
                prob = rule_prob_map.get(reason, 0.05)
                pred_id = 2
                label_name = LABEL_NAMES[2]
                confidence = 0.88 if reason == "표제/항목" else 0.76
            elif label == 1:
                prob = rule_prob_map.get(reason, 0.82)
                pred_id = 1 if prob >= threshold else 0
                label_name = LABEL_NAMES[pred_id]
                confidence = abs(prob - 0.5) * 2.0
            elif label == 0:
                prob = rule_prob_map.get(reason, 0.15)
                pred_id = 1 if prob >= threshold else 0
                label_name = LABEL_NAMES[pred_id]
                confidence = abs(prob - 0.5) * 2.0
            else:
                prob = 0.50
                pred_id = 1 if prob >= threshold else 0
                label_name = "미확정(규칙)"
                confidence = 0.0

            results.append(
                PredictionItem(
                    index=i + 1,
                    text=text,
                    prob_speech=prob,
                    label_id=pred_id,
                    label_name=label_name,
                    confidence=confidence,
                    source=f"규칙: {reason}",
                )
            )
            if progress_cb:
                progress_cb(i + 1, total)
        return results

    def _predict_neural(
        self,
        texts: List[str],
        *,
        threshold: float = 0.5,
        batch_size: int = 32,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> List[PredictionItem]:
        import torch

        assert self._model is not None and self._tokenizer is not None
        results: List[PredictionItem] = []
        total = len(texts)
        done = 0

        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            enc = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}

            with torch.no_grad():
                logits = self._model(**enc).logits.float()
                probs_all = logits.softmax(dim=-1).detach().cpu().tolist()

            for offset, (text, row_probs) in enumerate(zip(batch, probs_all)):
                num_classes = len(row_probs)
                prob_speech = float(row_probs[1]) if num_classes >= 2 else 0.0
                if num_classes == 2:
                    pred_id = 1 if prob_speech >= threshold else 0
                    conf = abs(prob_speech - 0.5) * 2.0
                else:
                    pred_id = int(max(range(num_classes), key=lambda k: row_probs[k]))
                    conf = float(row_probs[pred_id])

                label_name = LABEL_NAMES.get(
                    pred_id,
                    str(getattr(self._model.config, "id2label", {}).get(pred_id, pred_id)),
                )
                results.append(
                    PredictionItem(
                        index=start + offset + 1,
                        text=text,
                        prob_speech=prob_speech,
                        label_id=pred_id,
                        label_name=label_name,
                        confidence=float(conf),
                        source=self.model_name,
                    )
                )

            done += len(batch)
            if progress_cb:
                progress_cb(done, total)

        return results
