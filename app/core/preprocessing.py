"""Corpus loading, sentence splitting, and rule-based auto-labeling.

Implements the pipeline from utterance.py with optional fix for missing spaces
before em-dashes (e.g. '되었지요.—이렇게') noted in the original error analysis.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from app.core.rules import (
    DEFAULT_RULES,
    NOUN_END,
    QUESTION_MARK_END,
    QUOTED_UTT_PAT,
    STRUCTURAL_HEADING_PAT,
    TERMINAL_PUNCT_END,
    TRAIL_PUNCT,
    ClassificationRules,
    CompiledRules,
)

_DEFAULT_COMPILED = DEFAULT_RULES.compile()

# Backward-compatible compiled pattern exports
REPORT_PAT = _DEFAULT_COMPILED.report_pat
INTERJECTION_PAT = _DEFAULT_COMPILED.interjection_pat
SPEECH_END = _DEFAULT_COMPILED.speech_end_pat
NARR_END = _DEFAULT_COMPILED.narr_end_pat

# 문장 분리 정규식
SPLIT_FIX_DASH = re.compile(r"(?<=[.?!])(?:\s+|(?=[—―]))")
SPLIT_ORIGINAL = re.compile(r"(?<=[.?!])\s+")

LABEL_NAMES = {0: "서술문", 1: "발화문", 2: "비문장"}

# 번호 목록(1. / 2) / (1) / ①)이지만 뒤가 완전한 서술/발화 문장인 경우를 구분하기 위한 패턴
_NUMBERED_LIST_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*\s*[.)]|[(\[]\d+[)\]]|[①-⑳]|[IVXLCDM]+\.)\s+")


def _ends_with_hapsyo_nida(sentence: str) -> bool:
    """Detect 합쇼체 '-습니다/-ㅂ니다' while excluding 서술문 '아니다/다니다/지니다'."""
    core = re.sub(TRAIL_PUNCT, "", sentence)
    if not core.endswith("니다") or len(core) < 3:
        return False
    prev_char = core[-3]
    if prev_char == "습":
        return True
    code = ord(prev_char)
    if 0xAC00 <= code <= 0xD7A3:
        # 한글 종성 'ㅂ'의 인덱스는 17 (예: 합/입/갑/봅/됩/줍/옵/냅 등)
        return (code - 0xAC00) % 28 == 17
    return False

SAMPLE_SENTENCES: List[str] = [
    "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를 올려다보았다.",
    "그날 저녁 우리가 나눈 이야기는 아직도 생생하게 기억나요.",
    "도대체 어쩌자고 이런 곳까지 흘러들어 왔을까.",
    "그것은 이미 오래전에 결정된 사안이다.",
    "비가 내리던 오후, 그는 아무 말도 하지 않고 창밖만 바라보았지.",
    "그 당시에는 나 역시 내가 누구인지 전혀 알지 못했다는 것이었다.",
]


@dataclass
class PreprocessConfig:
    min_length: int = 10
    fix_dash_split: bool = True
    strip_reporting_clause: bool = True
    label_noun_ending_as_speech: bool = True
    deduplicate: bool = True
    test_size: float = 0.2
    seed: int = 42
    rules: Optional[ClassificationRules] = field(default=None)


@dataclass
class DatasetBundle:
    source_path: str
    paragraph_count: int
    raw_sentence_count: int
    duplicates_removed: int
    full_df: pd.DataFrame
    excluded_df: pd.DataFrame
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    config: PreprocessConfig

    @property
    def speech_count(self) -> int:
        if self.full_df.empty:
            return 0
        return int((self.full_df["label"] == 1).sum())

    @property
    def narration_count(self) -> int:
        if self.full_df.empty:
            return 0
        return int((self.full_df["label"] == 0).sum())

    @property
    def non_sentence_count(self) -> int:
        if self.full_df.empty:
            return 0
        return int((self.full_df["label"] == 2).sum())

    @property
    def speech_ratio(self) -> float:
        if self.full_df.empty:
            return 0.0
        return float((self.full_df["label"] == 1).mean())

    @property
    def narration_ratio(self) -> float:
        if self.full_df.empty:
            return 0.0
        return float((self.full_df["label"] == 0).mean())

    @property
    def non_sentence_ratio(self) -> float:
        if self.full_df.empty:
            return 0.0
        return float((self.full_df["label"] == 2).mean())


def split_sentences(
    text: str,
    *,
    fix_dash_split: bool = True,
    min_length: int = 1,
) -> List[str]:
    """Split a paragraph or block of text into clean Korean sentences."""
    if not text or not text.strip():
        return []

    splitter = SPLIT_FIX_DASH if fix_dash_split else SPLIT_ORIGINAL
    results: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for sent in splitter.split(line):
            cleaned = sent.lstrip("—―- ").strip()
            if len(cleaned) >= min_length:
                results.append(cleaned)
    return results


def auto_label_sentence(
    sentence: str,
    *,
    min_length: int = 10,
    strip_reporting_clause: Optional[bool] = None,
    label_noun_ending_as_speech: Optional[bool] = None,
    rules: Optional[ClassificationRules] = None,
    compiled: Optional[CompiledRules] = None,
) -> Tuple[Optional[int], str, str]:
    """Classify a single line/sentence into 서술문(0), 발화문(1), 비문장(2), or None.

    Priority order:
      1. 표제 · 장/절 · 번호 항목 -> 비문장(2)
      2. 인용 전달절 제거 -> 발화문(1)
      3. 단독 추임새 · 감탄사 -> 발화문(1)
      4. 물음표(?) 의문문 -> 발화문(1)
      5. 합쇼체(-습니다/-ㅂ니다) · 발화 종결어미 -> 발화문(1)
      6. 서술문 종결어미(~다) -> 서술문(0)
      7. 명사/단어 종결 구분:
         7-A. 명사형 서술 종결(~함./~임./~됨. 등) -> 서술문(0)
         7-B. 따옴표 인용 또는 대화·호칭·구어 단서 + 문장부호 -> 발화문(1)
         7-C. 문장부호 없는 명사구/표제 -> 비문장(2)
         7-D. 문장부호 있는 단어/명사 단문('침묵.', '어둠.') -> 서술문(0)
    """
    active_rules = rules if rules is not None else DEFAULT_RULES
    comp = (
        compiled
        if compiled is not None
        else (_DEFAULT_COMPILED if rules is None else active_rules.compile())
    )

    use_report = (
        active_rules.enable_reporting_clause
        if strip_reporting_clause is None
        else strip_reporting_clause
    )
    use_dialogue_noun = (
        active_rules.enable_dialogue_noun_speech
        if label_noun_ending_as_speech is None
        else label_noun_ending_as_speech
    )

    s = sentence.lstrip("—―- ").strip()
    if len(s) < min_length:
        return None, s, "길이 미만"

    # (1) 장/절 표제 · 번호 항목 · 표제 키워드 -> 비문장(2)
    if active_rules.enable_heading_non_sentence:
        if comp.heading_kw_pat is not None and comp.heading_kw_pat.match(s):
            return 2, s, "표제/항목"
        if STRUCTURAL_HEADING_PAT.match(s):
            # 번호 목록(1. ...)이 완전한 서술/발화 문장인 경우는 제외하고 표제/항목만 비문장 처리
            is_numbered_sentence = _NUMBERED_LIST_PREFIX.match(s) and (
                QUESTION_MARK_END.search(s)
                or (active_rules.enable_hapsyo_nida and _ends_with_hapsyo_nida(s))
                or (comp.speech_end_pat is not None and comp.speech_end_pat.search(s))
                or (comp.narr_end_pat is not None and comp.narr_end_pat.search(s))
            )
            if not is_numbered_sentence:
                return 2, s, "표제/항목"

    # (2) 인용 전달절이 붙은 문장 -> 전달절 제거 후 발화문(1)
    if use_report and comp.report_pat is not None and comp.report_pat.search(s):
        cleaned = comp.report_pat.sub("", s).rstrip(", ").strip()
        if len(cleaned) >= min_length:
            if cleaned[-1] not in ".?!":
                cleaned += "."
            return 1, cleaned, "인용 전달절 제거"
        return None, cleaned, "전달절 제거 후 길이 미만"

    # (3) 단독 추임새 · 감탄사 (예: 음?, 음., 흠..., 응, 글쎄 등) -> 발화문(1)
    if (
        active_rules.enable_interjection
        and comp.interjection_pat is not None
        and comp.interjection_pat.match(s)
    ):
        return 1, s, "추임새/감탄사"

    # (4) 물음표(?)로 끝나는 의문문 -> 발화문(1)
    if active_rules.enable_question_mark and QUESTION_MARK_END.search(s):
        return 1, s, "의문문"

    # (5) 합쇼체(-습니다/-ㅂ니다) 및 확장 발화 종결어미 -> 발화문(1)
    if (active_rules.enable_hapsyo_nida and _ends_with_hapsyo_nida(s)) or (
        comp.speech_end_pat is not None and comp.speech_end_pat.search(s)
    ):
        return 1, s, "발화 종결어미"

    # (6) 서술문 종결어미(기본 ~다) -> 서술문(0)
    if comp.narr_end_pat is not None and comp.narr_end_pat.search(s):
        return 0, s, "서술 종결어미"

    # (7) 명사 · 단어 종결 구분
    has_terminal_punct = bool(TERMINAL_PUNCT_END.search(s))

    # (7-A) 명사형 서술 종결(~함., ~임., ~됨., ~없음. 등 + 문장부호) -> 서술문(0)
    if (
        active_rules.enable_noun_narration
        and comp.noun_narr_end_pat is not None
        and comp.noun_narr_end_pat.search(s)
    ):
        return 0, s, "명사형 서술문"

    # (7-B) 따옴표로 감싼 발화 또는 대화·호칭·구어 단서가 있는 명사 종결 문장 -> 발화문(1)
    if use_dialogue_noun and NOUN_END.search(s):
        if QUOTED_UTT_PAT.match(s):
            return 1, s, "대화·구어 명사 종결"
        if (
            has_terminal_punct
            and comp.dialogue_cue_pat is not None
            and comp.dialogue_cue_pat.search(s)
        ):
            return 1, s, "대화·구어 명사 종결"

    # (7-C) 문장부호 없이 끝나는 명사구/표제 -> 비문장(2)
    if active_rules.enable_bare_noun_non_sentence and not has_terminal_punct and NOUN_END.search(s):
        return 2, s, "문장부호 없는 명사구/표제"

    # (7-D) 문장부호(마침표·느낌표 등)가 있는 단어/명사 단문 ('침묵.', '어둠.') -> 서술문(0)
    if active_rules.enable_word_narration and has_terminal_punct and NOUN_END.search(s):
        return 0, s, "단어/명사형 서술문"

    return None, s, "미분류"


def extract_paragraphs_from_file(path: str | Path) -> List[str]:
    """Extract paragraphs from NIKL JSON, generic JSON, or plain text file."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        # NIKL / WARW corpus format: data["document"][*]["paragraph"][*]["form"]
        if isinstance(data, dict) and "document" in data:
            paragraphs: List[str] = []
            for doc in data["document"]:
                for para in doc.get("paragraph", []):
                    form = para.get("form", "")
                    if form:
                        paragraphs.append(str(form))
            return paragraphs

        # Generic list of strings or dicts
        if isinstance(data, list):
            paragraphs = []
            for item in data:
                if isinstance(item, str):
                    paragraphs.append(item)
                elif isinstance(item, dict):
                    val = item.get("form") or item.get("document") or item.get("text")
                    if val:
                        paragraphs.append(str(val))
            return paragraphs

        raise ValueError(
            "지원하지 않는 JSON 구조입니다. 'document -> paragraph -> form' 형식이나 문장 목록이어야 합니다."
        )

    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8")
        return [line.strip() for line in content.splitlines() if line.strip()]

    raise ValueError(f"지원하지 않는 파일 형식입니다: {suffix}")


def resplit_dataset(
    full_df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split with safe fallback for tiny datasets."""
    if len(full_df) < 2:
        empty = full_df.iloc[0:0].copy().reset_index(drop=True)
        return full_df.copy().reset_index(drop=True), empty

    label_counts = full_df["label"].value_counts()
    can_stratify = (
        len(label_counts) >= 2
        and int(label_counts.min()) >= 2
        and int(len(full_df) * test_size) >= len(label_counts)
    )

    train_df, test_df = train_test_split(
        full_df,
        test_size=test_size,
        random_state=seed,
        stratify=full_df["label"] if can_stratify else None,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def load_and_preprocess(
    path: str | Path,
    config: Optional[PreprocessConfig] = None,
) -> DatasetBundle:
    """Load a JSON, TXT, or CSV dataset and produce train/test splits."""
    cfg = config or PreprocessConfig()
    file_path = Path(path)

    # Pre-labeled CSV support
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
        text_col = next(
            (c for c in ("document", "text", "sentence") if c in df.columns), None
        )
        if text_col is None:
            raise ValueError("CSV 파일에 'document' 또는 'text' 열이 필요합니다.")

        if "label" in df.columns:
            work = df[[text_col, "label"]].dropna().copy()
            work = work.rename(columns={text_col: "document"})
            work["document"] = work["document"].astype(str).str.strip()
            work["label"] = work["label"].astype(int)
            work["rule_source"] = (
                df.loc[work.index, "rule_source"].astype(str)
                if "rule_source" in df.columns
                else "CSV 불러오기"
            )
            before_dedup = len(work)
            if cfg.deduplicate:
                work = work.drop_duplicates(subset=["document"]).reset_index(drop=True)
            train_df, test_df = resplit_dataset(work, cfg.test_size, cfg.seed)
            return DatasetBundle(
                source_path=str(file_path),
                paragraph_count=len(df),
                raw_sentence_count=before_dedup,
                duplicates_removed=before_dedup - len(work),
                full_df=work,
                excluded_df=pd.DataFrame(columns=["document", "rule_source"]),
                train_df=train_df,
                test_df=test_df,
                config=cfg,
            )

        # Unlabeled CSV -> run auto-labeling on text column
        paragraphs = df[text_col].dropna().astype(str).tolist()
    else:
        paragraphs = extract_paragraphs_from_file(file_path)

    raw_sents: List[str] = []
    for para in paragraphs:
        raw_sents.extend(
            split_sentences(
                para,
                fix_dash_split=cfg.fix_dash_split,
                min_length=cfg.min_length,
            )
        )

    active_rules = cfg.rules if cfg.rules is not None else DEFAULT_RULES
    compiled_rules = active_rules.compile()

    records = []
    excluded = []
    for s in raw_sents:
        label, processed, rule_source = auto_label_sentence(
            s,
            min_length=cfg.min_length,
            strip_reporting_clause=cfg.strip_reporting_clause,
            label_noun_ending_as_speech=cfg.label_noun_ending_as_speech,
            rules=active_rules,
            compiled=compiled_rules,
        )
        if label is not None:
            records.append(
                {
                    "document": processed,
                    "label": label,
                    "rule_source": rule_source,
                }
            )
        else:
            excluded.append({"document": processed or s, "rule_source": rule_source})

    if records:
        full_df = pd.DataFrame(records)
    else:
        full_df = pd.DataFrame(columns=["document", "label", "rule_source"])

    before_dedup = len(full_df)
    if cfg.deduplicate and not full_df.empty:
        full_df = full_df.drop_duplicates(subset=["document"]).reset_index(drop=True)
    duplicates_removed = before_dedup - len(full_df)

    excluded_df = (
        pd.DataFrame(excluded)
        if excluded
        else pd.DataFrame(columns=["document", "rule_source"])
    )

    train_df, test_df = resplit_dataset(full_df, cfg.test_size, cfg.seed)

    return DatasetBundle(
        source_path=str(file_path),
        paragraph_count=len(paragraphs),
        raw_sentence_count=len(raw_sents),
        duplicates_removed=duplicates_removed,
        full_df=full_df,
        excluded_df=excluded_df,
        train_df=train_df,
        test_df=test_df,
        config=cfg,
    )
