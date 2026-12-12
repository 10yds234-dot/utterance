"""Corpus loading, smart sentence splitting, line unwrapping, and 3-class rule labeling."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from app.core.rules import (
    DEFAULT_RULES,
    NOUN_END,
    QUESTION_MARK_END,
    QUOTED_UTT_PAT,
    REPORT_PAT,
    STRUCTURAL_HEADING_PAT,
    TERMINAL_PUNCT_END,
    TRAIL_PUNCT,
    ClassificationRules,
    CompiledRules,
)

_DEFAULT_COMPILED = DEFAULT_RULES.compile()

# Backward-compatible compiled pattern exports
INTERJECTION_PAT = _DEFAULT_COMPILED.standalone_filler_pat
SPEECH_END = _DEFAULT_COMPILED.speech_end_pat
NARR_END = _DEFAULT_COMPILED.narr_end_pat

# 문장 분리 정규식 (숫자 뒤 마침표 '1. 서론' 및 영문 이니셜 'W. G.' 내부는 분리하지 않음)
SPLIT_FIX_DASH = re.compile(r"(?<=[.?!])(?<![0-9A-Z]\.)(?:\s+|(?=[—―]))")
SPLIT_ORIGINAL = re.compile(r"(?<=[.?!])(?<![0-9A-Z]\.)\s+")

LABEL_NAMES = {0: "서술문", 1: "발화문", 2: "비문장"}

# 번호 목록(1. / 2) / (1) / ①)이지만 뒤가 완전한 서술/발화 문장인 경우를 구분하기 위한 패턴
_NUMBERED_LIST_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*\s*[.)]|[(\[]\d+[)\]]|[①-⑳]|[IVXLCDM]+\.)\s+")

# 문장 중간에서 줄바꿈되었음을 강하게 시사하는 어절 끝 패턴 (쉼표·조사·연결어미·관형형 등)
_CONTINUATION_END_PAT = re.compile(
    r"(?:[,;:]|"
    r"(?:을|를|은|는|이|가|의|에|에서|에게|으로|로|와|과|며|고|서|면|지만|는데|으나|거나|도록|"
    r"처럼|보다|부터|까지|대한|위한|통한|따른|하는|되는|있는|없는|같은|않은|않고|않아|"
    r"있어|없어|하고|하며|하여|해서|되어|돼서|인해|관해|함께|그리고|그러나|하지만|그래서|그런데)"
    r")$"
)

# 새 문단·대화의 시작을 나타내는 앞표지
_NEW_BLOCK_START_PAT = re.compile(r"""^(?:[—―•·*]\s*|-\s+|["'“‘「『])""")

# 문장 끝 종결 구두점 (줄바꿈 병합 여부 판단용)
_LINE_ENDS_SENTENCE_PAT = re.compile(r"""[.?!…~]["'”’」』)\]\s]*$""")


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


def _has_unclosed_delimiters(text: str) -> bool:
    """Return True if a line has unclosed quotes or parentheses indicating line wrap."""
    if text.count("(") > text.count(")") or text.count("[") > text.count("]"):
        return True
    if text.count("“") > text.count("”") or text.count("「") > text.count("」"):
        return True
    if text.count('"') % 2 == 1:
        return True
    return False


def _is_heading_line(line: str, compiled: CompiledRules) -> bool:
    """Return True if a line looks like a structural heading or heading keyword."""
    if compiled.heading_kw_pat is not None and compiled.heading_kw_pat.match(line):
        return True
    if STRUCTURAL_HEADING_PAT.match(line):
        return True
    return False


def _merge_wrapped_lines(lines: List[str], comp: CompiledRules) -> List[str]:
    """Merge consecutive lines/paragraphs when the previous one was cut mid-sentence."""
    if len(lines) <= 1:
        return list(lines)

    merged: List[str] = []
    current = lines[0]
    for nxt in lines[1:]:
        prev_is_complete = bool(_LINE_ENDS_SENTENCE_PAT.search(current))
        prev_is_heading = _is_heading_line(current, comp)
        next_is_heading = _is_heading_line(nxt, comp)
        next_starts_block = bool(_NEW_BLOCK_START_PAT.match(nxt))

        should_join = False
        if (
            not prev_is_complete
            and not prev_is_heading
            and not next_is_heading
            and not next_starts_block
        ):
            if (
                _CONTINUATION_END_PAT.search(current)
                or len(current) >= 24
                or _has_unclosed_delimiters(current)
            ):
                should_join = True

        if should_join:
            current = f"{current} {nxt}"
        else:
            merged.append(current)
            current = nxt

    merged.append(current)
    return merged


def unwrap_broken_lines(
    text: str,
    *,
    rules: Optional[ClassificationRules] = None,
    compiled: Optional[CompiledRules] = None,
) -> List[str]:
    """Rejoin long sentences broken mid-sentence by hard line wraps while preserving
    blank-line paragraph breaks and standalone headings."""
    if not text or not text.strip():
        return []

    active_rules = rules if rules is not None else DEFAULT_RULES
    comp = (
        compiled
        if compiled is not None
        else (_DEFAULT_COMPILED if rules is None else active_rules.compile())
    )

    blocks = re.split(r"\r?\n[ \t]*\r?\n+", text.strip())
    merged_paragraphs: List[str] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        merged_paragraphs.extend(_merge_wrapped_lines(lines, comp))

    return merged_paragraphs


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
    unwrap_lines: bool = True
    strip_reporting_clause: bool = True
    label_noun_ending_as_speech: bool = True
    deduplicate: bool = True
    rules: Optional[ClassificationRules] = field(default=None)


@dataclass
class DatasetBundle:
    source_path: str
    paragraph_count: int
    raw_sentence_count: int
    duplicates_removed: int
    full_df: pd.DataFrame
    excluded_df: pd.DataFrame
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
    unwrap_lines: bool = True,
    min_length: int = 1,
    rules: Optional[ClassificationRules] = None,
    compiled: Optional[CompiledRules] = None,
) -> List[str]:
    """Split a paragraph or block of text into clean Korean sentences."""
    if not text or not text.strip():
        return []

    splitter = SPLIT_FIX_DASH if fix_dash_split else SPLIT_ORIGINAL
    if unwrap_lines:
        lines = unwrap_broken_lines(text, rules=rules, compiled=compiled)
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    results: List[str] = []
    for line in lines:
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
    """Classify a line/sentence into 서술문(0), 발화문(1), 비문장(2), or None.

    4-stage priority:
      1단계. 표제 · 번호 항목 -> 비문장(2)
      2단계. 발화 신호 (인용 전달절 제거 · 단독 추임새 · 물음표 의문문 · 합쇼체/발화 종결어미) -> 발화문(1)
      3단계. 서술 종결어미(~다 등) -> 서술문(0)
      4단계. 나머지 명사·단어 종결 구분:
             - 문장부호 없음 (짧은 표제/명사구) -> 비문장(2)
             - 문장부호 있음 + 따옴표/대화 단서 -> 발화문(1)
             - 문장부호 있음 + 일반 단어/명사형 -> 서술문(0)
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
    use_noun_split = (
        active_rules.enable_noun_sentence_split
        if label_noun_ending_as_speech is None
        else label_noun_ending_as_speech
    )

    s = sentence.lstrip("—―- ").strip()
    if len(s) < min_length:
        return None, s, "길이 미만"

    # [1단계] 장/절 표제 · 번호 항목 · 표제 키워드 -> 비문장(2)
    if active_rules.enable_non_sentence:
        if comp.heading_kw_pat is not None and comp.heading_kw_pat.match(s):
            return 2, s, "표제/항목"
        if STRUCTURAL_HEADING_PAT.match(s):
            is_numbered_sentence = _NUMBERED_LIST_PREFIX.match(s) and (
                QUESTION_MARK_END.search(s)
                or _ends_with_hapsyo_nida(s)
                or (comp.speech_end_pat is not None and comp.speech_end_pat.search(s))
                or (comp.narr_end_pat is not None and comp.narr_end_pat.search(s))
            )
            if not is_numbered_sentence:
                return 2, s, "표제/항목"

    # [2단계] 발화 신호 (인용 전달절 · 단독 추임새 · 의문문 · 합쇼체/발화 종결어미) -> 발화문(1)
    if use_report and REPORT_PAT.search(s):
        cleaned = REPORT_PAT.sub("", s).rstrip(", ").strip()
        if len(cleaned) >= min_length:
            if cleaned[-1] not in ".?!":
                cleaned += "."
            return 1, cleaned, "인용 전달절 제거"
        return None, cleaned, "전달절 제거 후 길이 미만"

    if comp.standalone_filler_pat is not None and comp.standalone_filler_pat.match(s):
        return 1, s, "추임새/대화 표현"

    if active_rules.enable_question_mark and QUESTION_MARK_END.search(s):
        return 1, s, "의문문"

    if _ends_with_hapsyo_nida(s) or (
        comp.speech_end_pat is not None and comp.speech_end_pat.search(s)
    ):
        return 1, s, "발화 종결어미"

    # [3단계] 서술문 종결어미(기본 ~다) -> 서술문(0)
    if comp.narr_end_pat is not None and comp.narr_end_pat.search(s):
        return 0, s, "서술 종결어미"

    # [4단계] 나머지 명사 · 단어 종결 구분
    if NOUN_END.search(s):
        has_terminal_punct = bool(TERMINAL_PUNCT_END.search(s))
        is_quoted = bool(QUOTED_UTT_PAT.match(s))

        if use_noun_split and (
            is_quoted
            or (
                has_terminal_punct
                and comp.dialogue_cue_pat is not None
                and comp.dialogue_cue_pat.search(s)
            )
        ):
            return 1, s, "대화·구어 명사 종결"

        if active_rules.enable_non_sentence and not has_terminal_punct:
            # 조사/연결어미/쉼표로 끝나는 미완결 절이나 지나치게 긴 절은 표제/명사구로 오분류하지 않음
            if len(s) <= 45 and not _CONTINUATION_END_PAT.search(s):
                return 2, s, "문장부호 없는 명사구"

        if use_noun_split and has_terminal_punct:
            return 0, s, "단어/명사형 서술문"

    return None, s, "미분류"


def extract_paragraphs_from_file(
    path: str | Path,
    *,
    unwrap_lines: bool = True,
    rules: Optional[ClassificationRules] = None,
    compiled: Optional[CompiledRules] = None,
) -> List[str]:
    """Extract paragraphs from NIKL JSON, generic JSON, or plain text file."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        active_rules = rules if rules is not None else DEFAULT_RULES
        comp = (
            compiled
            if compiled is not None
            else (_DEFAULT_COMPILED if rules is None else active_rules.compile())
        )

        # NIKL / WARW corpus format: data["document"][*]["paragraph"][*]["form"]
        if isinstance(data, dict) and "document" in data:
            paragraphs: List[str] = []
            for doc in data["document"]:
                doc_paras = [
                    str(para.get("form", "")).strip()
                    for para in doc.get("paragraph", [])
                    if str(para.get("form", "")).strip()
                ]
                if unwrap_lines:
                    doc_paras = _merge_wrapped_lines(doc_paras, comp)
                paragraphs.extend(doc_paras)
            return paragraphs

        # Generic list of strings or dicts
        if isinstance(data, list):
            paragraphs = []
            for item in data:
                if isinstance(item, str) and item.strip():
                    paragraphs.append(item.strip())
                elif isinstance(item, dict):
                    val = item.get("form") or item.get("document") or item.get("text")
                    if val and str(val).strip():
                        paragraphs.append(str(val).strip())
            return _merge_wrapped_lines(paragraphs, comp) if unwrap_lines else paragraphs

        raise ValueError(
            "지원하지 않는 JSON 구조입니다. 'document -> paragraph -> form' 형식이나 문장 목록이어야 합니다."
        )

    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8")
        if unwrap_lines:
            return unwrap_broken_lines(content, rules=rules, compiled=compiled)
        return [line.strip() for line in content.splitlines() if line.strip()]

    raise ValueError(f"지원하지 않는 파일 형식입니다: {suffix}")


def load_and_preprocess(
    path: str | Path,
    config: Optional[PreprocessConfig] = None,
) -> DatasetBundle:
    """Load a JSON, TXT, or CSV dataset and classify all extracted sentences."""
    cfg = config or PreprocessConfig()
    file_path = Path(path)
    active_rules = cfg.rules if cfg.rules is not None else DEFAULT_RULES
    compiled_rules = active_rules.compile()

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
            return DatasetBundle(
                source_path=str(file_path),
                paragraph_count=len(df),
                raw_sentence_count=before_dedup,
                duplicates_removed=before_dedup - len(work),
                full_df=work,
                excluded_df=pd.DataFrame(columns=["document", "rule_source"]),
                config=cfg,
            )

        paragraphs = df[text_col].dropna().astype(str).tolist()
    else:
        paragraphs = extract_paragraphs_from_file(
            file_path,
            unwrap_lines=cfg.unwrap_lines,
            rules=active_rules,
            compiled=compiled_rules,
        )

    raw_sents: List[str] = []
    for para in paragraphs:
        raw_sents.extend(
            split_sentences(
                para,
                fix_dash_split=cfg.fix_dash_split,
                unwrap_lines=cfg.unwrap_lines,
                min_length=cfg.min_length,
                rules=active_rules,
                compiled=compiled_rules,
            )
        )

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

    return DatasetBundle(
        source_path=str(file_path),
        paragraph_count=len(paragraphs),
        raw_sentence_count=len(raw_sents),
        duplicates_removed=duplicates_removed,
        full_df=full_df,
        excluded_df=excluded_df,
        config=cfg,
    )
