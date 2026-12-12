"""Corpus loading, sentence splitting, and rule-based auto-labeling.

Implements the pipeline from utterance.py with optional fix for missing spaces
before em-dashes (e.g. '되었지요.—이렇게') noted in the original error analysis.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

# 문장 끝 구두점/말줄임/따옴표 패턴
TRAIL_PUNCT = r"""[.?!…~"'”’)\]\s]*$"""

# 1. 인용 전달절 패턴 (제거 후 발화문으로 라벨링)
REPORT_PAT = re.compile(
    r",?\s*(?:이)?(?:라고|하고)\s+[^.?!]{1,70}"
    r"(?:말했다|말했어요|말했지요|대답했다|물었다|덧붙였다|시작했다|이었다|"
    r"이어\s*갔다|계속했다|끝냈다|속삭였다|소리쳤다)[.?!…~\"'”’)\]]?$"
)

# 2. 물음표 의문문 패턴
QUESTION_MARK_END = re.compile(r"""\?["'”’)\]\s]*$""")

# 3. 단독 추임새 · 감탄사 패턴 (예: 음?, 음., 흠..., 응, 어, 글쎄, 어머, 아이고 등)
INTERJECTION_PAT = re.compile(
    r"""^["'“‘(\[\s]*(?:"""
    r"음+|으음+|흠+|응+|어+|아+|오+|와+|우와+|에+|에이+|에구+|어휴+|아휴+|"
    r"어머나?|아이고|아이구|아이참|글쎄요?|그래요?|아니요?|네|예|"
    r"여보세요|잠깐만?|잠시만|저기요?|있잖아요?|뭐|왜|어디|누구|언제|"
    r"정말|진짜|설마|물론|그만|제발|미안|안녕|앗|헉|헐|휴|후|하+|"
    r"아하|어라|잉|엥|참|자|저|야|얘|어이"
    r""")""" + TRAIL_PUNCT
)

# 4. 발화문(해요체·합쇼체·해체·하게체·축약 구어체·연결 종결 등) 종결 패턴 — 서술문보다 먼저 검사
SPEECH_END = re.compile(
    r"(?:"
    # 기존 기본 종결어미 + 구어/의문/연결 종결
    r"요|지요|죠|까|나요|어|아|지|단다|란다|구나|더구나|군|네|야|래|대|걸|게|세|소|오|니|"
    # 사용자 추가 요청 종결어미 (~라, ~가, ~봐, ~면서, ~고, ~줘 등)
    r"라|가|봐|면서|고|줘|"
    # 축약 해체 · 명령 · 청유 · 구어 종결어미 (보여줘/해/돼/와/자/마/냐/나/거든/잖아/는데 등)
    r"와|해|돼|자|마|놔|둬|써|서|켜|펴|쳐|져|셔|려|벼|내|채|배|새|깨|빼|떼|데|메|헤|예|"
    r"냐|나|구|쇼|시오|십쇼|거든|잖아|는데|은데|던데|길래|려고|려구|는지|은지|던가|는가|은가|인가"
    r")" + TRAIL_PUNCT
)

# 5. 서술문(해라체 평서문) 종결 패턴
NARR_END = re.compile(r"다" + TRAIL_PUNCT)

# 6. 한국어 명사/체언 종결 패턴 (서술문 '~다' 제외 후 검사)
NOUN_END = re.compile(r"[가-힣]" + TRAIL_PUNCT)

# 문장 분리 정규식
SPLIT_FIX_DASH = re.compile(r"(?<=[.?!])(?:\s+|(?=[—―]))")
SPLIT_ORIGINAL = re.compile(r"(?<=[.?!])\s+")

LABEL_NAMES = {0: "서술문", 1: "발화문"}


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
    def speech_ratio(self) -> float:
        if self.full_df.empty:
            return 0.0
        return float(self.full_df["label"].mean())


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
    strip_reporting_clause: bool = True,
    label_noun_ending_as_speech: bool = True,
) -> Tuple[Optional[int], str, str]:
    """Classify a single sentence using the heuristic rules.

    Returns:
        (label, processed_sentence, rule_source)
        where label is 1 (발화문), 0 (서술문), or None (미분류).
    """
    s = sentence.lstrip("—―- ").strip()
    if len(s) < min_length:
        return None, s, "길이 미만"

    # (1) 인용 전달절이 붙은 문장 -> 전달절 제거 후 발화문(1)
    if strip_reporting_clause and REPORT_PAT.search(s):
        cleaned = REPORT_PAT.sub("", s).rstrip(", ").strip()
        if len(cleaned) >= min_length:
            if cleaned[-1] not in ".?!":
                cleaned += "."
            return 1, cleaned, "인용 전달절 제거"
        return None, cleaned, "전달절 제거 후 길이 미만"

    # (2) 단독 추임새 · 감탄사 (예: 음?, 음., 흠..., 응, 글쎄 등) -> 발화문(1)
    if INTERJECTION_PAT.match(s):
        return 1, s, "추임새/감탄사"

    # (3) 물음표(?)로 끝나는 의문문 -> 발화문(1)
    if QUESTION_MARK_END.search(s):
        return 1, s, "의문문"

    # (4) 합쇼체(-습니다/-ㅂ니다) 및 확장 발화 종결어미 -> 발화문(1)
    if _ends_with_hapsyo_nida(s) or SPEECH_END.search(s):
        return 1, s, "발화 종결어미"

    # (5) 서술문(해라체 평서문 ~다) -> 서술문(0)
    if NARR_END.search(s):
        return 0, s, "서술 종결어미"

    # (6) 서술문(~다)이 아닌 한국어 명사/체언 종결 문장 -> 발화문(1)
    if label_noun_ending_as_speech and NOUN_END.search(s):
        return 1, s, "명사/체언 종결"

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

    records = []
    excluded = []
    for s in raw_sents:
        label, processed, rule_source = auto_label_sentence(
            s,
            min_length=cfg.min_length,
            strip_reporting_clause=cfg.strip_reporting_clause,
            label_noun_ending_as_speech=cfg.label_noun_ending_as_speech,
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
