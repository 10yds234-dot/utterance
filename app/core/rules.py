"""Streamlined 4-stage 3-class rule definitions (서술문/발화문/비문장) and persistence."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Pattern

from app.core.paths import get_rules_config_path

TRAIL_PUNCT = r"""[.?!…~"'”’)\]\s]*$"""
TERMINAL_PUNCT_END = re.compile(r"""[.!…~]["'”’)\]\s]*$""")
QUESTION_MARK_END = re.compile(r"""\?["'”’)\]\s]*$""")
QUOTED_UTT_PAT = re.compile(r"""^\s*["'“‘「『].+["'”’」』]\s*$""")
NOUN_END = re.compile(r"[가-힣]" + TRAIL_PUNCT)

# 인용 전달절 기본 내장 패턴 (제거 후 발화문으로 분류)
REPORT_PAT = re.compile(
    r",?\s*(?:이)?(?:라고|하고)\s+[^.?!]{1,70}"
    r"(?:말했다|말했어요|말했지요|대답했다|물었다|덧붙였다|시작했다|이었다|"
    r"이어\s*갔다|계속했다|끝냈다|속삭였다|소리쳤다)"
    + TRAIL_PUNCT
)

# 장/절 번호, 번호 항목, 대괄호/꺾쇠 표제, 기호/숫자 단독 줄 등 구조적 비문장 패턴
STRUCTURAL_HEADING_PAT = re.compile(
    r"(?:"
    r"^제\s*\d+\s*(?:장|절|부|편|화|과|권)(?:\b|[\s.:·\-]|$)"
    r"|^(?:Chapter|Part|Section|Act|Scene)\s*\d+(?:\b|[\s.:·\-]|$)"
    r"|^\d+(?:\.\d+)*\s*[.)]\s+\S+"
    r"|^[(\[]\d+[)\]]\s+\S+"
    r"|^[①-⑳]\s*\S+"
    r"|^[IVXLCDM]+\.\s+\S+"
    r"|^[\[<【《〈][^\]>】》〉]{1,60}[\]>】》〉]\s*$"
    r"|^[^가-힣a-zA-Z]+$"
    r")",
    re.IGNORECASE,
)

# 반복 발음 허용 감탄사 (예: 음..., 응응, 하하)
_REPEATABLE_FILLERS = {"음", "으음", "흠", "응", "어", "아", "오", "와", "우와", "에", "하"}

# 단독(문장부호 없음)일 때는 표제/명사구로 남기고, 문장부호와 함께 쓰일 때 대화 단서로 작동하는 단어
_REQUIRE_PUNCT_WHEN_BARE = {
    "내", "우리", "제", "저희", "너희", "당신", "자네",
    "이거", "저거", "그거", "이것", "저것", "그것",
    "무슨", "최고", "부탁", "엄마", "아빠", "선생님", "형", "누나", "오빠", "언니", "여보",
}

DEFAULT_HEADING_KEYWORDS: List[str] = [
    "프롤로그", "에필로그", "목차", "차례", "서문", "서론", "본론", "결론",
    "맺음말", "들어가는 말", "나가는 말", "참고문헌", "부록", "색인",
    "해설", "작가의 말", "옮긴이의 말", "등장인물", "인물 소개", "인물 관계도",
    "개요", "요약",
]

DEFAULT_SPEECH_ENDINGS: List[str] = [
    # 기본 발화 종결어미 (해요체·해체·하게체·하오체)
    "요", "지요", "죠", "까", "나요", "어", "아", "지",
    "단다", "란다", "구나", "더구나", "군", "네", "야",
    "래", "대", "걸", "게", "세", "소", "오", "니",
    # 구어·명령·청유·연결 종결 및 축약형 (~라, ~가, ~봐, ~면서, ~고, ~줘 등)
    "라", "가", "봐", "면서", "고", "줘",
    "와", "해", "돼", "자", "마", "놔", "둬", "써", "서",
    "켜", "펴", "쳐", "져", "셔", "려", "벼", "내", "채",
    "배", "새", "깨", "빼", "떼", "데", "메", "헤", "예",
    "냐", "나", "구", "쇼", "시오", "십쇼",
    "거든", "잖아", "는데", "은데", "던데", "길래",
    "려고", "려구", "는지", "은지", "던가", "는가", "은가", "인가",
]

DEFAULT_NARRATION_ENDINGS: List[str] = ["다"]

# 통합 추임새 · 대화 단서 목록 (중복 제거)
DEFAULT_DIALOGUE_CUES: List[str] = [
    # 단독 추임새 · 감탄사 · 응답어
    "음", "으음", "흠", "응", "어", "아", "오", "와", "우와",
    "에", "에이", "에구", "어휴", "아휴", "어머", "어머나",
    "아이고", "아이구", "아이참", "글쎄", "글쎄요", "그래", "그래요",
    "아니", "아니요", "네", "예", "여보세요", "잠깐", "잠깐만",
    "잠시만", "저기", "저기요", "있잖아", "있잖아요", "뭐", "왜",
    "어디", "누구", "언제", "정말", "진짜", "설마", "물론",
    "그만", "제발", "안녕", "미안", "고마워", "앗", "헉", "헐",
    "휴", "후", "하", "아하", "어라", "잉", "엥", "참", "자", "저", "야", "얘", "어이",
    # 대화 · 호칭 · 지시 단서 (명사 종결 문장에서 발화문 판별)
    "너", "너희", "당신", "자네", "내", "우리", "제", "저희",
    "여기", "거기", "이거", "저거", "그거", "이것", "저것", "그것",
    "무슨", "최고", "아무것도", "천만에",
    "엄마", "아빠", "선생님", "형", "누나", "오빠", "언니", "여보",
    "부탁", "빨리", "어서", "혹시",
]


def parse_token_list(raw: str) -> List[str]:
    """Parse a comma- or newline-separated string into unique tokens."""
    seen = set()
    tokens: List[str] = []
    for part in re.split(r"[,\n]+", raw):
        tok = part.strip()
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens


def format_token_list(tokens: List[str]) -> str:
    """Format a token list as a clean comma-separated string."""
    return ", ".join(tokens)


@dataclass
class CompiledRules:
    heading_kw_pat: Optional[Pattern[str]]
    standalone_filler_pat: Optional[Pattern[str]]
    speech_end_pat: Optional[Pattern[str]]
    narr_end_pat: Optional[Pattern[str]]
    dialogue_cue_pat: Optional[Pattern[str]]


@dataclass
class ClassificationRules:
    """Simplified 4-toggle, 4-list rule configuration."""

    enable_non_sentence: bool = True
    enable_reporting_clause: bool = True
    enable_question_mark: bool = True
    enable_noun_sentence_split: bool = True

    speech_endings: List[str] = field(default_factory=lambda: list(DEFAULT_SPEECH_ENDINGS))
    narration_endings: List[str] = field(default_factory=lambda: list(DEFAULT_NARRATION_ENDINGS))
    dialogue_cues: List[str] = field(default_factory=lambda: list(DEFAULT_DIALOGUE_CUES))
    heading_keywords: List[str] = field(default_factory=lambda: list(DEFAULT_HEADING_KEYWORDS))

    def compile(self) -> CompiledRules:
        """Compile token lists safely into regex patterns."""
        heading_kw_pat: Optional[Pattern[str]] = None
        h_kws = [k.strip() for k in self.heading_keywords if k.strip()]
        if h_kws:
            kw_alts = [
                r"\s*".join(re.escape(part) for part in k.split())
                for k in sorted(set(h_kws), key=len, reverse=True)
            ]
            heading_kw_pat = re.compile(
                r"""^[\[<【《〈\s]*(?:""" + "|".join(kw_alts) + r""")[\]>】》〉.:·\s]*$"""
            )

        cues = [c.strip() for c in self.dialogue_cues if c.strip()]
        standalone_filler_pat: Optional[Pattern[str]] = None
        dialogue_cue_pat: Optional[Pattern[str]] = None
        if cues:
            filler_words = [c for c in cues if c not in _REQUIRE_PUNCT_WHEN_BARE]
            if filler_words:
                filler_alts = []
                for w in sorted(set(filler_words), key=len, reverse=True):
                    esc = re.escape(w)
                    if w in _REPEATABLE_FILLERS:
                        esc += "+"
                    filler_alts.append(esc)
                standalone_filler_pat = re.compile(
                    r"""^["'“‘(\[\s]*(?:""" + "|".join(filler_alts) + r""")""" + TRAIL_PUNCT
                )

            cue_alts = [re.escape(c) for c in sorted(set(cues), key=len, reverse=True)]
            dialogue_cue_pat = re.compile(
                r"""(?:^|[\s"'“‘「『(\[,])(?:"""
                + "|".join(cue_alts)
                + r""")(?=[\s,.?!…~"'”’」』)\]]|$)"""
            )

        speech_end_pat: Optional[Pattern[str]] = None
        sp_ends = [e.strip() for e in self.speech_endings if e.strip()]
        if sp_ends:
            sp_alts = [re.escape(e) for e in sorted(set(sp_ends), key=len, reverse=True)]
            speech_end_pat = re.compile(r"(?:" + "|".join(sp_alts) + r")" + TRAIL_PUNCT)

        narr_end_pat: Optional[Pattern[str]] = None
        na_ends = [e.strip() for e in self.narration_endings if e.strip()]
        if na_ends:
            na_alts = [re.escape(e) for e in sorted(set(na_ends), key=len, reverse=True)]
            narr_end_pat = re.compile(r"(?:" + "|".join(na_alts) + r")" + TRAIL_PUNCT)

        return CompiledRules(
            heading_kw_pat=heading_kw_pat,
            standalone_filler_pat=standalone_filler_pat,
            speech_end_pat=speech_end_pat,
            narr_end_pat=narr_end_pat,
            dialogue_cue_pat=dialogue_cue_pat,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ClassificationRules":
        defaults = cls()
        if not isinstance(data, dict):
            return defaults

        def _bool(key: str, fallback: bool) -> bool:
            val = data.get(key, fallback)
            return bool(val) if isinstance(val, bool) else fallback

        def _list(key: str, fallback: List[str]) -> List[str]:
            val = data.get(key)
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            return list(fallback)

        # Graceful migration from older config files
        merged_cues = _list("dialogue_cues", defaults.dialogue_cues)
        if "interjections" in data and isinstance(data["interjections"], list):
            seen = set(merged_cues)
            for item in data["interjections"]:
                s = str(item).strip()
                if s and s not in seen:
                    seen.add(s)
                    merged_cues.append(s)

        non_sent_default = _bool(
            "enable_heading_non_sentence", defaults.enable_non_sentence
        )
        noun_split_default = _bool(
            "enable_word_narration", defaults.enable_noun_sentence_split
        )

        return cls(
            enable_non_sentence=_bool("enable_non_sentence", non_sent_default),
            enable_reporting_clause=_bool("enable_reporting_clause", defaults.enable_reporting_clause),
            enable_question_mark=_bool("enable_question_mark", defaults.enable_question_mark),
            enable_noun_sentence_split=_bool("enable_noun_sentence_split", noun_split_default),
            speech_endings=_list("speech_endings", defaults.speech_endings),
            narration_endings=_list("narration_endings", defaults.narration_endings),
            dialogue_cues=merged_cues,
            heading_keywords=_list("heading_keywords", defaults.heading_keywords),
        )


DEFAULT_RULES = ClassificationRules()


def load_rules(path: Optional[Path] = None) -> ClassificationRules:
    """Load saved user rules from JSON, falling back cleanly to defaults."""
    target = path or get_rules_config_path()
    if not target.exists():
        return ClassificationRules()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return ClassificationRules.from_dict(raw)
    except Exception:
        return ClassificationRules()


def save_rules(rules: ClassificationRules, path: Optional[Path] = None) -> Path:
    """Persist user rules to JSON and return the saved file path."""
    target = path or get_rules_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(rules.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target
