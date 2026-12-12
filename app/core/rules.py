"""Configurable rule definitions, compilation, and JSON persistence."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Pattern

from app.core.paths import get_rules_config_path

TRAIL_PUNCT = r"""[.?!…~"'”’)\]\s]*$"""
QUESTION_MARK_END = re.compile(r"""\?["'”’)\]\s]*$""")
NOUN_END = re.compile(r"[가-힣]" + TRAIL_PUNCT)

_REPEATABLE_INTERJECTIONS = {"음", "으음", "흠", "응", "어", "아", "오", "와", "우와", "에", "하"}

DEFAULT_REPORTING_VERBS: List[str] = [
    "말했다", "말했어요", "말했지요", "대답했다", "물었다", "덧붙였다",
    "시작했다", "이었다", "이어 갔다", "계속했다", "끝냈다", "속삭였다", "소리쳤다",
]

DEFAULT_INTERJECTIONS: List[str] = [
    "음", "으음", "흠", "응", "어", "아", "오", "와", "우와",
    "에", "에이", "에구", "어휴", "아휴", "어머", "어머나",
    "아이고", "아이구", "아이참", "글쎄", "글쎄요", "그래", "그래요",
    "아니", "아니요", "네", "예", "여보세요", "잠깐", "잠깐만",
    "잠시만", "저기", "저기요", "있잖아", "있잖아요", "뭐", "왜",
    "어디", "누구", "언제", "정말", "진짜", "설마", "물론",
    "그만", "제발", "미안", "안녕", "앗", "헉", "헐", "휴",
    "후", "하", "아하", "어라", "잉", "엥", "참", "자", "저", "야", "얘", "어이",
]

DEFAULT_SPEECH_ENDINGS: List[str] = [
    # 기본 발화 종결어미 (해요체·해체·하게체·하오체 등)
    "요", "지요", "죠", "까", "나요", "어", "아", "지",
    "단다", "란다", "구나", "더구나", "군", "네", "야",
    "래", "대", "걸", "게", "세", "소", "오", "니",
    # 추가 구어·명령·청유·연결 종결 (~라, ~가, ~봐, ~면서, ~고, ~줘 등)
    "라", "가", "봐", "면서", "고", "줘",
    "와", "해", "돼", "자", "마", "놔", "둬", "써", "서",
    "켜", "펴", "쳐", "져", "셔", "려", "벼", "내", "채",
    "배", "새", "깨", "빼", "떼", "데", "메", "헤", "예",
    "냐", "나", "구", "쇼", "시오", "십쇼",
    "거든", "잖아", "는데", "은데", "던데", "길래",
    "려고", "려구", "는지", "은지", "던가", "는가", "은가", "인가",
]

DEFAULT_NARRATION_ENDINGS: List[str] = ["다"]


def parse_token_list(raw: str) -> List[str]:
    """Parse a comma- or newline-separated user input string into unique tokens."""
    seen = set()
    tokens: List[str] = []
    for part in re.split(r"[,\n]+", raw):
        tok = part.strip()
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens


def format_token_list(tokens: List[str]) -> str:
    """Format a token list as a clean comma-separated string for UI editing."""
    return ", ".join(tokens)


@dataclass
class CompiledRules:
    report_pat: Optional[Pattern[str]]
    interjection_pat: Optional[Pattern[str]]
    speech_end_pat: Optional[Pattern[str]]
    narr_end_pat: Optional[Pattern[str]]


@dataclass
class ClassificationRules:
    """User-editable rules governing rule-based inference and data auto-labeling."""

    enable_reporting_clause: bool = True
    enable_interjection: bool = True
    enable_question_mark: bool = True
    enable_hapsyo_nida: bool = True
    enable_noun_ending_as_speech: bool = True

    reporting_verbs: List[str] = field(default_factory=lambda: list(DEFAULT_REPORTING_VERBS))
    interjections: List[str] = field(default_factory=lambda: list(DEFAULT_INTERJECTIONS))
    speech_endings: List[str] = field(default_factory=lambda: list(DEFAULT_SPEECH_ENDINGS))
    narration_endings: List[str] = field(default_factory=lambda: list(DEFAULT_NARRATION_ENDINGS))

    def compile(self) -> CompiledRules:
        """Compile token lists safely into regex patterns (longest-first, escaped)."""
        report_pat: Optional[Pattern[str]] = None
        verbs = [v.strip() for v in self.reporting_verbs if v.strip()]
        if verbs:
            verb_alts = [
                r"\s*".join(re.escape(part) for part in v.split())
                for v in sorted(set(verbs), key=len, reverse=True)
            ]
            report_pat = re.compile(
                r",?\s*(?:이)?(?:라고|하고)\s+[^.?!]{1,70}(?:"
                + "|".join(verb_alts)
                + r")"
                + TRAIL_PUNCT
            )

        interjection_pat: Optional[Pattern[str]] = None
        interjs = [w.strip() for w in self.interjections if w.strip()]
        if interjs:
            interj_alts = []
            for w in sorted(set(interjs), key=len, reverse=True):
                esc = re.escape(w)
                if w in _REPEATABLE_INTERJECTIONS:
                    esc += "+"
                interj_alts.append(esc)
            interjection_pat = re.compile(
                r"""^["'“‘(\[\s]*(?:"""
                + "|".join(interj_alts)
                + r""")"""
                + TRAIL_PUNCT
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
            report_pat=report_pat,
            interjection_pat=interjection_pat,
            speech_end_pat=speech_end_pat,
            narr_end_pat=narr_end_pat,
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
                cleaned = [str(x).strip() for x in val if str(x).strip()]
                return cleaned
            return list(fallback)

        return cls(
            enable_reporting_clause=_bool("enable_reporting_clause", defaults.enable_reporting_clause),
            enable_interjection=_bool("enable_interjection", defaults.enable_interjection),
            enable_question_mark=_bool("enable_question_mark", defaults.enable_question_mark),
            enable_hapsyo_nida=_bool("enable_hapsyo_nida", defaults.enable_hapsyo_nida),
            enable_noun_ending_as_speech=_bool(
                "enable_noun_ending_as_speech", defaults.enable_noun_ending_as_speech
            ),
            reporting_verbs=_list("reporting_verbs", defaults.reporting_verbs),
            interjections=_list("interjections", defaults.interjections),
            speech_endings=_list("speech_endings", defaults.speech_endings),
            narration_endings=_list("narration_endings", defaults.narration_endings),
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
