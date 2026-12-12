"""Unit tests for 3-class preprocessing, line unwrapping, rules, and rule-based inference."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.core.inference import StyleClassifier
from app.core.preprocessing import (
    PreprocessConfig,
    auto_label_sentence,
    load_and_preprocess,
    split_sentences,
    unwrap_broken_lines,
)
from app.core.rules import (
    ClassificationRules,
    load_rules,
    parse_token_list,
    save_rules,
)


class TestPreprocessing(unittest.TestCase):
    def test_em_dash_split_fix(self) -> None:
        text = "그것은 아주 오래전의 일이 되었지요.—이렇게 말하며 그는 이야기를 끝냈다."
        fixed = split_sentences(text, fix_dash_split=True, min_length=5)
        self.assertEqual(len(fixed), 2)
        self.assertEqual(fixed[0], "그것은 아주 오래전의 일이 되었지요.")
        self.assertEqual(fixed[1], "이렇게 말하며 그는 이야기를 끝냈다.")

        orig = split_sentences(text, fix_dash_split=False, min_length=5)
        self.assertEqual(len(orig), 1)

    def test_unwrap_long_sentence_and_preserve_headings(self) -> None:
        wrapped_txt = (
            "제1장\n"
            "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를\n"
            "올려다보았다.\n\n"
            "정거장 대합실의 풍경\n"
            "어느 날 저녁, 그는 창밖을 바라보며\n"
            "깊은 생각에 잠겼다.\n"
        )
        unwrapped = unwrap_broken_lines(wrapped_txt)
        self.assertEqual(
            unwrapped,
            [
                "제1장",
                "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를 올려다보았다.",
                "정거장 대합실의 풍경",
                "어느 날 저녁, 그는 창밖을 바라보며 깊은 생각에 잠겼다.",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wrapped.txt"
            p.write_text(wrapped_txt, encoding="utf-8")
            bundle = load_and_preprocess(p, PreprocessConfig(min_length=2))
            self.assertEqual(bundle.narration_count, 2)
            self.assertEqual(bundle.non_sentence_count, 2)
            self.assertEqual(bundle.speech_count, 0)

    def test_numbered_heading_and_initials_not_split(self) -> None:
        self.assertEqual(split_sentences("1. 서론", min_length=1), ["1. 서론"])
        self.assertEqual(
            split_sentences("W. G. 제발트는 조용히 말했다.", min_length=1),
            ["W. G. 제발트는 조용히 말했다."],
        )

    def test_auto_label_reporting_clause(self) -> None:
        sent = "나는 여기서 오래 기다렸어, 라고 그가 조용히 말했다."
        label, cleaned, source = auto_label_sentence(sent)
        self.assertEqual(label, 1)
        self.assertEqual(source, "인용 전달절 제거")
        self.assertEqual(cleaned, "나는 여기서 오래 기다렸어.")

    def test_auto_label_speech_and_narration(self) -> None:
        lbl1, _, src1 = auto_label_sentence(
            "그날 저녁 우리가 나눈 이야기는 아직도 생생하게 기억나요."
        )
        self.assertEqual(lbl1, 1)
        self.assertEqual(src1, "발화 종결어미")

        lbl0, _, src0 = auto_label_sentence(
            "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를 올려다보았다."
        )
        self.assertEqual(lbl0, 0)
        self.assertEqual(src0, "서술 종결어미")

    def test_unfinished_clause_not_labeled_as_noun_phrase(self) -> None:
        lbl, _, _ = auto_label_sentence(
            "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를", min_length=1
        )
        self.assertIsNone(lbl)

    def test_load_nikl_json_bundle(self) -> None:
        sample_json = {
            "document": [
                {
                    "paragraph": [
                        {
                            "form": (
                                "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를 올려다보았다. "
                                "그날 저녁 우리가 나눈 이야기는 아직도 생생하게 기억나요. "
                                "도대체 어쩌자고 이런 곳까지 흘러들어 왔을까. "
                                "그것은 이미 오래전에 결정된 사안이다. "
                                "비가 내리던 오후, 그는 아무 말도 하지 않고 창밖만 바라보았지. "
                                "그 당시에는 나 역시 내가 누구인지 전혀 알지 못했다는 것이었다."
                            )
                        }
                    ]
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.json"
            p.write_text(json.dumps(sample_json, ensure_ascii=False), encoding="utf-8")

            bundle = load_and_preprocess(p, PreprocessConfig())
            self.assertEqual(bundle.paragraph_count, 1)
            self.assertEqual(len(bundle.full_df), 6)
            self.assertEqual(bundle.speech_count, 3)
            self.assertEqual(bundle.narration_count, 3)
            self.assertEqual(bundle.non_sentence_count, 0)

    def test_three_class_rule_based_inference(self) -> None:
        clf = StyleClassifier()
        speech_cases = [
            "그날 저녁 우리가 나눈 이야기는 아직도 생생하게 기억나요.",
            "음?",
            "음.",
            "커피?",
            "이게 정말 사실인가?",
            "벌써 다 끝났다?",
            "빨리 이쪽으로 와라.",
            "나 먼저 집에 가.",
            "이것 좀 봐",
            "아무 말도 안 하면서",
            "내일 다시 만나자고.",
            "됐어, 네 그림이나 보여줘.",
            "네 그림.",
            "여기!",
            "정말 좋은 생각.",
            "감사합니다.",
        ]
        narration_cases = [
            "그것은 이미 오래전에 결정된 사안이다.",
            "그것은 사실이 아니다.",
            "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를 올려다보았다.",
            "침묵.",
            "어둠.",
            "오늘 회의 내용을 정리함.",
            "중요한 사실임.",
        ]
        non_sentence_cases = [
            "제1장",
            "제1장. 정거장 대합실",
            "1. 서론",
            "[표 1]",
            "프롤로그",
            "목차",
            "정거장 대합실의 풍경",
            "인물 관계도",
        ]

        for item in clf.predict(speech_cases):
            self.assertEqual(
                item.label_id,
                1,
                f"Expected 발화문 for: {item.text} (got {item.label_name} / {item.source})",
            )
            self.assertEqual(item.label_name, "발화문")

        for item in clf.predict(narration_cases):
            self.assertEqual(
                item.label_id,
                0,
                f"Expected 서술문 for: {item.text} (got {item.label_name} / {item.source})",
            )
            self.assertEqual(item.label_name, "서술문")

        for item in clf.predict(non_sentence_cases):
            self.assertEqual(
                item.label_id,
                2,
                f"Expected 비문장 for: {item.text} (got {item.label_name} / {item.source})",
            )
            self.assertEqual(item.label_name, "비문장")

    def test_custom_rules_and_persistence(self) -> None:
        custom = ClassificationRules(
            heading_keywords=["부록", "특별편"],
            enable_noun_sentence_split=False,
        )
        lbl_h, _, src_h = auto_label_sentence("특별편", min_length=1, rules=custom)
        self.assertEqual(lbl_h, 2)
        self.assertEqual(src_h, "표제/항목")

        lbl_w, _, _ = auto_label_sentence("침묵.", min_length=1, rules=custom)
        self.assertIsNone(lbl_w)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "rules_config.json"
            save_rules(custom, cfg_path)
            loaded = load_rules(cfg_path)
            self.assertEqual(loaded.heading_keywords, ["부록", "특별편"])
            self.assertFalse(loaded.enable_noun_sentence_split)

        self.assertEqual(parse_token_list("다, 함, 다, 임\n음"), ["다", "함", "임", "음"])


if __name__ == "__main__":
    unittest.main()
