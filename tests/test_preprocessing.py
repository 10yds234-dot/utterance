"""Unit tests for preprocessing, auto-labeling, and rule-based inference."""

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

            bundle = load_and_preprocess(p, PreprocessConfig(test_size=0.34, seed=42))
            self.assertEqual(bundle.paragraph_count, 1)
            self.assertEqual(len(bundle.full_df), 6)
            self.assertEqual(bundle.speech_count, 3)
            self.assertEqual(bundle.narration_count, 3)
            self.assertEqual(len(bundle.train_df) + len(bundle.test_df), 6)

    def test_rule_based_inference(self) -> None:
        clf = StyleClassifier()
        speech_cases = [
            "그날 저녁 우리가 나눈 이야기는 아직도 생생하게 기억나요.",
            "음?",
            "음.",
            "이게 정말 사실인가?",
            "벌써 다 끝났다?",
            "빨리 이쪽으로 와라.",
            "나 먼저 집에 가.",
            "이것 좀 봐",
            "아무 말도 안 하면서",
            "내일 다시 만나자고.",
            "됐어, 네 그림이나 보여줘.",
            "정말 좋은 생각.",
            "네 그림.",
            "감사합니다.",
        ]
        narration_cases = [
            "그것은 이미 오래전에 결정된 사안이다.",
            "그것은 사실이 아니다.",
            "나는 어두운 정거장 대합실에 앉아 오랫동안 시계를 올려다보았다.",
        ]

        speech_items = clf.predict(speech_cases)
        for item in speech_items:
            self.assertEqual(item.label_id, 1, f"Expected 발화문 for: {item.text}")
            self.assertEqual(item.label_name, "발화문", f"Unexpected label for: {item.text}")

        narr_items = clf.predict(narration_cases)
        for item in narr_items:
            self.assertEqual(item.label_id, 0, f"Expected 서술문 for: {item.text}")
            self.assertEqual(item.label_name, "서술문", f"Unexpected label for: {item.text}")

    def test_custom_rules_and_persistence(self) -> None:
        custom = ClassificationRules(
            narration_endings=["다", "함", "임"],
            enable_noun_ending_as_speech=False,
        )
        # '함.' should now classify as 서술문(0)
        lbl, _, src = auto_label_sentence("오늘 회의 내용을 정리함.", min_length=1, rules=custom)
        self.assertEqual(lbl, 0)
        self.assertEqual(src, "서술 종결어미")

        # Noun ending should become 미분류 when disabled
        lbl_noun, _, _ = auto_label_sentence("정말 좋은 생각.", min_length=1, rules=custom)
        self.assertIsNone(lbl_noun)

        # Save & reload JSON persistence
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "rules_config.json"
            save_rules(custom, cfg_path)
            loaded = load_rules(cfg_path)
            self.assertEqual(loaded.narration_endings, ["다", "함", "임"])
            self.assertFalse(loaded.enable_noun_ending_as_speech)

        self.assertEqual(parse_token_list("다, 함, 다, 임\n음"), ["다", "함", "임", "음"])


if __name__ == "__main__":
    unittest.main()
