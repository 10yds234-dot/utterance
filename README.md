# Utterance Studio

`utterance.py` 노트북을 기반으로 제작된 **한국어 발화문(1) · 서술문(0) 추론 · 분석 데스크톱 앱**입니다.  
PySide6(Qt) 네이티브 GUI에서 저장된 KcBERT / BERT 모델 또는 내장 규칙 기반 엔진을 구동합니다.

## 주요 기능 (4개 탭)

1. **1. 문장 추론**
   - 저장된 KcBERT / BERT 모델 폴더(예: `kcbert_austerlitz`)를 불러와 문장·본문을 배치 추론 (`MPS` / `CUDA` / `CPU` 자동 지원)
   - 모델이 없을 때도 바로 사용할 수 있는 **규칙 기반 분석 모드** 내장 (의문문, 추임새, 구어 축약 종결어미, 명사 종결 지원)
   - 표 보기 + 발화문(청록) / 서술문(남색) **문서 하이라이트 보기**
   - 판정 임계값 조절 및 CSV(`UTF-8-SIG`) / JSON 내보내기

2. **2. 데이터 추론**
   - 국립국어원 코퍼스 JSON(`document -> paragraph -> form`), TXT, CSV 불러오기
   - 줄표 앞 공백 누락 분리 보정(`[되었지요.—이렇게]`), 인용 전달절 제거, 명사 종결 발화문 분류, 중복 제거 지원
   - 테이블에서 행 더블클릭 또는 버튼으로 **라벨 수동 검수/수정** 및 CSV 내보내기

3. **3. 평가 · 오류 분석**
   - 활성 모델(또는 규칙 기반)로 **시험 분할셋** 또는 **전체 데이터셋** 평가 실행
   - Accuracy, F1 Score, Eval Loss 및 **시각적 혼동 행렬(Confusion Matrix)**
   - **고확신 오분류 순(Sure Wrong)** 정렬, 키워드 검색, `wrong_predictions_austerlitz.csv` 내보내기

4. **4. 분류 기준 설정**
   - 서술문(0)과 발화문(1)을 판별하는 1 → 6단계 우선순위 기준을 한눈에 안내
   - 정규식 지식 없이 쉼표(`,`)로 발화 종결어미·서술 종결어미·추임새·인용 전달 동사를 자유롭게 추가/수정 및 영구 저장
   - 편집 중인 규칙을 저장 전 바로 검증할 수 있는 **규칙 즉시 테스트** 샌드박스 제공

---

## 개발 모드 실행 (macOS / Linux)

```bash
chmod +x run.sh
./run.sh
```

테스트 실행:
```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## 단일 다운로드 앱 패키징 (macOS & Windows)

- **macOS**: `UtteranceStudio-macOS-arm64.dmg`
- **Windows**: `UtteranceStudio-Windows-Setup.exe` (단일 설치 파일) / `UtteranceStudio-Windows-Portable.zip`

### macOS + Windows 동시 자동 빌드 (GitHub Actions)
```bash
git add .
git commit -m "Release v0.2.0"
git push origin main

git tag v0.2.0
git push origin v0.2.0
```
태그를 푸시하면 GitHub **Releases** 페이지에 두 OS용 설치 파일이 자동 첨부됩니다.
