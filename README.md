# Utterance Studio

`utterance.py` 노트북을 기반으로 제작된 **한국어 발화문(1) · 서술문(0) 문체 분석 데스크톱 워크벤치**입니다.  
PySide6(Qt) 네이티브 GUI에서 PyTorch / Hugging Face Transformers(`beomi/kcbert-base` 등)를 직접 구동합니다.

## 주요 기능

1. **문체 분석 (추론)**
   - 저장된 KcBERT / BERT 모델 폴더(예: `kcbert_austerlitz`)를 불러와 문장·문서를 배치 분석
   - 모델이 없을 때도 즉시 사용할 수 있는 **규칙 기반 분석 모드** 내장
   - 표 보기 + 발화문(청록) / 서술문(남색) **문서 하이라이트 보기**
   - 발화문 판정 임계값 조절 및 CSV(`UTF-8-SIG`) / JSON 내보내기

2. **데이터 전처리 · 자동 라벨링**
   - 국립국어원 코퍼스 JSON(`document -> paragraph -> form`), TXT, CSV 불러오기
   - 원본 노트북 오류 분석에서 지적된 **`[되었지요.—이렇게]` 줄표 앞 공백 누락 분리 보정** 옵션 기본 활성화
   - 인용 전달절 제거(`REPORT_PAT`), 발화/서술 종결어미 자동 라벨링, 중복 제거, 층화 Train/Test 분할
   - 테이블에서 행 더블클릭 또는 버튼으로 **라벨 수동 검수/수정** 가능

3. **모델 학습 (파인튜닝)**
   - `beomi/kcbert-base`, `klue/bert-base`, `beomi/kcbert-large` 등 사전학습 모델 선택
   - macOS **Apple Silicon (MPS)** / NVIDIA CUDA / CPU 자동 감지 및 선택
   - 백그라운드 스레드 학습 + 안전 중단 + **실시간 손실(Loss)/F1 곡선** 및 로그 콘솔
   - 학습 완료 후 모델 자동 저장 및 추론기 자동 로드 (패키징된 앱에서는 `Documents/UtteranceStudio/models`에 저장)

4. **평가 · 오류 분석**
   - Accuracy, F1 Score, Eval Loss 및 **시각적 혼동 행렬(Confusion Matrix)**
   - **고확신 오분류 순(Sure Wrong)** 정렬, 키워드 검색, `wrong_predictions_austerlitz.csv` 내보내기
   - 저장된 모델로 현재 시험 데이터셋 단독 평가 지원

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

PySide6 + PyTorch 네이티브 데스크톱 앱은 OS별 실행 형식이 다르므로, 각 플랫폼용 단일 설치/배포 파일로 패키징합니다:
- **macOS**: `UtteranceStudio-macOS-arm64.dmg` (드래그하여 Applications 폴더에 설치)
- **Windows**: `UtteranceStudio-Windows-Setup.exe` (단일 설치 파일) 또는 `UtteranceStudio.exe` (단일 포터블 실행 파일)

### 1) macOS에서 단일 `.dmg` 빌드
```bash
chmod +x packaging/build_macos.sh
./packaging/build_macos.sh
# 결과물: dist/UtteranceStudio-macOS-arm64.dmg (또는 x86_64)
```

### 2) Windows에서 단일 `.exe` 빌드 (PowerShell)
```powershell
# 단일 설치 파일(UtteranceStudio-Windows-Setup.exe) + 포터블 ZIP 빌드 (권장: 빠른 실행 속도)
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1

# 또는 설치 없이 바로 실행하는 단일 포터블 UtteranceStudio.exe 빌드
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -OneFile
```

### 3) macOS + Windows 동시 자동 빌드 (GitHub Actions, 권장)
GitHub 저장소에 푸시하면 별도의 Windows PC 없이도 **macOS `.dmg`와 Windows `Setup.exe`를 클라우드에서 동시에 빌드**해 다운로드할 수 있습니다:
1. GitHub 저장소의 **Actions** 탭 → **Build macOS & Windows Releases** → **Run workflow** 클릭 (Artifacts에서 두 OS 파일 바로 다운로드)
2. 또는 버전 태그(`git tag v0.1.0 && git push origin v0.1.0`)를 푸시하면 **GitHub Releases** 페이지에 두 OS 설치 파일이 자동 첨부됩니다.
