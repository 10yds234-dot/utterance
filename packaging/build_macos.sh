#!/usr/bin/env bash
set -euo pipefail

# Build a single downloadable macOS disk image (.dmg) containing Utterance Studio.app
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

VENV_DIR="${BUILD_VENV:-.venv-build}"
ARCH="$(uname -m)"
APP_NAME="Utterance Studio"
DMG_NAME="UtteranceStudio-macOS-${ARCH}.dmg"

if [ ! -d "$VENV_DIR" ]; then
  echo "[1/4] 빌드용 가상환경($VENV_DIR) 생성 및 패키지 설치..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install -r requirements-build.txt
fi

echo "[2/4] 앱 아이콘(.png / .icns) 생성 중..."
"$VENV_DIR/bin/python" packaging/generate_icons.py

echo "[3/4] PyInstaller로 '${APP_NAME}.app' 번들 빌드 중..."
"$VENV_DIR/bin/pyinstaller" --clean --noconfirm packaging/utterance_studio.spec

APP_BUNDLE="dist/${APP_NAME}.app"
if [ ! -d "$APP_BUNDLE" ]; then
  echo "오류: ${APP_BUNDLE} 생성에 실패했습니다."
  exit 1
fi

# Ad-hoc codesign so macOS Gatekeeper handles the bundle cleanly locally
codesign --force --deep --sign - "$APP_BUNDLE" || true

echo "[4/4] 단일 다운로드 파일 '${DMG_NAME}' 생성 중..."
STAGING_DIR="build/dmg_staging"
rm -rf "$STAGING_DIR" "dist/${DMG_NAME}"
mkdir -p "$STAGING_DIR"
cp -R "$APP_BUNDLE" "$STAGING_DIR/"
ln -s /Applications "$STAGING_DIR/Applications"

hdiutil create \
  -volname "$APP_NAME" \
  -srcfolder "$STAGING_DIR" \
  -ov \
  -format UDZO \
  "dist/${DMG_NAME}"

rm -rf "$STAGING_DIR"

echo ""
echo "빌드 완료!"
echo "  • 앱 번들: ${ROOT_DIR}/${APP_BUNDLE}"
echo "  • 단일 DMG 파일: ${ROOT_DIR}/dist/${DMG_NAME}"
