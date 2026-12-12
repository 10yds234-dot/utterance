<#
.SYNOPSIS
    Build a downloadable Windows application for Utterance Studio.
.DESCRIPTION
    By default, builds a fast-launching folder bundle and packages it into a
    single-file Windows installer (dist\UtteranceStudio-Windows-Setup.exe) using
    Inno Setup if installed, plus a portable .zip archive.
    Pass -OneFile to build a single portable UtteranceStudio.exe directly.
#>
param(
    [switch]$OneFile
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RootDir

$VenvDir = if ($env:BUILD_VENV) { $env:BUILD_VENV } else { ".venv-build" }
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$PyInstallerExe = Join-Path $VenvDir "Scripts\pyinstaller.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "[1/4] Creating build virtual environment ($VenvDir) and installing dependencies..."
    python -m venv $VenvDir
    & $PythonExe -m pip install --upgrade pip
    & $PythonExe -m pip install -r requirements-build.txt
}

Write-Host "[2/4] Generating Windows icon (.ico / .png)..."
& $PythonExe packaging\generate_icons.py

if ($OneFile) {
    $env:BUILD_ONEFILE = "1"
    Write-Host "[3/4] Building single-file portable UtteranceStudio.exe..."
} else {
    $env:BUILD_ONEFILE = "0"
    Write-Host "[3/4] Building UtteranceStudio application bundle..."
}

& $PyInstallerExe --clean --noconfirm packaging\utterance_studio.spec

if ($OneFile) {
    Write-Host ""
    Write-Host "Build complete!"
    Write-Host "  • Portable EXE: $RootDir\dist\UtteranceStudio.exe"
    exit 0
}

Write-Host "[4/4] Packaging single downloadable installer & portable ZIP..."

$ZipPath = Join-Path $RootDir "dist\UtteranceStudio-Windows-Portable.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Compress-Archive -Path (Join-Path $RootDir "dist\UtteranceStudio\*") -DestinationPath $ZipPath

$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    (Get-Command ISCC.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue)
) | Where-Object { $_ -and (Test-Path $_) }

if ($IsccCandidates.Count -gt 0) {
    $Iscc = $IsccCandidates[0]
    Write-Host "Compiling single-file installer with Inno Setup ($Iscc)..."
    & $Iscc packaging\windows_installer.iss
    Write-Host ""
    Write-Host "Build complete!"
    Write-Host "  • Single Windows Installer: $RootDir\dist\UtteranceStudio-Windows-Setup.exe"
    Write-Host "  • Portable ZIP:             $ZipPath"
} else {
    Write-Host ""
    Write-Host "Build complete! (Inno Setup not found, skipped Setup.exe)"
    Write-Host "  • Portable ZIP: $ZipPath"
    Write-Host "  Tip: Install Inno Setup 6 (https://jrsoftware.org/isinfo.php) or re-run with -OneFile."
}
