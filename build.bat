@echo off
REM ===========================================================================
REM  Isolate — Windows build script (PyInstaller)
REM  Run from an activated Python 3.10 virtual environment that has all
REM  packages from requirements.txt installed:
REM      .venv\Scripts\activate && build.bat
REM  Output: dist\Isolate\Isolate.exe  (one-dir bundle; TensorFlow is far
REM  too large and fragile for --onefile).
REM ===========================================================================
setlocal

where pyinstaller >nul 2>nul
if errorlevel 1 (
    echo [ERROR] pyinstaller not found. Activate the venv and run:
    echo     pip install -r requirements.txt
    exit /b 1
)

REM Bundle ffmpeg AND ffprobe from the LGPL build ONLY (licensing: the gyan.dev
REM build on PATH is GPLv3 and must NOT ship inside a proprietary bundle).
REM Get the LGPL build from https://github.com/BtbN/FFmpeg-Builds (win64-lgpl)
REM and extract it under %LOCALAPPDATA%\Isolate\ffmpeg-lgpl\.
set FFDIR=
for /d %%d in ("%LOCALAPPDATA%\Isolate\ffmpeg-lgpl\ffmpeg-*") do (
    if exist "%%d\bin\ffmpeg.exe" set "FFDIR=%%d"
)
if not defined FFDIR (
    echo [ERROR] LGPL ffmpeg build not found under %LOCALAPPDATA%\Isolate\ffmpeg-lgpl\.
    echo Download ffmpeg-nX.Y-latest-win64-lgpl-X.Y.zip from
    echo     https://github.com/BtbN/FFmpeg-Builds/releases
    echo and extract it there. Refusing to bundle a GPL build.
    exit /b 1
)
echo Bundling LGPL ffmpeg from: %FFDIR%
set "FFMPEG_OPT=--add-binary=%FFDIR%\bin\ffmpeg.exe;."
set "FFPROBE_OPT=--add-binary=%FFDIR%\bin\ffprobe.exe;."

REM Bundle the OFFICIAL standalone yt-dlp (it carries its own Python, so it
REM keeps receiving updates although the app is stuck on Python 3.10). The
REM app copies it to %LOCALAPPDATA%\Isolate\yt-dlp\ and updates it with -U.
REM Get yt-dlp.exe + SHA2-256SUMS + LICENSE + THIRD_PARTY_LICENSES.txt from
REM https://github.com/yt-dlp/yt-dlp/releases into %LOCALAPPDATA%\Isolate\yt-dlp-dist\
set "YTDIR=%LOCALAPPDATA%\Isolate\yt-dlp-dist"
if not exist "%YTDIR%\yt-dlp.exe" (
    echo [ERROR] yt-dlp.exe not found in %YTDIR%.
    exit /b 1
)
set "YTDLP_OPT=--add-binary=%YTDIR%\yt-dlp.exe;ytdlp"
REM JavaScript runtime that yt-dlp needs for YouTube (QuickJS-NG qjs.exe,
REM from https://github.com/quickjs-ng/quickjs/releases, placed in %YTDIR%).
set "QJS_OPT="
if exist "%YTDIR%\qjs.exe" (
    set "QJS_OPT=--add-binary=%YTDIR%\qjs.exe;ytdlp"
) else (
    echo [WARN] qjs.exe not found in %YTDIR%: YouTube downloads will be unreliable.
)

pyinstaller ^
  --noconfirm --clean ^
  --name Isolate ^
  --windowed ^
  --icon isolate.ico ^
  --add-data isolate.ico;. ^
  --collect-all spleeter ^
  --collect-all tensorflow ^
  --collect-all norbert ^
  --collect-all demucs ^
  --collect-all dora ^
  --collect-all customtkinter ^
  --collect-all tkinterdnd2 ^
  --collect-all yt_dlp ^
  --collect-binaries sounddevice ^
  --collect-binaries soundfile ^
  --collect-data soundfile ^
  --hidden-import=scipy.signal ^
  --hidden-import=scipy.spatial.transform._rotation_groups ^
  --hidden-import=tensorflow.python.keras.engine.base_layer_v1 ^
  %FFMPEG_OPT% ^
  %FFPROBE_OPT% ^
  %YTDLP_OPT% ^
  %QJS_OPT% ^
  main.py

if errorlevel 1 (
    echo.
    echo [ERROR] Build failed.
    exit /b 1
)

REM --- License compliance: third-party license texts shipped with the app ---
mkdir "dist\Isolate\licenses" 2>nul

REM ffmpeg (LGPLv3 build): license text + source offer (LGPL requirement)
copy /y "%FFDIR%\LICENSE.txt" "dist\Isolate\licenses\FFMPEG-LICENSE.txt" >nul
(
    echo Isolate bundles unmodified ffmpeg.exe and ffprobe.exe binaries, invoked
    echo as separate command-line programs. They are licensed under the GNU
    echo Lesser General Public License v3 ^(see FFMPEG-LICENSE.txt^) and can be
    echo replaced by the user with any compatible ffmpeg build.
    echo.
    echo Binary build: BtbN FFmpeg-Builds, variant win64-lgpl
    echo     https://github.com/BtbN/FFmpeg-Builds/releases
    echo Corresponding source code:
    echo     https://ffmpeg.org/download.html
    echo Build scripts ^(exact configuration^):
    echo     https://github.com/BtbN/FFmpeg-Builds
) > "dist\Isolate\licenses\FFMPEG-SOURCE.txt"

REM yt-dlp standalone (Unlicense; the PyInstaller-bundled exe is GPLv3+ as a
REM whole) and QuickJS-NG (MIT): separate programs, unmodified.
copy /y "%YTDIR%\LICENSE" "dist\Isolate\licenses\YT-DLP-LICENSE.txt" >nul
copy /y "%YTDIR%\THIRD_PARTY_LICENSES.txt" "dist\Isolate\licenses\YT-DLP-THIRD-PARTY-LICENSES.txt" >nul
if exist "%YTDIR%\QUICKJS-LICENSE" copy /y "%YTDIR%\QUICKJS-LICENSE" "dist\Isolate\licenses\QUICKJS-NG-LICENSE.txt" >nul
(
    echo Isolate bundles the official, unmodified yt-dlp standalone executable
    echo ^(https://github.com/yt-dlp/yt-dlp^), run as a separate program and
    echo updated in place with "yt-dlp -U". The yt-dlp code is under the
    echo Unlicense; the PyInstaller-bundled executable includes GPLv3+ code, so
    echo the executable as a whole is GPLv3+. Source: the URL above.
    echo QuickJS-NG ^(https://github.com/quickjs-ng/quickjs^), MIT, is the
    echo JavaScript runtime yt-dlp uses for YouTube, also unmodified.
) > "dist\Isolate\licenses\YT-DLP-SOURCE.txt"

REM Python dependencies: full license texts via pip-licenses
where pip-licenses >nul 2>nul
if errorlevel 1 (
    echo [WARN] pip-licenses not installed - THIRD-PARTY-LICENSES.txt NOT generated.
    echo        Run: pip install pip-licenses
) else (
    pip-licenses --with-license-file --no-license-path --format=plain-vertical ^
        --output-file="dist\Isolate\licenses\THIRD-PARTY-LICENSES.txt"
    echo Wrote dist\Isolate\licenses\THIRD-PARTY-LICENSES.txt
)

echo.
echo ===========================================================================
echo  Build complete: dist\Isolate\Isolate.exe
echo  Distribute the WHOLE dist\Isolate folder (or zip it / wrap it with an
echo  installer such as Inno Setup). On first run the app downloads the
echo  Spleeter pretrained models to %%LOCALAPPDATA%%\Isolate\pretrained_models.
echo ===========================================================================
endlocal
