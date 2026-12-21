#!/usr/bin/env bash
# ===========================================================================
#  Isolate — Linux build (AppImage)
#
#  Builds on Ubuntu 20.04 (glibc 2.31), so the AppImage runs on every
#  distro from that generation on (Ubuntu 20.04+, Debian 11+, Fedora 34+,
#  Mint 20+, Arch, openSUSE...). Easiest in a throwaway container:
#
#      docker run --rm -v "$PWD":/src -w /src ubuntu:20.04 bash build-linux.sh
#
#  Work files (Python, venv, downloads, PyInstaller output) go to
#  $ISOLATE_BUILD_DIR (default: ./build-linux). Output:
#      Isolate-v<version>-x86_64.AppImage
#
#  Same rules as build.bat: only the LGPL ffmpeg build is bundled, and the
#  bundle carries the license texts of every dependency.
# ===========================================================================
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
WORK="${ISOLATE_BUILD_DIR:-$SRC/build-linux}"
CACHE="$WORK/cache"
mkdir -p "$CACHE"

PY_VER=3.10.11                    # same interpreter as the Windows build
PA_TAR=pa_stable_v190700_20210406.tgz
PA_URL=https://files.portaudio.com/archives/$PA_TAR
FFMPEG_TAR=ffmpeg-n8.1-latest-linux64-lgpl-8.1.tar.xz
FFMPEG_URL=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/$FFMPEG_TAR
APPIMAGETOOL_URL=https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
# Official standalone yt-dlp (own Python: keeps updating with "yt-dlp -U"
# although the app is on 3.10) and QuickJS-NG, the JavaScript runtime it
# needs for YouTube. Pinned and checked; the app updates yt-dlp by itself.
YTDLP_VER=2026.12.12
YTDLP_URL=https://github.com/yt-dlp/yt-dlp/releases/download/$YTDLP_VER/yt-dlp_linux
YTDLP_SHA=57fb976d662123be366065e364f0f4a8924007c2988c7b1ca3b309201333cc7a
QJS_VER=v0.18.0
QJS_URL=https://github.com/quickjs-ng/quickjs/releases/download/$QJS_VER/qjs-linux-x86_64
QJS_SHA=85ded23b9fabe8c1644fc40a8d2bbdd71157affcbd807359c618cc717ee24d7d

log() { echo; echo "=== $* ($(date +%T))"; }

fetch() {                          # fetch URL NAME -> $CACHE/NAME (cached)
    if [ ! -s "$CACHE/$2" ]; then
        curl -fL --retry 3 -o "$CACHE/$2.part" "$1"
        mv "$CACHE/$2.part" "$CACHE/$2"
    fi
}

# --- 1. system packages (only when running as root on Debian/Ubuntu) -------
if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
    log "apt packages"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
        build-essential pkg-config curl ca-certificates xz-utils file \
        binutils tk-dev libssl-dev zlib1g-dev libbz2-dev libreadline-dev \
        libsqlite3-dev libffi-dev liblzma-dev uuid-dev libgdbm-dev \
        libasound2-dev >/dev/null
fi

# --- 2. Python 3.10 built from source -----------------------------------------
# Not python-build-standalone: its Tk has no Xft, and the UI would render
# with jagged bitmap fonts. The system Tk 8.6 of Ubuntu 20.04 has Xft.
PY="$WORK/python"
if ! "$PY/bin/python3.10" -c "pass" 2>/dev/null; then
    log "Python $PY_VER from source"
    fetch "https://www.python.org/ftp/python/$PY_VER/Python-$PY_VER.tgz" "Python-$PY_VER.tgz"
    rm -rf "$PY" "$WORK/py-src" && mkdir -p "$WORK/py-src"
    tar -xzf "$CACHE/Python-$PY_VER.tgz" -C "$WORK/py-src" --strip-components=1
    # absolute rpath: this interpreter only lives in the build dir (the
    # bundle gets its own copy of libpython from PyInstaller)
    (cd "$WORK/py-src" \
        && ./configure -q --prefix="$PY" --enable-shared \
               LDFLAGS="-Wl,-rpath,$PY/lib" \
        && make -s -j"$(nproc)" && make -s install) >/dev/null
    rm -rf "$WORK/py-src"
fi
"$PY/bin/python3.10" -c "import tkinter, ssl, sqlite3, lzma; print('python ok, Tk', tkinter.TkVersion)"

# --- 3. PortAudio without JACK ------------------------------------------------
# The distro libportaudio links libjack, which many systems keep outside the
# default library path (Fedora ships it inside PipeWire). ALSA only: PipeWire
# and PulseAudio both serve ALSA clients.
PA_LIB="$WORK/portaudio/libportaudio.so.2"
if [ ! -s "$PA_LIB" ]; then
    log "PortAudio (ALSA only)"
    fetch "$PA_URL" "$PA_TAR"
    rm -rf "$WORK/pa-src" && mkdir -p "$WORK/pa-src" "$WORK/portaudio"
    tar -xzf "$CACHE/$PA_TAR" -C "$WORK/pa-src" --strip-components=1
    (cd "$WORK/pa-src" \
        && ./configure -q --without-jack --without-oss \
        && make -s -j"$(nproc)") >/dev/null 2>&1
    cp "$WORK/pa-src/lib/.libs/libportaudio.so.2.0.0" "$PA_LIB"
    cp "$WORK/pa-src/LICENSE.txt" "$WORK/portaudio/LICENSE.txt"
    rm -rf "$WORK/pa-src"
fi

# --- 4. venv with the pinned dependencies ------------------------------------
VENV="$WORK/venv"
export PIP_CACHE_DIR="$CACHE/pip"
if [ ! -x "$VENV/bin/pyinstaller" ]; then
    log "venv + requirements"
    "$PY/bin/python3.10" -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    # CPU-only torch (the default PyPI wheel drags ~2 GB of CUDA libraries)
    "$VENV/bin/pip" install -q torch==2.1.2 torchaudio==2.1.2 \
        --index-url https://download.pytorch.org/whl/cpu
    "$VENV/bin/pip" install -q -r "$SRC/requirements.txt"
fi

# --- 5. ffmpeg (LGPL build only) ----------------------------------------------
FF="$WORK/ffmpeg"
if [ ! -x "$FF/bin/ffmpeg" ]; then
    log "ffmpeg LGPL"
    fetch "$FFMPEG_URL" "$FFMPEG_TAR"
    rm -rf "$FF" && mkdir -p "$FF"
    tar -xJf "$CACHE/$FFMPEG_TAR" -C "$FF" --strip-components=1
fi
FF_LICENSE="$("$FF/bin/ffmpeg" -hide_banner -L)"
[[ "$FF_LICENSE" == *"Lesser General Public"* ]] \
    || { echo "[ERROR] ffmpeg is not the LGPL build. Refusing to bundle it."; exit 1; }

# --- 5b. yt-dlp standalone + QuickJS-NG ---------------------------------------
log "yt-dlp $YTDLP_VER + QuickJS-NG $QJS_VER"
fetch "$YTDLP_URL" "yt-dlp_linux-$YTDLP_VER"
fetch "$QJS_URL" "qjs-$QJS_VER"
echo "$YTDLP_SHA  $CACHE/yt-dlp_linux-$YTDLP_VER" | sha256sum -c -
echo "$QJS_SHA  $CACHE/qjs-$QJS_VER" | sha256sum -c -
YT="$WORK/ytdlp" && rm -rf "$YT" && mkdir -p "$YT"
install -m 755 "$CACHE/yt-dlp_linux-$YTDLP_VER" "$YT/yt-dlp_linux"
install -m 755 "$CACHE/qjs-$QJS_VER" "$YT/qjs"
fetch "https://raw.githubusercontent.com/yt-dlp/yt-dlp/$YTDLP_VER/LICENSE" "YT-DLP-LICENSE-$YTDLP_VER"
fetch "https://raw.githubusercontent.com/yt-dlp/yt-dlp/$YTDLP_VER/THIRD_PARTY_LICENSES.txt" "YT-DLP-THIRD-PARTY-$YTDLP_VER"
fetch "https://raw.githubusercontent.com/quickjs-ng/quickjs/$QJS_VER/LICENSE" "QUICKJS-LICENSE-$QJS_VER"

# --- 6. PyInstaller one-dir ---------------------------------------------------
log "PyInstaller"
"$VENV/bin/pyinstaller" --noconfirm --clean --log-level WARN \
    --name Isolate --windowed \
    --distpath "$WORK/dist" --workpath "$WORK/pyi" --specpath "$WORK" \
    --add-data "$SRC/isolate.ico:." \
    --add-data "$SRC/isolate.png:." \
    --collect-all spleeter --collect-all tensorflow --collect-all norbert \
    --collect-all demucs --collect-all dora \
    --collect-all customtkinter --collect-all tkinterdnd2 \
    --collect-all yt_dlp \
    --collect-binaries soundfile --collect-data soundfile \
    --hidden-import=scipy.signal \
    --hidden-import=scipy.spatial.transform._rotation_groups \
    --hidden-import=tensorflow.python.keras.engine.base_layer_v1 \
    --add-binary "$FF/bin/ffmpeg:." \
    --add-binary "$FF/bin/ffprobe:." \
    --add-binary "$PA_LIB:." \
    --add-binary "$YT/yt-dlp_linux:ytdlp" \
    --add-binary "$YT/qjs:ytdlp" \
    "$SRC/main.py"
DIST="$WORK/dist/Isolate"

# Libraries every desktop already has and that must come from the host
# (they talk to the X server / Wayland compositor, the GPU and the sound
# server of THAT system): same idea as the AppImage project's excludelist.
log "dropping host-provided libraries"
find "$DIST/_internal" -maxdepth 1 \( \
    -name 'libX11.so*' -o -name 'libX11-xcb.so*' -o -name 'libxcb*.so*' \
    -o -name 'libXau.so*' -o -name 'libXdmcp.so*' \
    -o -name 'libfontconfig.so*' -o -name 'libfreetype.so*' \
    -o -name 'libasound.so*' -o -name 'libGL*.so*' -o -name 'libEGL.so*' \
    -o -name 'libdrm.so*' -o -name 'libgbm.so*' \) -print -delete

# --- 7. license texts ---------------------------------------------------------
log "licenses"
L="$DIST/licenses"
mkdir -p "$L"
cp "$FF/LICENSE.txt" "$L/FFMPEG-LICENSE.txt"
cat > "$L/FFMPEG-SOURCE.txt" <<'EOF'
Isolate bundles unmodified ffmpeg and ffprobe binaries, invoked as separate
command-line programs. They are licensed under the GNU Lesser General Public
License v3 (see FFMPEG-LICENSE.txt) and can be replaced by the user with any
compatible ffmpeg build.

Binary build: BtbN FFmpeg-Builds, variant linux64-lgpl
    https://github.com/BtbN/FFmpeg-Builds/releases
Corresponding source code:
    https://ffmpeg.org/download.html
Build scripts (exact configuration):
    https://github.com/BtbN/FFmpeg-Builds
EOF
cp "$WORK/portaudio/LICENSE.txt" "$L/PORTAUDIO-LICENSE.txt"
cp "$CACHE/YT-DLP-LICENSE-$YTDLP_VER" "$L/YT-DLP-LICENSE.txt"
cp "$CACHE/YT-DLP-THIRD-PARTY-$YTDLP_VER" "$L/YT-DLP-THIRD-PARTY-LICENSES.txt"
cp "$CACHE/QUICKJS-LICENSE-$QJS_VER" "$L/QUICKJS-NG-LICENSE.txt"
cat > "$L/YT-DLP-SOURCE.txt" <<'EOF'
Isolate bundles the official, unmodified yt-dlp standalone executable
(https://github.com/yt-dlp/yt-dlp), run as a separate program and updated in
place with "yt-dlp -U". The yt-dlp code is under the Unlicense; the
PyInstaller-bundled executable includes GPLv3+ code, so the executable as a
whole is GPLv3+. Source: the URL above.
QuickJS-NG (https://github.com/quickjs-ng/quickjs), MIT, is the JavaScript
runtime yt-dlp uses for YouTube, also unmodified.
EOF
"$VENV/bin/pip" install -q pip-licenses
"$VENV/bin/pip-licenses" --with-license-file --no-license-path \
    --format=plain-vertical --output-file="$L/THIRD-PARTY-LICENSES.txt"

# --- 8. AppImage --------------------------------------------------------------
VERSION="$("$VENV/bin/python" -c "import sys; sys.path.insert(0, '$SRC'); import isolate_core; print(isolate_core.APP_VERSION)")"
log "AppImage v$VERSION"
APPDIR="$WORK/AppDir"
rm -rf "$APPDIR" && mkdir -p "$APPDIR/usr/lib"
cp -a "$DIST" "$APPDIR/usr/lib/isolate"
cp "$SRC/isolate.png" "$APPDIR/isolate.png"
ln -s isolate.png "$APPDIR/.DirIcon"
cat > "$APPDIR/isolate.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Isolate
Comment=Stem splitter & multi-track mixer
Exec=Isolate
Icon=isolate
Categories=AudioVideo;Audio;Music;
Terminal=false
EOF
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/isolate/Isolate" "$@"
EOF
chmod +x "$APPDIR/AppRun"

fetch "$APPIMAGETOOL_URL" appimagetool-x86_64.AppImage
chmod +x "$CACHE/appimagetool-x86_64.AppImage"
OUT="$SRC/Isolate-v$VERSION-x86_64.AppImage"
# no FUSE inside containers: let appimagetool unpack itself and run
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 \
    "$CACHE/appimagetool-x86_64.AppImage" --no-appstream "$APPDIR" "$OUT"

log "done"
ls -l "$OUT"
