"""
Isolate core — everything that runs without a screen or a sound card.

Shared by the desktop app (main.py) and by headless tools: environment and
app folders, settings and PT/EN strings, separation modes, ffmpeg lookup,
decoding, YouTube download, chunked separation (Spleeter / Demucs), export,
the song library (save / load sessions), practice-speed time-stretch and
the musical analysis (key, BPM, beat grid, metronome click).

Nothing here imports tkinter, customtkinter or sounddevice.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Environment setup (must happen before TensorFlow / Spleeter are imported)
# ---------------------------------------------------------------------------

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # silence TF chatter

_APP_NAME = "Isolate"
APP_VERSION = "2.4.1"
_IS_WINDOWS = sys.platform == "win32"


def _app_data_root() -> Path:
    """%LOCALAPPDATA% on Windows; $XDG_DATA_HOME (~/.local/share) on Linux."""
    if _IS_WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA", Path.home()))
    return Path(os.environ.get("XDG_DATA_HOME")
                or Path.home() / ".local" / "share")


_APPDATA_DIR = _app_data_root() / _APP_NAME
_MODELS_DIR = _APPDATA_DIR / "pretrained_models"
_MODELS_DIR.mkdir(parents=True, exist_ok=True)
# Spleeter reads the MODEL_PATH env var to decide where pretrained models live.
os.environ.setdefault("MODEL_PATH", str(_MODELS_DIR))
# PyTorch/Demucs cache (hub checkpoints) also stays under our app folder.
_TORCH_DIR = _APPDATA_DIR / "torch"
os.environ.setdefault("TORCH_HOME", str(_TORCH_DIR))

log = logging.getLogger(_APP_NAME)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".mp4"}
NATIVE_SF_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}

# ---------------------------------------------------------------------------
# Internationalization (PT-BR / EN) — user-selectable, persisted in
# %LOCALAPPDATA%\Isolate\settings.json, applied on startup.
# ---------------------------------------------------------------------------

_SETTINGS_FILE = _APPDATA_DIR / "settings.json"


def _load_settings() -> dict:
    try:
        import json
        return json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_settings(settings: dict) -> None:
    try:
        import json
        _SETTINGS_FILE.write_text(json.dumps(settings, indent=2),
                                  encoding="utf-8")
    except Exception:
        log.warning("Could not save settings:\n%s", traceback.format_exc())


_SETTINGS = _load_settings()
LANG = _SETTINGS.get("language", "pt")
if LANG not in ("pt", "en"):
    LANG = "pt"

I18N: dict[str, dict[str, str]] = {
    "pt": {
        "drop_dnd": "Arraste um arquivo de áudio aqui\n"
                    ".wav  .flac  .mp3  .m4a  .mp4",
        "drop_click": "Clique para escolher um arquivo de áudio\n"
                      ".wav  .flac  .mp3  .m4a  .mp4",
        "url_placeholder": "URL do YouTube...",
        "btn_download": "Baixar & Carregar",
        "lbl_output": "Saída:",
        "device_default": "Padrão do sistema",
        "lbl_sep_mode": "M O D O   D E   S E P A R A Ç Ã O",
        "stems2": "2 Stems — Demucs (Vocais / Acompanhamento)",
        "stems4": "4 Stems (Vocais / Bateria / Baixo / Outros)",
        "stems5": "5 Stems (Vocais / Bateria / Baixo / Piano / Outros)",
        "stems6": "6 Stems — Demucs (com Guitarra; mais lento)",
        # compact mode picker (v2.1.1): short label on the pill, full stem
        # list on the caption line beside it
        "stems2_short": "2 Stems",
        "stems4_short": "4 Stems",
        "stems5_short": "5 Stems",
        "stems6_short": "6 Stems",
        "stems2_desc": "Vocais / Acompanhamento — voz mais limpa, "
                       "mais lento",
        "stems4_desc": "Vocais / Bateria / Baixo / Outros",
        "stems5_desc": "Vocais / Bateria / Baixo / Piano / Outros",
        "stems6_desc": "Demucs: Vocais / Bateria / Baixo / Guitarra / "
                       "Piano / Outros — mais lento",
        "btn_separate": "Separar Faixas",
        "lbl_analysis": "A N Á L I S E   M U S I C A L",
        "chip_key": "TOM",
        "btn_analyze": "Detectar Tom & BPM",
        "mixer_hint": "Carregue um arquivo de áudio para começar.",
        "mixer_title": "M I X E R",
        "layout_rows": "Linhas",
        "layout_strips": "Canais",
        "contact_title": "Contato",
        "contact_head": "Dúvidas e sugestões",
        "contact_body": "Escreva para o criador do Isolate — retorno de "
                        "bugs, ideias e pedidos de recurso são bem-vindos.",
        "contact_write": "Escrever e-mail",
        "contact_copy": "Copiar e-mail",
        "contact_copied": "E-mail copiado para a área de transferência.",
        "contact_close": "Fechar",
        "contact_version": "Versão {v}",
        "btn_export": "Exportar Mix",
        "status_ready": "●  Pronto.",
        "footer": "Ferramenta educacional para separação de instrumentos "
                  "e análise musical. Distribuição gratuita.",
        "track_original": "Áudio Original",
        "stem_vocals": "Vocais", "stem_drums": "Bateria",
        "stem_bass": "Baixo", "stem_piano": "Piano",
        "stem_other": "Outros", "stem_accompaniment": "Acompanhamento",
        "stem_guitar": "Guitarra",
        "st_engine_demucs": "Carregando o motor de separação "
                            "(Demucs/PyTorch)...",
        "dlg_open_title": "Abrir arquivo de áudio",
        "dlg_export_title": "Exportar mix",
        "ft_audio": "Áudio / vídeo", "ft_all": "Todos os arquivos",
        "ft_wav": "Arquivo WAV", "ft_mp3": "Arquivo MP3",
        "msg_unsupported": "Tipo de arquivo não suportado '{ext}'. "
                           "Suportados: .wav, .flac, .mp3, .m4a, .mp4",
        "st_loading": "Carregando '{name}'...",
        "st_loaded": "Carregado: '{name}' — {sr} Hz, {dur}.",
        "st_downloading": "Baixando áudio... {pct}",
        "st_converting": "Convertendo download para WAV...",
        "st_retry": "Tentando baixar de novo (tentativa {n}/{total})...",
        "st_yt_update": "Atualizando o componente do YouTube... só um instante ☕",
        "st_loading_dl": "Carregando áudio baixado...",
        "st_engine": "Carregando o motor de separação (TensorFlow)...",
        "st_model_dl": "Baixando modelo pré-treinado (só na primeira vez)...",
        "st_separating": "Separando o áudio... isso pode levar alguns minutos.",
        "st_sep_chunk": "As faixas estão sendo separadas ({pct}%)... isso "
                        "pode levar alguns minutos — vá fazer um café ☕",
        "st_model_retry": "Modelo corrompido detectado — baixando de novo...",
        "st_sep_done": "Separação concluída — {n} stems prontos.",
        "st_render": "Renderizando o mixdown...",
        "st_encoding": "Codificando {fmt}...",
        "st_exported": "Exportado: {path}",
        "st_error": "Erro: {exc}",
        "st_unexpected": "Erro inesperado: {exc}",
        "st_paste_url": "Cole uma URL do YouTube primeiro.",
        "st_load_first_sep": "Carregue um arquivo ou URL do YouTube primeiro.",
        "st_nothing_export": "Nada para exportar — carregue um áudio primeiro.",
        "st_load_first": "Carregue um arquivo de áudio primeiro.",
        "st_analysis": "Análise: {key}, {bpm} BPM.",
        "metro_label": "METRÔNOMO",
        "st_metro_unavailable": "O pulso ainda não foi detectado — "
                                "carregue e analise uma faixa primeiro.",
        "st_exported_metro": "Exportado: {path} (+ metrônomo: {metro})",
        "lbl_speed": "Velocidade:",
        "st_speed_working": "Ajustando o andamento para {pct}%... "
                            "só um instante ☕",
        "st_speed_done": "● Velocidade {pct}% — mesmo tom, mais tempo "
                         "para tocar junto.",
        "st_speed_done_bpm": "● Velocidade {pct}%: {bpm0} → {bpm} BPM, "
                             "no mesmo tom.",
        "st_speed_normal": "● Velocidade original (100%).",
        "err_speed_ffmpeg": "Mudar a velocidade exige o ffmpeg.",
        "err_speed": "Não foi possível mudar a velocidade:\n{err}",
        "btn_library": "Biblioteca",
        "btn_save_lib": "Salvar na biblioteca",
        "lib_title": "Biblioteca",
        "lib_count": "{n} músicas",
        "lib_count_1": "1 música",
        "lib_search": "Buscar...",
        "lib_empty": "Nenhuma música salva ainda.\nSepare uma faixa e clique em "
                     "“Salvar na biblioteca” para guardá-la aqui.",
        "lib_no_match": "Nada encontrado para “{q}”.",
        "lib_open": "Abrir",
        "lib_open_folder": "Abrir pasta",
        "lib_change_folder": "Alterar pasta...",
        "lib_choose_folder": "Escolha a pasta da biblioteca",
        "lib_close": "Fechar",
        "lib_mode_original": "Original",
        "lib_delete_q": "Mover “{name}” para a Lixeira?",
        "lib_exists": "Já existe “{name}” na biblioteca.\n\n"
                      "Sim — substituir pela versão atual\n"
                      "Não — salvar como uma cópia nova\n"
                      "Cancelar — não salvar",
        "st_saving": "Salvando na biblioteca ({pct}%)... só um instante ☕",
        "st_saved": "● Salvo na biblioteca: {name}",
        "st_opening": "Abrindo “{name}” da biblioteca...",
        "st_opened": "● Aberto da biblioteca: {name} — {n} faixas, offline.",
        "st_nothing_save": "Nada para salvar — carregue ou separe uma "
                           "música primeiro.",
        "err_save": "Não foi possível salvar na biblioteca:\n{err}",
        "err_session_bad": "“{name}” não é uma sessão válida do Isolate "
                           "(arquivos faltando ou corrompidos).",
        "err_delete": "Não foi possível apagar:\n{err}",
        "st_playback_err": "Erro de reprodução: {exc}",
        "st_device_err": "Erro no dispositivo: {exc}",
        "st_no_ffmpeg": "Aviso: ffmpeg não encontrado no PATH — carregar "
                        "MP3/M4A/MP4, baixar do YouTube e exportar MP3 "
                        "não vão funcionar.",
        "err_no_ffmpeg": "O ffmpeg não foi encontrado no PATH. Instale-o "
                         "e reinicie o Isolate.",
        "err_decode": "O ffmpeg não conseguiu decodificar '{name}':\n{err}",
        "err_not_found": "Arquivo não encontrado: {path}",
        "err_yt": "O download do YouTube falhou após {n} tentativas: {exc}",
        "err_yt_nofile": "O áudio baixado não foi gerado.",
        "err_stem_missing": "O Spleeter não produziu o stem '{name}'.",
        "err_oom": "Memória RAM insuficiente para separar essa faixa. "
                   "Feche outros programas (navegador etc.) e tente de "
                   "novo — ou use um modo com menos stems.",
        "err_model_corrupt": "Os arquivos do modelo estão corrompidos e o "
                             "novo download também falhou. Verifique sua "
                             "conexão e tente de novo.",
        "err_mp3_ffmpeg": "Exportar MP3 exige o ffmpeg no PATH.",
        "err_export": "A exportação falhou:\n{err}",
        "lang_restart": "Reiniciar o Isolate agora para aplicar o idioma?\n"
                        "Restart Isolate now to apply the language?",
    },
    "en": {
        "drop_dnd": "Drop an audio file here\n.wav  .flac  .mp3  .m4a  .mp4",
        "drop_click": "Click to choose an audio file\n"
                      ".wav  .flac  .mp3  .m4a  .mp4",
        "url_placeholder": "YouTube URL...",
        "btn_download": "Download & Load",
        "lbl_output": "Output:",
        "device_default": "System default",
        "lbl_sep_mode": "S E P A R A T I O N   M O D E",
        "stems2": "2 Stems — Demucs (Vocals / Accompaniment)",
        "stems4": "4 Stems (Vocals / Drums / Bass / Other)",
        "stems5": "5 Stems (Vocals / Drums / Bass / Piano / Other)",
        "stems6": "6 Stems — Demucs (with Guitar; slower)",
        "stems2_short": "2 Stems",
        "stems4_short": "4 Stems",
        "stems5_short": "5 Stems",
        "stems6_short": "6 Stems",
        "stems2_desc": "Vocals / Accompaniment — cleaner vocals, slower",
        "stems4_desc": "Vocals / Drums / Bass / Other",
        "stems5_desc": "Vocals / Drums / Bass / Piano / Other",
        "stems6_desc": "Demucs: Vocals / Drums / Bass / Guitar / Piano / "
                       "Other — slower",
        "btn_separate": "Separate Tracks",
        "lbl_analysis": "M U S I C A L   A N A L Y S I S",
        "chip_key": "KEY",
        "btn_analyze": "Detect Key & BPM",
        "mixer_hint": "Load an audio file to get started.",
        "mixer_title": "M I X E R",
        "layout_rows": "Rows",
        "layout_strips": "Strips",
        "contact_title": "Contact",
        "contact_head": "Questions & suggestions",
        "contact_body": "Write to the creator of Isolate — bug reports, "
                        "ideas and feature requests are welcome.",
        "contact_write": "Write e-mail",
        "contact_copy": "Copy e-mail",
        "contact_copied": "E-mail copied to the clipboard.",
        "contact_close": "Close",
        "contact_version": "Version {v}",
        "btn_export": "Export Mix",
        "status_ready": "●  Ready.",
        "footer": "Educational tool for instrument separation and musical "
                  "analysis. Free distribution.",
        "track_original": "Original Audio",
        "stem_vocals": "Vocals", "stem_drums": "Drums",
        "stem_bass": "Bass", "stem_piano": "Piano",
        "stem_other": "Other", "stem_accompaniment": "Accompaniment",
        "stem_guitar": "Guitar",
        "st_engine_demucs": "Loading separation engine "
                            "(Demucs/PyTorch)...",
        "dlg_open_title": "Open audio file",
        "dlg_export_title": "Export mix",
        "ft_audio": "Audio / video", "ft_all": "All files",
        "ft_wav": "WAV file", "ft_mp3": "MP3 file",
        "msg_unsupported": "Unsupported file type '{ext}'. "
                           "Supported: .wav, .flac, .mp3, .m4a, .mp4",
        "st_loading": "Loading '{name}'...",
        "st_loaded": "Loaded '{name}' — {sr} Hz, {dur}.",
        "st_downloading": "Downloading audio... {pct}",
        "st_converting": "Converting download to WAV...",
        "st_retry": "Retrying download (attempt {n}/{total})...",
        "st_yt_update": "Updating the YouTube component... just a moment ☕",
        "st_loading_dl": "Loading downloaded audio...",
        "st_engine": "Loading separation engine (TensorFlow)...",
        "st_model_dl": "Downloading pretrained model (first run only)...",
        "st_separating": "Separating audio... this can take a few minutes.",
        "st_sep_chunk": "Your tracks are being separated ({pct}%)... this "
                        "can take a few minutes — go grab a coffee ☕",
        "st_model_retry": "Corrupted model detected — downloading it again...",
        "st_sep_done": "Separation complete — {n} stems ready.",
        "st_render": "Rendering mixdown...",
        "st_encoding": "Encoding {fmt}...",
        "st_exported": "Exported: {path}",
        "st_error": "Error: {exc}",
        "st_unexpected": "Unexpected error: {exc}",
        "st_paste_url": "Paste a YouTube URL first.",
        "st_load_first_sep": "Load an audio file or YouTube URL first.",
        "st_nothing_export": "Nothing to export — load audio first.",
        "st_load_first": "Load an audio file first.",
        "st_analysis": "Analysis: {key}, {bpm} BPM.",
        "metro_label": "METRONOME",
        "st_metro_unavailable": "Beat grid not detected yet — load and "
                                "analyze a track first.",
        "st_exported_metro": "Exported: {path} (+ metronome: {metro})",
        "lbl_speed": "Speed:",
        "st_speed_working": "Setting the tempo to {pct}%... just a "
                            "moment ☕",
        "st_speed_done": "● Speed {pct}% — same key, more time to play "
                         "along.",
        "st_speed_done_bpm": "● Speed {pct}%: {bpm0} → {bpm} BPM, same key.",
        "st_speed_normal": "● Original speed (100%).",
        "err_speed_ffmpeg": "Changing the speed requires ffmpeg.",
        "err_speed": "Could not change the speed:\n{err}",
        "btn_library": "Library",
        "btn_save_lib": "Save to library",
        "lib_title": "Library",
        "lib_count": "{n} songs",
        "lib_count_1": "1 song",
        "lib_search": "Search...",
        "lib_empty": "No songs saved yet.\nSeparate a track and click "
                     "“Save to library” to keep it here.",
        "lib_no_match": "Nothing found for “{q}”.",
        "lib_open": "Open",
        "lib_open_folder": "Open folder",
        "lib_change_folder": "Change folder...",
        "lib_choose_folder": "Choose the library folder",
        "lib_close": "Close",
        "lib_mode_original": "Original",
        "lib_delete_q": "Move “{name}” to the Recycle Bin?",
        "lib_exists": "“{name}” is already in the library.\n\n"
                      "Yes — replace it with the current version\n"
                      "No — save it as a new copy\n"
                      "Cancel — don't save",
        "st_saving": "Saving to the library ({pct}%)... just a moment ☕",
        "st_saved": "● Saved to the library: {name}",
        "st_opening": "Opening “{name}” from the library...",
        "st_opened": "● Opened from the library: {name} — {n} tracks, "
                     "offline.",
        "st_nothing_save": "Nothing to save — load or separate a song first.",
        "err_save": "Could not save to the library:\n{err}",
        "err_session_bad": "“{name}” is not a valid Isolate session "
                           "(missing or corrupted files).",
        "err_delete": "Could not delete:\n{err}",
        "st_playback_err": "Playback error: {exc}",
        "st_device_err": "Device error: {exc}",
        "st_no_ffmpeg": "Warning: ffmpeg not found on PATH — MP3/M4A/MP4 "
                        "loading, YouTube download and MP3 export will "
                        "not work.",
        "err_no_ffmpeg": "ffmpeg was not found on PATH. Install it and "
                         "restart Isolate.",
        "err_decode": "ffmpeg could not decode '{name}':\n{err}",
        "err_not_found": "File not found: {path}",
        "err_yt": "YouTube download failed after {n} attempts: {exc}",
        "err_yt_nofile": "Downloaded audio file was not produced.",
        "err_stem_missing": "Spleeter did not produce the '{name}' stem.",
        "err_oom": "Not enough RAM to separate this track. Close other "
                   "programs (browser etc.) and try again — or pick a "
                   "mode with fewer stems.",
        "err_model_corrupt": "The model files are corrupted and the fresh "
                             "download failed too. Check your connection "
                             "and try again.",
        "err_mp3_ffmpeg": "MP3 export requires ffmpeg on PATH.",
        "err_export": "Export failed:\n{err}",
        "lang_restart": "Restart Isolate now to apply the language?\n"
                        "Reiniciar o Isolate agora para aplicar o idioma?",
    },
}


def L(key: str, /, **kw) -> str:
    """Localized string for `key` in the active language (PT fallback EN)."""
    s = I18N[LANG].get(key) or I18N["en"].get(key) or key
    return s.format(**kw) if kw else s


STEM_MODELS = {
    # v2.2 — Demucs with every non-vocal source summed back into one
    # "accompaniment" channel (what Demucs itself does for `--two-stems`).
    # Model picked by an A/B over 30 MUSDB18 tracks with ground truth
    # (medians, SDR of vocals / accompaniment): spleeter 6.64/10.88,
    # htdemucs_6s 8.66/11.88, htdemucs 9.15/12.32, htdemucs_ft 9.38/12.43.
    # htdemucs base beats _6s on both stems; _ft only buys +0.36 dB of
    # vocals (its accompaniment ties, p=0.95) for 4x the time and 320 MB.
    # It replaced Spleeter's 2stems outright, which lost by ~2.5 dB of
    # vocals in 29 of the 30 tracks.
    L("stems2"): ("demucs:htdemucs:vocals", ["vocals", "accompaniment"]),
    L("stems4"): ("spleeter:4stems-16kHz", ["vocals", "drums",
                                            "bass", "other"]),
    L("stems5"): ("spleeter:5stems-16kHz", ["vocals", "drums",
                                            "bass", "piano", "other"]),
    L("stems6"): ("demucs:htdemucs_6s", ["vocals", "drums", "bass",
                                         "guitar", "piano", "other"]),
}

# v2.1.1 — the separation mode used to be a 4-row radio stack, which ate
# ~110 px of vertical space and squeezed the mixer to ~1 visible strip on
# 768 px laptop screens. It is now one pill row (short labels) plus a
# caption line with the full stem list of the selected mode.
STEM_SHORT: list[str] = [L("stems2_short"), L("stems4_short"),
                         L("stems5_short"), L("stems6_short")]
_SHORT_TO_FULL: dict[str, str] = dict(zip(STEM_SHORT, STEM_MODELS.keys()))
STEM_DESC: dict[str, str] = {
    L("stems2_short"): L("stems2_desc"),
    L("stems4_short"): L("stems4_desc"),
    L("stems5_short"): L("stems5_desc"),
    L("stems6_short"): L("stems6_desc"),
}


STEM_LABELS = {inst: L(f"stem_{inst}")
               for inst in ("vocals", "drums", "bass", "piano",
                            "other", "accompaniment", "guitar")}
# saved sessions store the stem id, not the (localized) channel name, so a
# song saved in PT reopens with EN names after a language switch
_LABEL_TO_STEM = {v: k for k, v in STEM_LABELS.items()}
_LABEL_TO_STEM[L("track_original")] = "original"
_SPEC_TO_SHORT = {STEM_MODELS[full][0]: short
                  for short, full in _SHORT_TO_FULL.items()}


def stem_label(stem_id: str) -> str:
    """Channel name for a saved stem id ("drums" -> "Bateria" / "Drums")."""
    if stem_id == "original":
        return L("track_original")
    return STEM_LABELS.get(stem_id, stem_id)


def key_short(key: str | None) -> str | None:
    """'A minor' -> 'Am', 'F# major' -> 'F#' (tema §3: letter notation)."""
    if not key:
        return None
    note, _, mode = key.partition(" ")
    return note + ("m" if mode == "minor" else "")


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m, s = divmod(int(round(seconds)), 60)
    return f"{m:02d}:{s:02d}"


def find_ffmpeg() -> str | None:
    """Locate ffmpeg: bundled with a frozen build (the bundle wins over
    PATH there: it is the LGPL build the app was tested with), on PATH,
    or in the app dir."""
    exe = "ffmpeg.exe" if _IS_WINDOWS else "ffmpeg"
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        for base in (exe_dir, Path(getattr(sys, "_MEIPASS", exe_dir))):
            bundled = base / exe
            if bundled.exists():
                return str(bundled)
    found = shutil.which("ffmpeg")
    if found:
        return found
    # fallback: ffmpeg unpacked under <app data>/Isolate/ffmpeg/<build>/bin
    for candidate in sorted((_APPDATA_DIR / "ffmpeg").glob(f"*/bin/{exe}")):
        return str(candidate)
    return None


def _ensure_ffmpeg_on_path() -> None:
    """
    Spleeter and yt-dlp resolve ffmpeg/ffprobe through PATH themselves.
    If ffmpeg is only available via our fallback locations, prepend its
    directory to this process's PATH so those libraries find it too.
    """
    if shutil.which("ffmpeg"):
        return
    ff = find_ffmpeg()
    if ff:
        os.environ["PATH"] = (str(Path(ff).parent) + os.pathsep
                              + os.environ.get("PATH", ""))


_ensure_ffmpeg_on_path()


# ---------------------------------------------------------------------------
# Media helpers (decoding, downloading, separation, encoding)
# ---------------------------------------------------------------------------

class MediaError(RuntimeError):
    """User-facing media processing failure."""


def decode_to_array(path: str, temp_dir: str) -> tuple[np.ndarray, int, str]:
    """
    Decode any supported media file to a float32 array at its native
    sample rate. Returns (data, samplerate, wav_path) where wav_path is a
    WAV file usable as Spleeter input.
    """
    p = Path(path)
    if not p.exists():
        raise MediaError(L("err_not_found", path=path))

    if p.suffix.lower() in NATIVE_SF_EXTENSIONS:
        try:
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            return data, sr, str(p)
        except Exception:
            pass  # fall through to ffmpeg (e.g. exotic WAV codecs)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise MediaError(L("err_no_ffmpeg"))
    out_wav = os.path.join(temp_dir, f"decoded_{uuid.uuid4().hex[:12]}.wav")
    cmd = [ffmpeg, "-y", "-i", str(p), "-vn",
           "-acodec", "pcm_f32le", out_wav]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          creationflags=getattr(subprocess,
                                                "CREATE_NO_WINDOW", 0))
    if proc.returncode != 0 or not os.path.exists(out_wav):
        raise MediaError(L("err_decode", name=p.name,
                           err=proc.stderr[-400:]))
    data, sr = sf.read(out_wav, dtype="float32", always_2d=True)
    return data, sr, out_wav


# --- yt-dlp as a standalone, self-updating program --------------------------
# YouTube changes often and only a recent yt-dlp keeps up. The Python module
# is frozen into the build and, since yt-dlp 2026.10.26, needs Python >= 3.11
# (the app is tied to 3.10 by TensorFlow/Spleeter). So the app ships the
# OFFICIAL standalone yt-dlp executable (it carries its own Python), copies it
# to a writable folder on first use and lets it update itself (`yt-dlp -U`)
# once a day, or right away when a download fails. The module stays only as a
# fallback for when the executable is missing (e.g. quarantined by an
# antivirus) or in a dev checkout without it.

_YTDLP_NAME = "yt-dlp.exe" if _IS_WINDOWS else "yt-dlp_linux"
_YTDLP_DIR = _APPDATA_DIR / "yt-dlp"            # writable, self-updated copy
_YTDLP_STAMP = _YTDLP_DIR / "last_update_check"
_YTDLP_UPDATE_EVERY_S = 24 * 3600
_YTDLP_UPDATE_TIMEOUT_S = 120
_YTDLP_RUN_TIMEOUT_S = 1800                     # one whole download
_YT_CLIENTS = ([], ["--extractor-args", "youtube:player_client=android"],
               ["--extractor-args", "youtube:player_client=tv"])
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Since late 2025 yt-dlp needs a JavaScript runtime to solve YouTube's
# challenges (https://github.com/yt-dlp/yt-dlp/wiki/EJS); without one,
# formats go missing and downloads fail at random. The standalone yt-dlp
# already bundles the solver scripts; the runtime ships next to it.
# QuickJS-NG (~2 MB) is preferred over Deno (~120 MB) to keep the app small.
_EXE = ".exe" if _IS_WINDOWS else ""
_JS_RUNTIMES = (("quickjs", "qjs" + _EXE), ("deno", "deno" + _EXE))


def _bundled_ytdlp() -> Path | None:
    """The yt-dlp executable shipped with the app: inside the frozen bundle,
    or, in a dev checkout, the copy build.bat takes from <app data>/yt-dlp-dist."""
    bases = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        bases += [Path(getattr(sys, "_MEIPASS", exe_dir)) / "ytdlp",
                  exe_dir / "ytdlp"]
    bases.append(_APPDATA_DIR / "yt-dlp-dist")
    for base in bases:
        if (base / _YTDLP_NAME).is_file():
            return base / _YTDLP_NAME
    return None


def _ytdlp_env() -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"       # titles with accents / emoji
    env["PYTHONUTF8"] = "1"
    return env


def _ytdlp_version(binary: Path) -> tuple[int, ...]:
    """Version of an executable as a comparable tuple; () if it won't run."""
    try:
        out = subprocess.run([str(binary), "--version"], capture_output=True,
                             text=True, timeout=60, env=_ytdlp_env(),
                             creationflags=_NO_WINDOW).stdout
        return tuple(int(x) for x in re.findall(r"\d+", out)[:4])
    except Exception:
        return ()


def _install_ytdlp(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".new")
    shutil.copy2(src, tmp)
    if not _IS_WINDOWS:
        tmp.chmod(0o755)
    os.replace(tmp, dst)


def _install_js_runtime() -> None:
    """Copy the bundled JS runtime next to the writable yt-dlp (once)."""
    src = _bundled_ytdlp()
    if src is None:
        return
    for _, exe in _JS_RUNTIMES:
        bundled, target = src.parent / exe, _YTDLP_DIR / exe
        if bundled.is_file() and not target.is_file():
            try:
                _install_ytdlp(bundled, target)
            except Exception:
                log.warning("Could not install %s:\n%s", exe,
                            traceback.format_exc())


def _js_runtime_args(binary: Path) -> list[str]:
    """`--js-runtimes NAME:PATH` for the first runtime found next to the
    yt-dlp in use or in the bundle; [] lets yt-dlp look on PATH itself."""
    bases = [binary.parent]
    src = _bundled_ytdlp()
    if src is not None:
        bases.append(src.parent)
    for name, exe in _JS_RUNTIMES:
        for base in bases:
            if (base / exe).is_file():
                return ["--js-runtimes", f"{name}:{base / exe}"]
    return []


def ytdlp_binary() -> Path | None:
    """The writable, self-updating yt-dlp executable (installed from the
    bundled copy on first use), or None if the app has no copy at all."""
    target = _YTDLP_DIR / _YTDLP_NAME
    if target.is_file():
        _install_js_runtime()
        return target
    src = _bundled_ytdlp()
    if src is None:
        return None
    try:
        _install_ytdlp(src, target)
        _install_js_runtime()
        log.info("yt-dlp installed from %s", src)
        return target
    except Exception:
        log.warning("Could not install yt-dlp:\n%s", traceback.format_exc())
        return src if os.access(src, os.X_OK) else None


def update_ytdlp(binary: Path, force: bool = False, progress=None) -> bool:
    """Bring yt-dlp up to date. Without `force`, does it at most once every
    24 h. Never raises: offline or failed updates keep the current copy.
    Returns True when the version changed."""
    if not force:
        try:
            if time.time() - _YTDLP_STAMP.stat().st_mtime < _YTDLP_UPDATE_EVERY_S:
                return False
        except OSError:
            pass                                  # never checked yet
    if progress:
        progress(L("st_yt_update"))
    before = _ytdlp_version(binary)
    # A newer app may ship a newer yt-dlp than the user's copy.
    src = _bundled_ytdlp()
    if src is not None and src != binary and _ytdlp_version(src) > before:
        try:
            _install_ytdlp(src, binary)
        except Exception:
            log.warning("Could not refresh yt-dlp:\n%s", traceback.format_exc())
    try:
        r = subprocess.run([str(binary), "-U"], capture_output=True, text=True,
                           timeout=_YTDLP_UPDATE_TIMEOUT_S, env=_ytdlp_env(),
                           creationflags=_NO_WINDOW)
        log.info("yt-dlp -U: %s", (r.stdout + r.stderr).strip()[-300:])
    except Exception as exc:
        log.warning("yt-dlp update failed: %s", exc)
    try:
        _YTDLP_STAMP.parent.mkdir(parents=True, exist_ok=True)
        _YTDLP_STAMP.write_text(time.strftime("%Y-%m-%d %H:%M:%S"),
                                encoding="utf-8")
    except OSError:
        pass
    after = _ytdlp_version(binary)
    if after != before:
        log.info("yt-dlp %s -> %s", ".".join(map(str, before)),
                 ".".join(map(str, after)))
    return after != before


def _download_with_binary(binary: Path, url: str, temp_dir: str,
                          client_args: list[str], progress) -> tuple[str, str]:
    """One download attempt with the standalone executable."""
    cmd = [str(binary), url,
           "--no-playlist", "--playlist-items", "1",
           "-f", "bestaudio/best", "-x", "--audio-format", "wav",
           "-o", os.path.join(temp_dir, "yt_%(id)s.%(ext)s"),
           "--retries", "10", "--fragment-retries", "10",
           "--socket-timeout", "30", "--force-overwrites", "--no-warnings",
           "--newline", "--progress",
           "--progress-template", "download:ISOPROG %(progress._percent_str)s",
           "--print", "after_move:ISODONE %(id)s %(title)s",
           *_js_runtime_args(binary), *client_args]
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd += ["--ffmpeg-location", str(Path(ffmpeg).parent)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=_ytdlp_env(),
                            creationflags=_NO_WINDOW,
                            encoding="utf-8", errors="replace")
    done: tuple[str, str] | None = None
    errors: list[str] = []
    deadline = time.time() + _YTDLP_RUN_TIMEOUT_S
    converting = False
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("ISOPROG "):
            pct = line[8:].strip()
            progress(L("st_downloading", pct=pct))
            if pct.startswith("100") and not converting:
                converting = True
                progress(L("st_converting"))
        elif line.startswith("ISODONE "):
            vid, _, title = line[8:].partition(" ")
            done = (vid, title)
        elif line:
            errors.append(line)
        if time.time() > deadline:
            proc.kill()
            break
    proc.wait()
    if proc.returncode != 0 or done is None:
        msg = next((e for e in reversed(errors) if e.startswith("ERROR")),
                   errors[-1] if errors else f"exit {proc.returncode}")
        raise RuntimeError(msg)
    wav_path = os.path.join(temp_dir, f"yt_{done[0]}.wav")
    if not os.path.exists(wav_path):
        raise MediaError(L("err_yt_nofile"))
    return wav_path, done[1] or "YouTube Audio"


def download_youtube(url: str, temp_dir: str,
                     progress) -> tuple[str, str]:
    """
    Download the best available audio stream from a YouTube URL and
    convert it to WAV. Returns (wav_path, title).
    `progress(text)` is called with human-readable status updates.
    """
    binary = ytdlp_binary()
    if binary is None:
        log.warning("yt-dlp executable not found; using the Python module")
        return _download_with_module(url, temp_dir, progress)

    updated = update_ytdlp(binary, progress=progress)
    if not _js_runtime_args(binary):
        log.warning("No JavaScript runtime next to yt-dlp: YouTube formats "
                    "may be missing (see the yt-dlp EJS wiki)")
    last_exc: Exception | None = None
    for round_ in range(2):
        for n, client in enumerate(_YT_CLIENTS):
            if n or round_:
                progress(L("st_retry", n=n + 1, total=len(_YT_CLIENTS)))
            try:
                return _download_with_binary(binary, url, temp_dir, client,
                                             progress)
            except MediaError:
                raise
            except Exception as exc:
                last_exc = exc
                log.warning("yt-dlp attempt %d failed: %s", n + 1, exc)
        # Every client failed: YouTube probably changed. Update now (unless
        # that just happened) and try once more; otherwise give up.
        if round_ or updated or not update_ytdlp(binary, force=True,
                                                 progress=progress):
            break
    raise MediaError(L("err_yt", n=len(_YT_CLIENTS),
                       exc=last_exc)) from last_exc


def _download_with_module(url: str, temp_dir: str,
                          progress) -> tuple[str, str]:
    """Fallback: the yt_dlp Python module frozen into the build."""
    from yt_dlp import YoutubeDL   # local import: heavy module

    def hook(d):
        if d.get("status") == "downloading":
            pct = (d.get("_percent_str") or "").strip()
            progress(L("st_downloading", pct=pct))
        elif d.get("status") == "finished":
            progress(L("st_converting"))

    base_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(temp_dir, "yt_%(id)s.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "retries": 10,
        "fragment_retries": 10,
        "socket_timeout": 30,
        "overwrites": True,
    }
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        base_opts["ffmpeg_location"] = str(Path(ffmpeg).parent)

    # YouTube intermittently returns HTTP 403 (PO-token / SABR enforcement)
    # for some player clients; retry the whole download with alternative
    # clients before giving up.
    client_attempts: list[dict] = [
        {},                                                     # yt-dlp default
        {"extractor_args": {"youtube": {"player_client": ["android"]}}},
        {"extractor_args": {"youtube": {"player_client": ["tv"]}}},
    ]
    info = None
    last_exc: Exception | None = None
    for n, extra in enumerate(client_attempts):
        if n:
            progress(L("st_retry", n=n + 1, total=len(client_attempts)))
        try:
            with YoutubeDL({**base_opts, **extra}) as ydl:
                info = ydl.extract_info(url, download=True)
            if info is not None:
                break
        except Exception as exc:
            last_exc = exc
            log.warning("yt-dlp attempt %d failed: %s", n + 1, exc)
    if info is None:
        raise MediaError(L("err_yt", n=len(client_attempts),
                           exc=last_exc)) from last_exc
    if "entries" in info:                       # playlist -> first entry
        info = info["entries"][0]
    wav_path = os.path.join(temp_dir, f"yt_{info['id']}.wav")
    if not os.path.exists(wav_path):
        raise MediaError(L("err_yt_nofile"))
    return wav_path, info.get("title") or "YouTube Audio"


_SEPARATOR_CACHE: dict[str, object] = {}
# Loaded torch nets, keyed by model name: several presets (6 stems and
# 2 Stems+) share one net and must not load it twice.
_DEMUCS_MODEL_CACHE: dict[str, object] = {}

# Chunked separation keeps TensorFlow's peak memory flat regardless of track
# length: separating a whole 3.5 min song at once peaks at ~10 GB of commit
# in 5-stems mode, which kills 8 GB machines with "Graph execution error".
_CHUNK_S = 30.0          # seconds of audio fed to the model per prediction
_XFADE_S = 2.0           # crossfaded overlap between consecutive chunks

# A completed model download contains ".probe" plus these checkpoint files;
# anything less and TensorFlow either crashes mid-graph or silently runs
# with UNTRAINED weights (stems come out as the full mix at -6 dB).
_MODEL_FILES = (".probe", "checkpoint", "model.data-00000-of-00001",
                "model.index", "model.meta")

_OOM_MARKERS = ("oom when allocating", "resource exhausted",
                "resourceexhausted", "failed to allocate", "out of memory",
                "not enough memory", "bad_alloc", "defaultcpuallocator")
_CORRUPT_MODEL_MARKERS = ("data loss", "datalosserror", "checksum",
                          "corrupt", "unable to open table", "truncated",
                          "failed to find any matching files", "restor",
                          "pytorchstreamreader", "invalid load key",
                          "unexpected eof", "central directory")


def _demucs_parts(model_spec: str) -> tuple[str, str | None]:
    """Split a Demucs spec into (model name, solo source).
    "demucs:htdemucs_6s" -> ("htdemucs_6s", None)
    "demucs:htdemucs_6s:vocals" -> ("htdemucs_6s", "vocals")  # 2 Stems+
    """
    parts = model_spec.split(":")
    return parts[1], (parts[2] if len(parts) > 2 else None)


def _model_dir(model_spec: str) -> Path:
    return _MODELS_DIR / model_spec.split(":", 1)[1].split("-")[0]


def _model_is_broken(model_dir: Path) -> bool:
    """True when the model folder is missing checkpoint files or has
    empty ones (interrupted download/extraction)."""
    for name in _MODEL_FILES:
        f = model_dir / name
        if not f.exists() or f.stat().st_size == 0:
            return True
    return False


def _purge_model(model_spec: str) -> None:
    """Drop the cached separator and delete the model files so the next
    attempt re-downloads them from scratch."""
    _SEPARATOR_CACHE.pop(model_spec, None)
    if model_spec.startswith("demucs:"):
        # every preset built on this net has to be rebuilt after the purge
        _DEMUCS_MODEL_CACHE.pop(_demucs_parts(model_spec)[0], None)
        for spec in [s for s in _SEPARATOR_CACHE if s.startswith("demucs:")]:
            _SEPARATOR_CACHE.pop(spec, None)
        shutil.rmtree(_TORCH_DIR / "hub" / "checkpoints", ignore_errors=True)
    else:
        shutil.rmtree(_model_dir(model_spec), ignore_errors=True)


def _classify_separation_error(exc: Exception) -> str | None:
    """Map a TensorFlow/Spleeter failure to "oom", "corrupt" or None.
    TF wraps everything in a generic "Graph execution error", so the real
    cause has to be sniffed from the message text."""
    if isinstance(exc, MemoryError):
        return "oom"
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(m in text for m in _OOM_MARKERS):
        return "oom"
    if any(m in text for m in _CORRUPT_MODEL_MARKERS):
        return "corrupt"
    return None


def _prepare_separation_input(source_wav: str, temp_dir: str) -> str:
    """Return a 44.1 kHz stereo WAV for `source_wav`, converting through
    ffmpeg only when the source is at another rate / channel count."""
    info = sf.info(source_wav)
    if info.samplerate == 44100 and info.channels == 2:
        return source_wav
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise MediaError(L("err_no_ffmpeg"))
    out_wav = os.path.join(temp_dir, f"sep_input_{uuid.uuid4().hex[:12]}.wav")
    cmd = [ffmpeg, "-y", "-i", source_wav, "-vn", "-ar", "44100", "-ac", "2",
           "-acodec", "pcm_f32le", out_wav]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          creationflags=getattr(subprocess,
                                                "CREATE_NO_WINDOW", 0))
    if proc.returncode != 0 or not os.path.exists(out_wav):
        raise MediaError(L("err_decode", name=Path(source_wav).name,
                           err=proc.stderr[-400:]))
    return out_wav


class _DemucsSeparator:
    """Adapter exposing Spleeter's `.separate(waveform) -> dict` interface
    for a Demucs model, so `_separate_chunked` drives both engines. CPU
    only; apply_model already splits each call into ~8 s segments with
    overlap, keeping memory bounded.

    With `solo` set, only that source is kept and every other one is summed
    into a single "accompaniment" channel — the two-stem mode of Demucs
    itself (`--two-stems`), used by the v2.2 "2 Stems+" preset.
    """

    def __init__(self, model_name: str, solo: str | None = None):
        import torch                          # heavy imports, keep lazy
        from demucs.pretrained import get_model
        self._torch = torch
        # Shared across presets: the 6-stem and the 2-stem+ modes run the
        # same net, so they must not hold two copies of it in memory.
        model = _DEMUCS_MODEL_CACHE.get(model_name)
        if model is None:
            model = get_model(model_name)
            model.cpu()
            model.eval()
            _DEMUCS_MODEL_CACHE[model_name] = model
        self._model = model
        self.sources = list(model.sources)
        if solo is not None and solo not in self.sources:
            raise MediaError(L("err_stem_missing", name=solo))
        self._solo = solo
        self.outputs = ([solo, "accompaniment"] if solo else self.sources)

    def separate(self, waveform: np.ndarray) -> dict[str, np.ndarray]:
        from demucs.apply import apply_model
        torch = self._torch
        wav = torch.from_numpy(
            np.ascontiguousarray(waveform.T)).float()      # (2, n)
        # Demucs expects input normalized to zero mean / unit std
        # (same as demucs.separate does), undone on the way out.
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        wav = (wav - mean) / std
        with torch.no_grad():
            out = apply_model(self._model, wav[None], device="cpu",
                              shifts=0, split=True, overlap=0.25,
                              progress=False)[0]
        out = out * std + mean                # (n_sources, 2, n)
        arr = out.cpu().numpy()
        if self._solo is None:
            return {src: np.ascontiguousarray(arr[i].T)
                    for i, src in enumerate(self.sources)}
        i = self.sources.index(self._solo)
        rest = arr.sum(axis=0) - arr[i]       # (2, n)
        return {self._solo: np.ascontiguousarray(arr[i].T),
                "accompaniment": np.ascontiguousarray(rest.T)}


def _separate_chunked(sep, wav_path: str, instruments: list[str],
                      progress) -> dict[str, np.ndarray]:
    """
    Separate `wav_path` in _CHUNK_S-second chunks with an _XFADE_S linear
    crossfade at the seams. Returns {instrument: float32 array of shape
    (n_frames, 2)} at 44.1 kHz, same length as the input.
    """
    info = sf.info(wav_path)
    total, sr = info.frames, info.samplerate
    chunk = int(_CHUNK_S * sr)
    fade = int(_XFADE_S * sr)
    step = chunk - fade
    n_chunks = (1 + (total - chunk + step - 1) // step if total > chunk
                else 1)

    out = {inst: np.zeros((total, 2), np.float32) for inst in instruments}
    for ci in range(n_chunks):
        progress(L("st_sep_chunk", pct=int(100 * ci / n_chunks)))
        start = ci * step
        stop = min(start + chunk, total)
        seg, _sr = sf.read(wav_path, start=start, stop=stop,
                           dtype="float32", always_2d=True)
        result = sep.separate(seg)
        for inst in instruments:
            if inst not in result:
                raise MediaError(L("err_stem_missing", name=inst))
            arr = np.asarray(result[inst], dtype=np.float32)
            n = min(len(arr), total - start)
            buf = out[inst]
            if ci == 0:
                buf[:n] = arr[:n]
                continue
            f = min(fade, n)
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
            buf[start:start + f] *= 1.0 - ramp
            buf[start:start + f] += arr[:f] * ramp
            buf[start + f:start + n] = arr[f:n]
    return out


def separate_stems(source_wav: str, model_spec: str, stem_order: list[str],
                   temp_dir: str, progress,
                   allow_retry: bool = True) -> list[tuple[str, np.ndarray]]:
    """
    Run Spleeter on `source_wav` and return the stems, in `stem_order`,
    as (display_name, float32 array) pairs at 44.1 kHz.
    """
    is_demucs = model_spec.startswith("demucs:")
    progress(L("st_engine_demucs" if is_demucs else "st_engine"))

    sep = _SEPARATOR_CACHE.get(model_spec)
    if sep is None:
        if is_demucs:
            # torch.hub downloads atomically and demucs verifies the
            # checksum itself; a corrupted file surfaces as an exception
            # handled below (purge + retry).
            ckpt_dir = _TORCH_DIR / "hub" / "checkpoints"
            if not (ckpt_dir.exists() and any(ckpt_dir.glob("*.th"))):
                progress(L("st_model_dl"))
            sep = _DemucsSeparator(*_demucs_parts(model_spec))
        else:
            from spleeter.separator import Separator   # heavy, keep lazy
            # Guard against a partially-downloaded model: Spleeter skips
            # the download whenever the model directory exists (see
            # _MODEL_FILES).
            model_dir = _model_dir(model_spec)
            if model_dir.exists() and _model_is_broken(model_dir):
                log.warning("Removing broken model directory: %s", model_dir)
                shutil.rmtree(model_dir, ignore_errors=True)
            if not model_dir.exists():
                progress(L("st_model_dl"))
            sep = Separator(model_spec, multiprocess=False)
        _SEPARATOR_CACHE[model_spec] = sep

    prepared = _prepare_separation_input(source_wav, temp_dir)
    try:
        separated = _separate_chunked(sep, prepared, stem_order, progress)
    except MediaError:
        raise
    except Exception as exc:
        kind = _classify_separation_error(exc)
        if kind == "oom":
            raise MediaError(L("err_oom")) from exc
        if kind == "corrupt":
            log.warning("Model %s looks corrupted (%s); purging.",
                        model_spec, exc)
            _purge_model(model_spec)
            if allow_retry:
                progress(L("st_model_retry"))
                return separate_stems(source_wav, model_spec, stem_order,
                                      temp_dir, progress, allow_retry=False)
            raise MediaError(L("err_model_corrupt")) from exc
        raise

    return [(STEM_LABELS.get(inst, inst.capitalize()), separated[inst])
            for inst in stem_order]


def export_mix(mix: np.ndarray, samplerate: int, out_path: str,
               fmt: str, temp_dir: str) -> None:
    """
    Write the stereo mixdown to disk.
      fmt == "wav": PCM 16-bit, 44.1 kHz.
      fmt == "mp3": 320 kbps CBR (libmp3lame), 44.1 kHz.
    """
    if fmt == "wav" and samplerate == 44100:
        sf.write(out_path, mix, samplerate, subtype="PCM_16")
        return

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        if fmt == "wav":
            # fallback: correct bit depth, native rate (no resampler on hand)
            sf.write(out_path, mix, samplerate, subtype="PCM_16")
            return
        raise MediaError(L("err_mp3_ffmpeg"))

    tmp_wav = os.path.join(temp_dir, "export_master_f32.wav")
    sf.write(tmp_wav, mix, samplerate, subtype="FLOAT")
    if fmt == "wav":
        cmd = [ffmpeg, "-y", "-i", tmp_wav, "-ar", "44100",
               "-c:a", "pcm_s16le", out_path]
    else:
        cmd = [ffmpeg, "-y", "-i", tmp_wav, "-ar", "44100",
               "-c:a", "libmp3lame", "-b:a", "320k", out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          creationflags=getattr(subprocess,
                                                "CREATE_NO_WINDOW", 0))
    if proc.returncode != 0:
        raise MediaError(L("err_export", err=proc.stderr[-400:]))


# ---------------------------------------------------------------------------
# Song library (v2.3) — separated songs kept on disk and reopened offline
# ---------------------------------------------------------------------------
# One folder per song under the library root:
#   <root>/<title>/session.json      mode, key, BPM, beat grid, mixer, speed
#   <root>/<title>/01_vocals.flac …  one file per mixer channel (100% speed)
#   <root>/<title>/original.flac     the source, so it can be re-separated
# FLAC 24-bit is lossless at the mixer's resolution and about half the size
# of a WAV: an archive of lesson songs must not eat the disk.

SESSION_FILE = "session.json"
SESSION_FORMAT = 1
_SESSION_SUBTYPE = "PCM_24"
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL",
                   *(f"COM{i}" for i in range(1, 10)),
                   *(f"LPT{i}" for i in range(1, 10))}


def default_library_dir() -> Path:
    """Music/Isolate, wherever the system keeps the user's Music folder
    (Windows shell folder; on Linux the XDG `MUSIC` user dir, which is
    localized, e.g. ~/Músicas). Not Documents: Windows 11 often moves
    Documents into OneDrive, and a library of stems (100-300 MB per song)
    would fill the free 5 GB."""
    try:
        if _IS_WINDOWS:
            import ctypes
            buf = ctypes.create_unicode_buffer(260)
            # CSIDL_MYMUSIC = 13
            if (ctypes.windll.shell32.SHGetFolderPathW(None, 13, None, 0, buf)
                    == 0 and buf.value):
                return Path(buf.value) / _APP_NAME
        else:
            out = subprocess.run(["xdg-user-dir", "MUSIC"], capture_output=True,
                                 text=True, timeout=5).stdout.strip()
            # xdg-user-dir answers $HOME when the folder is not configured
            if out and Path(out) != Path.home():
                return Path(out) / _APP_NAME
    except Exception:
        pass
    return Path.home() / "Music" / _APP_NAME


def library_dir() -> Path:
    """Library root: the folder chosen by the user, else the default."""
    custom = _SETTINGS.get("library_dir")
    return Path(custom) if custom else default_library_dir()


def safe_folder_name(title: str) -> str:
    """A Windows-safe folder / file name for a song title."""
    name = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c
                   for c in title)
    name = " ".join(name.split()).strip(" .")[:80].strip(" .")
    if not name:
        name = _APP_NAME
    if name.split(".")[0].upper() in _RESERVED_NAMES:
        name = "_" + name
    return name


def unique_folder(target: Path) -> Path:
    """`target`, or "<target> (2)", "(3)"… — the first one not taken."""
    base, n, cand = target.name, 2, target
    while cand.exists():
        cand = target.with_name(f"{base} ({n})")
        n += 1
    return cand


def _write_audio(path: Path, data: np.ndarray, samplerate: int) -> float:
    """Write a FLAC 24-bit file; returns the scale to multiply back on
    load. A stem can overshoot 0 dBFS (the float mix clips only at the
    output) and integer FLAC cannot hold that, so such a stem is stored
    normalized to its peak instead of clipped."""
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    scale = peak if peak > 1.0 else 1.0
    sf.write(str(path), data / scale if scale != 1.0 else data, samplerate,
             subtype=_SESSION_SUBTYPE)
    return scale


def _read_audio(path: Path, scale: float) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if scale != 1.0:
        data *= np.float32(scale)
    return data, sr


def save_session(target: Path, title: str,
                 tracks: list[tuple[str, np.ndarray]], samplerate: int,
                 source_wav: str | None, state: dict, progress) -> Path:
    """
    Save a song to the folder `target` (replaced if it exists): one FLAC
    per mixer channel, given as (stem id, float32 array at 100% speed),
    the source audio, and session.json with `state` (mode, key, BPM, beat
    grid, mixer, speed, metronome). Everything is written to a sibling
    folder first and swapped in at the end, so a crash or a full disk
    never leaves half a song in place of a good one.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.saving-{uuid.uuid4().hex[:6]}")
    tmp.mkdir()
    try:
        n_files = len(tracks) + 1
        stems = []
        for i, (stem_id, data) in enumerate(tracks):
            progress(L("st_saving", pct=int(100 * i / n_files)))
            fname = f"{i + 1:02d}_{safe_folder_name(stem_id)}.flac"
            scale = _write_audio(tmp / fname, data, samplerate)
            stems.append({"id": stem_id, "file": fname, "scale": scale})
        source = None
        if len(stems) == 1 and stems[0]["id"] == "original":
            # not separated yet: the only channel IS the source
            source = {"file": stems[0]["file"], "scale": stems[0]["scale"]}
        elif source_wav and os.path.exists(source_wav):
            progress(L("st_saving", pct=int(100 * len(tracks) / n_files)))
            data, sr = sf.read(source_wav, dtype="float32", always_2d=True)
            source = {"file": "original.flac",
                      "scale": _write_audio(tmp / "original.flac", data, sr)}
        manifest = {
            "format": SESSION_FORMAT,
            "app_version": APP_VERSION,
            "title": title,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "samplerate": samplerate,
            "frames": int(max((len(d) for _, d in tracks), default=0)),
            "stems": stems,
            "source": source,
            **state,
        }
        (tmp / SESSION_FILE).write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False),
            encoding="utf-8")
        if target.exists():
            old = target.with_name(f".{target.name}.old-{uuid.uuid4().hex[:6]}")
            target.rename(old)
            tmp.rename(target)
            shutil.rmtree(old, ignore_errors=True)
        else:
            tmp.rename(target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return target


def read_manifest(folder: Path) -> dict:
    """session.json of a saved song, checked against the files on disk.
    Raises MediaError when the folder is not a usable session."""
    folder = Path(folder)
    try:
        m = json.loads((folder / SESSION_FILE).read_text(encoding="utf-8"))
        ok = (isinstance(m, dict)
              and int(m.get("format", 0)) <= SESSION_FORMAT
              and m.get("stems")
              and all((folder / s["file"]).is_file() for s in m["stems"]))
    except Exception:
        ok = False
    if not ok:
        raise MediaError(L("err_session_bad", name=folder.name))
    return m


def list_library(root: Path) -> list[tuple[Path, dict]]:
    """Every valid song under `root`, most recently saved first. Hidden
    folders (half-written saves, see save_session) are skipped."""
    root = Path(root)
    if not root.is_dir():
        return []
    songs = []
    for folder in root.iterdir():
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        try:
            songs.append((folder, read_manifest(folder)))
        except MediaError:
            log.warning("Skipping invalid library folder: %s", folder)
    songs.sort(key=lambda fm: fm[1].get("saved", ""), reverse=True)
    return songs


def load_session(folder: Path, temp_dir: str, progress
                 ) -> tuple[dict, list[tuple[str, np.ndarray]], int,
                            str | None]:
    """
    Read a saved song back: (manifest, [(stem id, array)], samplerate,
    source_wav). The source is copied to a float WAV in `temp_dir`, so
    re-separating it later never depends on the library folder (which the
    user may delete while the song is open).
    """
    folder = Path(folder)
    m = read_manifest(folder)
    sr0 = int(m.get("samplerate") or 44100)
    tracks = []
    for i, s in enumerate(m["stems"]):
        data, sr = _read_audio(folder / s["file"], float(s.get("scale", 1.0)))
        if sr != sr0:
            raise MediaError(L("err_session_bad", name=folder.name))
        tracks.append((s["id"], data))
    source_wav = None
    src = m.get("source")
    if src and (folder / src["file"]).is_file():
        data, sr = _read_audio(folder / src["file"],
                               float(src.get("scale", 1.0)))
        source_wav = os.path.join(temp_dir,
                                  f"session_src_{uuid.uuid4().hex[:12]}.wav")
        sf.write(source_wav, data, sr, subtype="FLOAT")
    return m, tracks, sr0, source_wav


def send_to_recycle_bin(path: Path) -> None:
    """Delete a song folder through the Recycle Bin / Trash, so a song
    removed by mistake can still come back: the Windows shell there, the
    freedesktop trash (`gio trash`) on Linux; plain delete as a last resort."""
    if not _IS_WINDOWS:
        gio = shutil.which("gio")
        if gio and subprocess.run([gio, "trash", str(path)],
                                  capture_output=True).returncode == 0 \
                and not Path(path).exists():
            return
        shutil.rmtree(path)
        return
    import ctypes
    from ctypes import wintypes

    class _SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
                    ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                    ("fFlags", ctypes.c_ushort),
                    ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p),
                    ("lpszProgressTitle", wintypes.LPCWSTR)]

    FO_DELETE = 3
    flags = 0x40 | 0x10 | 0x400 | 0x4   # ALLOWUNDO|NOCONFIRMATION|NOERRORUI|SILENT
    # pFrom is a double-NUL-terminated list
    op = _SHFILEOPSTRUCTW(None, FO_DELETE, str(Path(path).resolve()) + "\0",
                          None, flags, False, None, None)
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if rc != 0 or op.fAnyOperationsAborted or Path(path).exists():
        raise OSError(f"SHFileOperationW failed (0x{rc:x})")


# Playback speeds offered for practice (fraction of the original tempo).
# 50% and 60% were dropped after use: too slow to be practical to play
# along. ffmpeg's atempo would go down to 0.5 in a single stage anyway.
SPEED_STEPS = (0.7, 0.8, 0.9, 1.0)
_STRETCH_BLOCK = 1 << 16          # frames per pipe write


def time_stretch_tracks(arrays: list[np.ndarray], samplerate: int,
                        speed: float) -> list[np.ndarray]:
    """
    Change the tempo of every track by `speed` (SPEED_STEPS) keeping the
    pitch, through ffmpeg's `atempo` (WSOLA, which keeps the attacks of
    drums intact better than a phase vocoder).

    All tracks go through ONE multichannel stream on purpose: atempo picks
    its splice points from a downmix of every channel, so the stems get
    identical splices and stay phase-locked to each other. Stretched one
    by one, each stem would splice somewhere else and their sum would smear.

    Input: float32 (n, 2) arrays of equal length. Output: views of one
    (round(n / speed), 2 * len(arrays)) buffer, one stereo pair per track.
    Audio is streamed through pipes, so memory stays at the output size.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise MediaError(L("err_speed_ffmpeg"))
    n = len(arrays[0])
    ch = 2 * len(arrays)
    n_out = int(round(n / speed))
    out = np.zeros((n_out, ch), dtype=np.float32)
    cmd = [ffmpeg, "-v", "error", "-f", "f32le", "-ar", str(samplerate),
           "-ac", str(ch), "-i", "pipe:0", "-af", f"atempo={speed:.4f}",
           "-f", "f32le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=getattr(subprocess,
                                                  "CREATE_NO_WINDOW", 0))
    err: list[bytes] = []

    def feed() -> None:
        try:
            for i in range(0, n, _STRETCH_BLOCK):
                block = np.concatenate(
                    [a[i:i + _STRETCH_BLOCK] for a in arrays], axis=1)
                proc.stdin.write(block.astype(np.float32, copy=False)
                                 .tobytes())
        except (BrokenPipeError, OSError):
            pass                      # ffmpeg died: reported below
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def drain_err() -> None:
        err.append(proc.stderr.read())

    threads = [threading.Thread(target=feed, daemon=True),
               threading.Thread(target=drain_err, daemon=True)]
    for t in threads:
        t.start()
    # read straight into the output buffer; whole frames, no reassembly
    buf = memoryview(out).cast("B")
    got = 0
    while got < len(buf):
        k = proc.stdout.readinto(buf[got:got + (1 << 22)])
        if not k:
            break
        got += k
    while proc.stdout.read(1 << 20):  # atempo may overshoot by a few frames
        pass
    proc.wait()
    for t in threads:
        t.join()
    if proc.returncode != 0:
        msg = (err[0] if err else b"").decode("utf-8", "replace")
        raise MediaError(L("err_speed", err=msg[-400:]))
    return [out[:, 2 * k:2 * k + 2] for k in range(len(arrays))]


# ---------------------------------------------------------------------------
# Musical analysis: key & BPM detection
# ---------------------------------------------------------------------------

# Krumhansl-Kessler key profiles (perceptual pitch-class weights, index 0 =
# tonic). Reference: Krumhansl, "Cognitive Foundations of Musical Pitch",
# Oxford University Press, 1990.
KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                            2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                            2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F",
               "F#", "G", "G#", "A", "A#", "B"]


def _stft_mag(mono: np.ndarray, sr: int, n_fft: int,
              hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude STFT. Returns (frames x bins) and the bin frequencies."""
    n = (len(mono) - n_fft) // hop + 1
    if n <= 0:
        return (np.zeros((0, n_fft // 2 + 1), np.float32),
                np.fft.rfftfreq(n_fft, 1.0 / sr))
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = mono[idx] * np.hanning(n_fft).astype(np.float32)
    return np.abs(np.fft.rfft(frames, axis=1)), np.fft.rfftfreq(n_fft, 1.0 / sr)


# Onset-envelope resolution. The hop is the quantization step of every
# beat time, so it caps how tightly the click can sit on the kick:
# 256 samples = 5.8 ms at 44.1 kHz (512 was 11.6 ms and audibly loose).
_ONSET_NFFT = 1024
_ONSET_HOP = 256
# Frame -> time correction. A frame spans [k*hop, k*hop + n_fft) and its
# Hann window peaks at the middle, so the flux of a transient starting at
# sample s peaks on the frame with k*hop + n_fft/2 ~ s: the onset is
# n_fft/(2*hop) frames LATER than the frame's start index (hence the
# negative sign below). Measured against synthetic kicks in the tests.
_ONSET_LAG_FRAMES = -(_ONSET_NFFT / (2.0 * _ONSET_HOP))
# Tempo prior (Ellis 2007): most music is heard around 120 BPM; the width
# is generous (octaves) so genuinely slow or fast tracks still win when
# the evidence is there.
_TEMPO_PRIOR_BPM = 120.0
_TEMPO_PRIOR_OCT = 1.2


def _percussive_weights(freqs: np.ndarray) -> np.ndarray:
    """
    Per-bin weights that emphasize the percussive part of the spectrum:
    the kick band and the snare/hat transient band count double, while
    250 Hz - 2 kHz — where sustained vocals and harmonic instruments live
    — is halved. Sub-band onset weighting is standard practice (Klapuri
    1999); the vocal de-emphasis follows Zapata & Gómez (2013), who show
    predominant vocals mislead the onset envelope of a full mix.
    """
    w = np.ones_like(freqs, dtype=np.float32)
    w[freqs < 150.0] = 2.0                                # kick
    w[(freqs >= 250.0) & (freqs < 2000.0)] = 0.5          # voice / harmony
    w[(freqs >= 2000.0) & (freqs < 10000.0)] = 2.0        # snare / hats
    w[freqs >= 12000.0] = 0.7                             # hiss
    return w


def _onset_envelope(mono: np.ndarray, sr: int,
                    n_fft: int = _ONSET_NFFT, hop: int = _ONSET_HOP,
                    percussive: bool = True) -> np.ndarray:
    """
    Spectral-flux onset envelope of the WHOLE signal, computed in ~30 s
    chunks so the strided STFT never materializes a huge frame matrix.
    Envelope frame k covers samples [k*hop, k*hop + n_fft); see
    _ONSET_LAG_FRAMES for the frame -> time convention.

    With `percussive` (the default) the flux is taken on log-compressed
    magnitudes and weighted per band: log compression keeps a quiet
    hi-hat from being buried under a loud chorus, and the band weights
    favour drums over voice. Set it False for a plain, unweighted flux.
    """
    step = max(hop, (int(30.0 * sr) // hop) * hop)
    parts: list[np.ndarray] = []
    prev_last: np.ndarray | None = None
    weights: np.ndarray | None = None
    ref = 0.0                        # log-compression reference level
    for start in range(0, max(1, len(mono) - n_fft + 1), step):
        seg = mono[start:start + step + n_fft - hop]
        mag, freqs = _stft_mag(seg, sr, n_fft=n_fft, hop=hop)
        if len(mag) == 0:
            break
        if percussive:
            if weights is None:
                weights = _percussive_weights(freqs)
                pos = mag[mag > 0.0]
                # one reference for the whole track, taken from the first
                # chunk, so the compression is consistent across chunks
                ref = float(np.median(pos)) if len(pos) else 1.0
                ref = ref if ref > 1e-12 else 1.0
            mag = np.log1p(mag / ref) * weights
        prev = mag[:1] if prev_last is None else prev_last
        flux = np.maximum(mag - np.vstack([prev, mag[:-1]]), 0.0).sum(axis=1)
        if prev_last is None:
            flux[0] = 0.0            # no predecessor for the first frame
        prev_last = mag[-1:]
        parts.append(flux.astype(np.float32))
    if not parts:
        return np.zeros(0, np.float32)
    return np.concatenate(parts)


def _bpm_from_flux(flux: np.ndarray,
                   fps: float) -> tuple[float, float] | None:
    """
    (bpm, period_frames) from the autocorrelation of the onset envelope,
    searched over 60-200 BPM (folded into 70-180 when ambiguous). FFT
    autocorrelation keeps full-track envelopes O(n log n).
    """
    if len(flux) < 64:
        return None
    x = flux - flux.mean()
    if not np.any(x):
        return None
    nfft = 1 << int(np.ceil(np.log2(2 * len(x))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, nfft)) ** 2)[:len(x)]
    lag_min = max(2, int(round(60.0 * fps / 200.0)))     # 200 BPM
    lag_max = min(int(round(60.0 * fps / 60.0)), len(ac) - 2)  # 60 BPM
    if lag_max <= lag_min + 2:
        return None
    # Tempo prior: the raw autocorrelation of a drum pattern peaks at
    # every metrical level (half beat, beat, bar) and the longer lags
    # often win, which is how a 100 BPM loop used to read as 66.7. A
    # log-Gaussian weighting centred on 120 BPM picks the perceptually
    # dominant level instead (Ellis 2007, "Beat Tracking by Dynamic
    # Programming").
    lags = np.arange(lag_min, lag_max + 1)
    prior = np.exp(-0.5 * (np.log2((60.0 * fps / lags) / _TEMPO_PRIOR_BPM)
                           / _TEMPO_PRIOR_OCT) ** 2)
    lag = lag_min + int(np.argmax(ac[lag_min:lag_max + 1] * prior))
    a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]     # parabolic refinement
    denom = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denom if denom != 0.0 else 0.0
    period = lag + float(np.clip(delta, -0.5, 0.5))
    bpm = 60.0 * fps / period
    return float(bpm), float(period)


def detect_bpm(mono: np.ndarray, sr: int) -> float | None:
    """Tempo estimate in BPM (scalar convenience wrapper)."""
    hop = _ONSET_HOP
    res = _bpm_from_flux(_onset_envelope(mono, sr, hop=hop), sr / hop)
    return round(res[0], 1) if res else None


def detect_beats(mono: np.ndarray,
                 sr: int) -> tuple[float, np.ndarray] | None:
    """
    Beat grid for the whole signal: (bpm, beat times in seconds).

    Global tempo comes from the autocorrelation of the spectral-flux
    envelope; the beat PHASE is chosen by comb alignment over the WHOLE
    envelope; each subsequent beat is predicted one period ahead and then
    snapped onto the strongest nearby flux peak (sub-frame accurate),
    which is what makes the click sit on the kick and still follow gentle
    tempo drift. Percussive input gives the most reliable grid (Gkiokas
    et al. 2012); the caller should prefer a drums stem when one is
    audible, and otherwise keep vocals out of the source signal (Zapata &
    Gómez 2013).
    """
    hop = _ONSET_HOP
    fps = sr / hop
    flux = _onset_envelope(mono, sr, hop=hop)
    res = _bpm_from_flux(flux, fps)
    if res is None:
        return None
    bpm, period = res                    # period in envelope frames
    if period < 4.0:
        return None
    # phase: comb over the ENTIRE envelope (an earlier version only used
    # the first 16 beats, so a quiet or rubato intro skewed the whole grid)
    best_o = _comb_phase(flux, period)
    half = max(1, int(round(0.12 * period)))
    pos_flux = flux[flux > 0]
    med = float(np.median(pos_flux)) if len(pos_flux) else 0.0

    # Note on the metrical level: with hats on the eighths, both the beat
    # and the eighth are valid pulses, and the tempo prior settles near
    # 120 BPM. Measured strength of the two levels does not separate a
    # right from a wrong choice (ratios overlap), so no heuristic guesses
    # here — the UI offers a ÷2 / ×2 switch and the musician decides.

    # predictive walk, snapping onto the onset peak within ±12% of the
    # period (a narrow window: it can only lock onto the beat's own
    # transient, not onto a syncopation)
    beats: list[float] = []
    t = float(best_o)
    while t < len(flux):
        c = int(round(t))
        lo, hi = max(0, c - half), min(len(flux), c + half + 1)
        if hi > lo:
            pk = lo + int(np.argmax(flux[lo:hi]))
            if flux[pk] > 1.5 * med:     # only snap to a real onset
                t = _parabolic_peak(flux, pk)
        beats.append(t)
        t += period
    if len(beats) < 2:
        return None
    # frame -> time: frame k spans [k*hop, k*hop + n_fft), and the flux
    # of a transient peaks on the frame that already contains it, so the
    # onset sits _ONSET_LAG_FRAMES frames before the frame index. The
    # constant is measured against synthetic clicks (see the beat tests).
    times = ((np.asarray(beats, dtype=np.float64) - _ONSET_LAG_FRAMES)
             * hop / sr)
    return round(float(bpm), 1), np.maximum(times, 0.0)


def _comb_phase(flux: np.ndarray, period: float) -> int:
    """Beat offset (in frames) whose comb collects the most onset energy."""
    best_o, best_s = 0, -1.0
    for o in range(max(1, int(round(period)))):
        idx = np.round(np.arange(o, len(flux) - 0.5, period)).astype(int)
        s = float(flux[idx].sum())
        if s > best_s:
            best_s, best_o = s, o
    return best_o


def _parabolic_peak(y: np.ndarray, i: int) -> float:
    """Sub-sample peak position around index i by parabolic fit."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = float(y[i - 1]), float(y[i]), float(y[i + 1])
    den = a - 2.0 * b + c
    if den == 0.0:
        return float(i)
    return i + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


_LAG_WINDOW_S = 90.0     # original-time excerpt used to measure the lag
_LAG_MAX_S = 0.060       # search range, either side
_LAG_HOP = 128           # 2.9 ms envelope frames (sub-frame by parabola)


def measure_stretch_lag(orig: np.ndarray, stretched: np.ndarray, sr: int,
                        speed: float) -> float:
    """
    Where the time-stretched audio really is, relative to t / speed.

    atempo does not hand events back exactly at t / speed: its splices
    move them by ~2..16 ms, and HOW much depends on the material (the
    splice search runs on the content, so sustained tones and drums pull
    it differently — measured on 7 synthetic mixes). A fixed constant
    cannot fix that, so the offset is measured on every stretch: the
    onset envelope of the original, mapped to the stretched timeline, is
    cross-correlated with the envelope of the stretched audio itself.

    Returns seconds (positive = the stretched audio is late); 0.0 when the
    excerpt has no clear onsets to lock to (silence, pads).
    """
    n_o = min(len(orig), int(_LAG_WINDOW_S * sr))
    n_s = min(len(stretched), int(round(n_o / speed)))
    e_o = _onset_envelope(orig[:n_o], sr, hop=_LAG_HOP)
    e_s = _onset_envelope(stretched[:n_s], sr, hop=_LAG_HOP)
    if len(e_o) < 8 or len(e_s) < 8:
        return 0.0
    # stretched frame k is centred on sample k*hop + n_fft/2, which shows
    # original sample (k*hop + n_fft/2) * speed; map through the frame
    # CENTRES — scaling the frame index alone would also scale the half
    # window and bias the lag by n_fft/2 * (1/speed - 1)
    half = _ONSET_NFFT / 2.0
    src = ((np.arange(len(e_s)) * _LAG_HOP + half) * speed - half) / _LAG_HOP
    e_m = np.interp(src, np.arange(len(e_o)), e_o)
    e_m = e_m - e_m.mean()
    e_s = e_s - e_s.mean()
    max_lag = int(round(_LAG_MAX_S * sr / _LAG_HOP))
    if len(e_s) <= 2 * max_lag + 8:
        return 0.0
    core = slice(max_lag, len(e_s) - max_lag)
    ref = e_s[core]
    xc = np.array([float(np.dot(ref, e_m[max_lag - L:len(e_s) - max_lag - L]))
                   for L in range(-max_lag, max_lag + 1)])
    i = int(np.argmax(xc))
    norm = float(np.linalg.norm(ref) * np.linalg.norm(e_m[core])) or 1.0
    if xc[i] / norm < 0.3:                 # nothing to lock onto
        return 0.0
    return (_parabolic_peak(xc, i) - max_lag) * _LAG_HOP / sr


def scale_beat_grid(beats: np.ndarray, mult: float) -> np.ndarray:
    """
    Same grid at another metrical level, keeping the phase locked:
    mult=2 adds the midpoints (eighths), mult=0.5 keeps every other beat.
    Tempo tracking cannot know which level the musician wants to hear —
    both are musically valid — so this is a UI control, not a guess.
    """
    if beats is None or len(beats) < 2 or mult == 1.0:
        return beats
    if mult == 2.0:
        mid = 0.5 * (beats[:-1] + beats[1:])
        out = np.empty(len(beats) + len(mid), dtype=beats.dtype)
        out[0::2], out[1::2] = beats, mid
        return out
    if mult == 0.5:
        return beats[::2]
    return beats


def render_click_track(beat_times: np.ndarray, n_frames: int,
                       sr: int) -> np.ndarray:
    """
    Mono float32 metronome buffer on the tracks' timeline: a short 1 kHz
    decaying sine burst on every beat (classic click), full-scale 0.9.
    """
    click = np.zeros(n_frames, dtype=np.float32)
    dur = max(8, int(0.030 * sr))
    t = np.arange(dur, dtype=np.float32) / sr
    burst = (0.9 * np.sin(2.0 * np.pi * 1000.0 * t)
             * np.exp(-t / 0.008)).astype(np.float32)
    for bt in beat_times:
        i = int(round(bt * sr))
        if 0 <= i < n_frames:
            m = min(dur, n_frames - i)
            click[i:i + m] += burst[:m]
    np.clip(click, -1.0, 1.0, out=click)
    return click


def _pick_beat_source(audible: list, n_frames: int) -> np.ndarray | None:
    """
    Choose what the beat tracker listens to, from the audible stems:

      1. the DRUMS stem, when it is audible and not silent — percussive
         material carries the pulse (Gkiokas et al. 2012; Chiu 2021);
      2. otherwise the audible mix WITHOUT the vocals stem — predominant
         vocals push the onset envelope around and make the tempo read
         high (Zapata & Gómez 2013), which is exactly what showed up in
         testing when the voice was up;
      3. otherwise None, and the caller falls back to the full audible mix.

    Returns a mono, post-fader buffer.
    """
    def mono_of(track) -> np.ndarray:
        return track.orig.mean(axis=1) * track.gain   # original speed

    def loud(x: np.ndarray) -> bool:
        return float(np.sqrt(np.mean(x * x))) > 1e-4

    for t in audible:
        if t.name == STEM_LABELS["drums"]:
            d = mono_of(t)
            if loud(d):
                return d
            break

    rest = [t for t in audible if t.name != STEM_LABELS["vocals"]]
    if not rest or len(rest) == len(audible):
        return None                      # nothing to drop: use the mix
    out = np.zeros(n_frames, dtype=np.float32)
    for t in rest:
        out += mono_of(t)
    return out if loud(out) else None


def detect_key(mono: np.ndarray, sr: int) -> str | None:
    """
    Musical key estimate ("A minor", "F# major", ...) by correlating the
    WHOLE-signal average chromagram with the 24 Krumhansl-Kessler key
    profiles. Full-track accumulation (in ~60 s STFT chunks, memory-flat)
    follows the industry convention — KeyFinder, Essentia and madmom all
    report one global key computed over the entire track.
    """
    n_fft, hop = 4096, 2048
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (freqs >= 55.0) & (freqs <= 2000.0)
    pcs = np.round(69.0 + 12.0 * np.log2(freqs[band] / 440.0)).astype(int) % 12
    chroma = np.zeros(12, dtype=np.float64)
    step = max(hop, (int(60.0 * sr) // hop) * hop)
    for start in range(0, max(1, len(mono) - n_fft + 1), step):
        seg = mono[start:start + step + n_fft - hop]
        mag, _ = _stft_mag(seg, sr, n_fft=n_fft, hop=hop)
        if len(mag) == 0:
            break
        energy = (mag[:, band] ** 2).sum(axis=0).astype(np.float64)
        chroma += np.bincount(pcs, weights=energy, minlength=12)
    if chroma.sum() <= 0.0 or np.ptp(chroma) == 0.0:
        return None
    best_r, best_name = -2.0, None
    for tonic in range(12):
        for profile, mode in ((KRUMHANSL_MAJOR, "major"),
                              (KRUMHANSL_MINOR, "minor")):
            r = float(np.corrcoef(np.roll(profile, tonic), chroma)[0, 1])
            if r > best_r:
                best_r, best_name = r, f"{PITCH_NAMES[tonic]} {mode}"
    return best_name

