# Isolate — Stem Splitter & Multi-Track Mixer

**🇧🇷 Português** · [🇺🇸 English](#-english)

App desktop para **Windows e Linux**, **100% local e gratuito**, que separa uma
música em stems (vocais, bateria, baixo, guitarra, piano, outros) e abre tudo num
mixer multi-track estilo DAW, com playback sincronizado em tempo real,
detecção automática de tom e BPM, e export do seu mix. Interface em
**português e inglês** (seletor PT/EN no rodapé).

![Isolate em uso](docs/screenshot.png)

## Recursos

- **Separação de stems** em quatro modos:
  - **2 stems** (voz / acompanhamento) com
    [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs`): soma
    tudo que não é voz num canal só. Medido contra o ground truth do
    MUSDB18 (30 faixas), a voz sai **+2,5 dB de SDR** acima do que se
    conseguia antes, ao custo de ser mais lento — é a melhor escolha para
    karaokê e playback.
  - **4 ou 5 stems** com [Spleeter](https://github.com/deezer/spleeter)
    (Deezer), modelos de alta fidelidade (16 kHz).
  - **6 stems** com Demucs (`htdemucs_6s`), **que separa a guitarra**.
- **Mixer multi-track em dois layouts**: *Linhas* (canais horizontais) ou
  *Canais* (faders verticais estilo console, todos os stems visíveis de uma
  vez em telas de notebook). Fader de ganho, mute e solo por stem, canal
  MASTER, VU meters LED com peak-hold — tudo em tempo real, sample-accurate.
- **Análise musical**: tom (perfis de Krumhansl-Kessler) e BPM
  (autocorrelação de spectral flux) detectados automaticamente, em NumPy puro.
- **Metrônomo sincronizado**: click travado na grade de batidas detectada
  (pulso vindo da bateria separada), com volume próprio e seleção de nível
  ÷2 / 1× / ×2. Ao exportar, sai também um `_metronome.wav` na mesma linha
  do tempo, para abrir num DAW ao lado do mix.
- **Velocidade de prática**: toque junto em 70%, 80% ou 90% do andamento
  original **sem mudar o tom**. Todas as stems são esticadas juntas (ficam
  travadas entre si) e o metrônomo acompanha o novo andamento. O export
  sai sempre na velocidade original.
- **Biblioteca de músicas**: *Salvar na biblioteca* guarda a música
  separada, com stems, tom, BPM, metrônomo, mixer e velocidade; depois é
  só abrir pela *Biblioteca* e continuar de onde parou, **offline e sem
  separar de novo**. Cada música vira uma pasta em `Músicas/Isolate`
  (stems em FLAC 24-bit, sem perda), e a pasta pode ser trocada no app.
- **Entrada flexível**: arraste um arquivo (`.wav .flac .mp3 .m4a .mp4`), navegue,
  ou cole uma URL do YouTube (via yt-dlp).
- **Export**: WAV 16-bit/44.1 kHz ou MP3 320 kbps CBR do mix atual.
- **Idioma selecionável**: português (BR) ou inglês.
- **Offline e privado**: nada sai da sua máquina; os modelos são baixados
  uma única vez no primeiro uso.

## Requisitos de sistema

|              | Mínimo                              | Recomendado                        |
|--------------|-------------------------------------|------------------------------------|
| **Sistema**  | Windows 10 64-bit, ou Linux x86_64 de 2020 em diante | Windows 10/11 64-bit, ou Linux recente |
| **CPU**      | x64 com suporte a AVX (Intel/AMD de ~2012 em diante) | 4+ núcleos (ex.: Core i5 / Ryzen 5) |
| **RAM**      | 4 GB                                | 8 GB ou mais                       |
| **Disco**    | ~3 GB livres                        | 4 GB livres, de preferência SSD    |
| **GPU**      | Não é necessária — tudo roda em CPU | —                                  |

## Baixar e usar

Baixe a versão do seu sistema na
[página de releases](https://github.com/mc-acoustics/Isolate/releases/latest):

- **Windows**: `Isolate-vX-win64.zip`. Descompacte e abra o `Isolate.exe`.
- **Linux**: `Isolate-vX-x86_64.AppImage`, um arquivo único que não precisa
  instalar nada. Dê permissão de execução e abra:

  ```bash
  chmod +x Isolate-v*-x86_64.AppImage
  ./Isolate-v*-x86_64.AppImage
  ```

  Roda nas distribuições de 2020 em diante (Ubuntu 20.04+, Debian 11+,
  Fedora, Mint, Arch, openSUSE...), em X11 ou Wayland (pelo XWayland, que já
  vem no GNOME e no KDE Plasma). Testado no Fedora 45 com KDE Plasma em
  Wayland.

Se algo não funcionar, dois diagnósticos rodam no terminal, inclusive sem
ambiente gráfico: `--audio-check` (som) e `--selftest musica.wav`
(separação).

## Rodar a partir do código

Veja o passo a passo em [SETUP.md](SETUP.md). Resumo:

```bat
REM Requer Python 3.10 (TensorFlow/Spleeter não suportam 3.12+)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

O ffmpeg precisa estar no PATH (para MP3/M4A/MP4, YouTube e export MP3).

## Build do executável

```bat
.venv\Scripts\activate
build.bat
```

Gera `dist\Isolate\Isolate.exe` (one-dir). O script embute **exclusivamente
a build LGPL do ffmpeg** ([BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds),
extraída em `%LOCALAPPDATA%\Isolate\ffmpeg-lgpl\`) e gera a pasta
`licenses\` com os textos de licença de todas as dependências.

**Linux (AppImage)**, num container descartável do Ubuntu 20.04 (assim o
AppImage roda em qualquer distribuição a partir dessa geração):

```bash
docker run --rm -v "$PWD":/src -w /src ubuntu:20.04 bash build-linux.sh
```

Gera `Isolate-v<versão>-x86_64.AppImage`, com as mesmas regras do Windows:
só o ffmpeg LGPL e os textos de licença de todas as dependências.

## Licença

[GPLv3](LICENSE). Dependências principais: Spleeter (MIT), TensorFlow
(Apache-2.0), CustomTkinter (MIT), yt-dlp (Unlicense), ffmpeg (LGPLv3,
binário separado e substituível).

## Avisos

- Ferramenta **educacional**, para prática musical, estudo de mixagem e
  análise. Separar material protegido por direitos autorais exige
  autorização dos detentores; o resultado é responsabilidade do usuário.
- Baixar conteúdo do YouTube pode violar os Termos de Serviço da
  plataforma. Use o recurso apenas com conteúdo próprio ou licenciado.

---

# 🇺🇸 English

[🇧🇷 Português](#isolate--stem-splitter--multi-track-mixer) · **🇺🇸 English**

A **100% local and free** desktop app for **Windows and Linux** that splits a song
into stems (vocals, drums, bass, guitar, piano, other) and opens everything in a
DAW-style multi-track mixer, with real-time synchronized playback,
automatic key and BPM detection, and mix export. Interface available in
**Portuguese and English** (PT/EN selector in the footer).

![Isolate — English UI](docs/screenshot-en.png)

## Features

- **Stem separation** in four modes:
  - **2 stems** (vocals / accompaniment) with
    [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs`): every
    non-vocal source is summed back into a single channel. Measured against
    MUSDB18 ground truth (30 tracks), vocals come out **+2.5 dB SDR** above
    what was possible before, at the cost of being slower — the best pick
    for karaoke and backing tracks.
  - **4 or 5 stems** with [Spleeter](https://github.com/deezer/spleeter)
    (Deezer), high-fidelity models (16 kHz).
  - **6 stems** with Demucs (`htdemucs_6s`), **which separates the guitar**.
- **Multi-track mixer, two layouts**: *Rows* (horizontal channels) or
  *Strips* (vertical console faders, every stem visible at once on laptop
  screens). Gain fader, mute and solo per stem, MASTER channel, LED VU
  meters with peak-hold — all real-time, sample-accurate.
- **Musical analysis**: key (Krumhansl-Kessler profiles) and BPM
  (spectral-flux autocorrelation) detected automatically, in pure NumPy.
- **Synced metronome**: the click is locked to the detected beat grid (the
  pulse comes from the separated drums), with its own volume and a
  ÷2 / 1× / ×2 level switch. Exporting also writes a `_metronome.wav` on
  the same timeline, to drop into a DAW next to the mix.
- **Practice speed**: play along at 70%, 80% or 90% of the original tempo
  **without changing the key**. All stems are stretched together (they
  stay locked to each other) and the metronome follows the new tempo.
  Exports always come out at the original speed.
- **Song library**: *Save to library* keeps the separated song, with its
  stems, key, BPM, metronome, mixer and speed; later just open it from
  the *Library* and pick up where you left off, **offline, with no
  re-separation**. Each song is a folder under `Music/Isolate` (stems as
  lossless 24-bit FLAC), and the folder can be changed in the app.
- **Flexible input**: drag & drop a file (`.wav .flac .mp3 .m4a .mp4`), browse,
  or paste a YouTube URL (via yt-dlp).
- **Export**: WAV 16-bit/44.1 kHz or MP3 320 kbps CBR of the current mix.
- **Selectable language**: Portuguese (BR) or English.
- **Offline and private**: nothing leaves your machine; models are
  downloaded once on first use.

## System requirements

|             | Minimum                              | Recommended                         |
|-------------|--------------------------------------|-------------------------------------|
| **OS**      | Windows 10 64-bit, or x86_64 Linux from 2020 onwards | Windows 10/11 64-bit, or a recent Linux |
| **CPU**     | x64 with AVX support (Intel/AMD from ~2012 onwards) | 4+ cores (e.g. Core i5 / Ryzen 5) |
| **RAM**     | 4 GB                                 | 8 GB or more                        |
| **Storage** | ~3 GB free                           | 4 GB free, preferably on an SSD     |
| **GPU**     | Not required — everything runs on CPU | —                                  |

## Download and use

Get the build for your system from the
[releases page](https://github.com/mc-acoustics/Isolate/releases/latest):

- **Windows**: `Isolate-vX-win64.zip`. Unzip it and open `Isolate.exe`.
- **Linux**: `Isolate-vX-x86_64.AppImage`, a single file with nothing to
  install. Make it executable and open it:

  ```bash
  chmod +x Isolate-v*-x86_64.AppImage
  ./Isolate-v*-x86_64.AppImage
  ```

  Runs on distributions from 2020 onwards (Ubuntu 20.04+, Debian 11+,
  Fedora, Mint, Arch, openSUSE...), on X11 or Wayland (through XWayland,
  which GNOME and KDE Plasma ship by default). Tested on Fedora 45 with KDE
  Plasma on Wayland.

If something doesn't work, two diagnostics run from the terminal, even with
no graphical session: `--audio-check` (sound) and `--selftest song.wav`
(separation).

## Run from source

See the step-by-step guide in [SETUP.md](SETUP.md). Summary:

```bat
REM Requires Python 3.10 (TensorFlow/Spleeter do not support 3.12+)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

ffmpeg must be on PATH (for MP3/M4A/MP4, YouTube and MP3 export).

## Building the executable

```bat
.venv\Scripts\activate
build.bat
```

Produces `dist\Isolate\Isolate.exe` (one-dir). The script bundles
**exclusively the LGPL ffmpeg build**
([BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds), extracted
under `%LOCALAPPDATA%\Isolate\ffmpeg-lgpl\`) and generates the `licenses\`
folder with the license texts of every dependency.

**Linux (AppImage)**, in a throwaway Ubuntu 20.04 container (so the
AppImage runs on every distribution from that generation on):

```bash
docker run --rm -v "$PWD":/src -w /src ubuntu:20.04 bash build-linux.sh
```

Produces `Isolate-v<version>-x86_64.AppImage`, under the same rules as
Windows: only the LGPL ffmpeg, plus the license texts of every dependency.

## License

[GPLv3](LICENSE). Main dependencies: Spleeter (MIT), TensorFlow
(Apache-2.0), CustomTkinter (MIT), yt-dlp (Unlicense), ffmpeg (LGPLv3,
separate and replaceable binary).

## Disclaimers

- **Educational** tool for musical practice, mix studies and analysis.
  Separating copyrighted material requires authorization from the rights
  holders; the output is the user's responsibility.
- Downloading content from YouTube may violate the platform's Terms of
  Service. Use that feature only with your own or licensed content.
