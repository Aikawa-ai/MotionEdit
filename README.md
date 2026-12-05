# MotionEdit

[![Tests](https://github.com/Aikawa-ai/MotionEdit/actions/workflows/test.yml/badge.svg)](https://github.com/Aikawa-ai/MotionEdit/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab.svg)](pyproject.toml)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078d4.svg)](#requirements)
[![UI Languages](https://img.shields.io/badge/UI-EN%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-10b981.svg)](#key-features)

**Non-destructive FBX motion editor with a FilmCraft / Premiere-style NLE timeline, dual Source/Program 3D monitors, SOMA character preview, and optional local AI inbetweening via MotionBricks.**

**English** | [日本語 (Japanese)](README.ja.md) | [简体中文 (Chinese)](README.zh.md)

![MotionEdit Dual Monitor Workspace](docs/images/dual_monitor_en.png)

MotionEdit edits **only the animation curves** inside binary FBX 7.4 files. Meshes, skeletons, skin weights, and materials are preserved byte-for-byte — so you can cut, splice, blend, loop, reposition, and rotate 3D character motions in seconds without launching heavy DCC tools or breaking rigs on re-export.

---

## Key Features

### 1. FilmCraft / Premiere-Style NLE Timeline
- **Editing Tools**:
  - **Select (`V`)**: Trim clip edges, reorder clips, multi-select (`Ctrl+Click`, `Shift+Click`, marquee drag, `Ctrl+A`), and batch delete/copy/duplicate/move.
  - **Razor (`C`)**: Hover cut guide with snapping and one-click non-destructive split (through-edits stay bit-identical).
  - **Slip (`Y`)**: Slide source frame range (`start..end`) without changing timeline duration.
  - **Roll (`N`)**: Move adjacent clip boundaries simultaneously while keeping total length fixed.
  - **Gap Slide (`G` or `Shift+Drag`)**: Drag clip bodies directly to create crossfade overlaps or AI-fillable gaps.
- **Timeline Controls**:
  - `J` / `K` / `L` shuttle playback (`1x` / `2x` / `4x` forward & reverse), `Q` / `W` ripple trim to playhead, `Ctrl+K` split, `Delete` (ripple) / `Shift+Delete` (leave gap), `M` timeline & source markers, full Undo/Redo (`Ctrl+Z` / `Ctrl+Y`).
  - Bottom **minimap zoom & scroll bar** with left/right zoom handles and double-click to fit.

### 2. Dual Source & Program Monitors + Media Bin
- **Media Bin (`Ctrl+I`)**: Import and filter FBX assets without altering your timeline; drag & drop directly onto any timeline position.
- **Dedicated Source Monitor**: Preview assets independently with SOMA 3D view, set **In / Out points (`I` / `O`)**, place **source markers (`M` / `◆`)** that carry over as clip markers on the timeline, and insert via `,` or header drag.

### 3. Clip 3D Transform Inspector & Motion Tools
![MotionEdit Clip Transform Inspector](docs/images/clip_transform_en.png)

- **Clip Properties**: Per-clip **Position (`X / Y / Z` in meters)** and **Rotation (`X / Y / Z` in degrees)** with color-coded scrubbable axis fields, quick `-90° / +90° / 180°` yaw buttons, and reset — all synced with Undo/Redo, `.meproj` project files, and FBX export.
- **Crossfade Blending & Root Alignment**: Quaternion SLERP blending (`smoothstep` / `linear`), root horizontal/yaw alignment (`position`, `position+yaw`, `none`), and automatic hip-height scaling.
- **Looping & Take Naming**: One-click seamless looping (`inplace` / `travel` / `travel+yaw`) and optional automatic AnimationStack/Take renaming to match output filenames (ideal for Unity).
- **Multi-Language UI**: Live language switching between **English / Japanese / Simplified Chinese** via **View → Language** (no restart required).

### 4. Optional Local AI Integration ([MotionBricks](https://github.com/NVlabs/MotionBricks) / SOMA)
MotionEdit works standalone with **only `numpy` and `PySide6`**. If you also have a local MotionBricks environment and an NVIDIA GPU:
- **SOMA 3D Character Preview**: Real-time OpenGL GPU-skinned SOMA character view (`SOMA` / `SOMA+Bones` / `Bones`), automatically cached from your local MotionBricks USD asset.
- **AI Gap Generation**: Leave a 16–56 frame gap between SOMA clips and synthesize natural transition motion locally in milliseconds.
- **RGB MoCap → SOMA Retargeting**: Convert Mixamo-style / RGB MoCap FBX files to the SOMA skeleton via **File → Retarget RGB MoCap to SOMA…** or automatically when dropping non-SOMA FBX files onto the window.
- MotionEdit **never writes** to your MotionBricks folder or overwrites input FBX files.

---

## Installation

### Requirements
- Windows 10 / 11 (64-bit)
- Python 3.11 or 3.12
- `numpy >= 1.24`, `PySide6 >= 6.6`
- *(Optional)* Local MotionBricks installation + NVIDIA GPU for SOMA character mesh, AI gap generation, and RGB MoCap retargeting

### Quick Start

```powershell
git clone https://github.com/Aikawa-ai/MotionEdit.git
cd MotionEdit
pip install -e .
```

Or install dependencies directly:

```powershell
pip install -r requirements.txt
```

### Launch GUI

```powershell
python -m motionedit
# Or open files directly:
python -m motionedit gui clip_a.fbx clip_b.fbx
```

Optional desktop shortcut on Windows (no console window):

```powershell
powershell -ExecutionPolicy Bypass -File tools\make_shortcut.ps1
```

### Configuring MotionBricks (Optional)
Point MotionEdit to your local MotionBricks directory either via:
- Environment variable: `MOTIONEDIT_MB_ROOT=C:\path\to\MotionBricks`
- GUI menu: **Generate → MotionBricks Location…**

Caches and working files are stored exclusively under `%LOCALAPPDATA%\MotionEdit\mb\`.

---

## Command-Line Interface (CLI)

```powershell
python -m motionedit info input.fbx [--json] [--bones]
python -m motionedit cut input.fbx out.fbx --start 10 --end 80
python -m motionedit concat a.fbx b.fbx c.fbx -o out.fbx `
  --blend 10,5 --align position --range 0:60 --range 5:
python -m motionedit loop walk.fbx walk_loop.fbx --blend 10 --root inplace
python -m motionedit render project.meproj -o out.fbx `
  [--generate] [--allow-placeholder] [--overwrite]
python -m motionedit mbcheck [--engine]
```

- Frame indices are **0-based** and inclusive on `--end` / `--range`.
- Input files are never overwritten (`check_output_path` guard).

---

## Keyboard Shortcuts

| Category | Shortcuts |
|---|---|
| **Playback** | `Space` Play/Pause, `J`/`K`/`L` Shuttle (`-4x..+4x`), `←`/`→` 1 frame (`Shift` for 10), `Home`/`End` Start/End, `↑`/`↓` Prev/Next edit point |
| **Tools** | `V` Select, `C` Razor, `Y` Slip, `N` Roll, `G` Gap Slide, `S` Toggle Snap, `Esc` Cancel / Select tool |
| **Editing** | `Ctrl+K` Split at playhead, `Delete` Ripple delete, `Shift+Delete` Lift delete (leave gap), `Q`/`W` Ripple trim start/end, `Ctrl+C/X/V/D` Copy/Cut/Paste/Duplicate, `Ctrl+A` Select all, `Alt+←/→` Reorder, `M` Toggle marker, `Ctrl+Z/Y` Undo/Redo |
| **Source / Bin** | `Ctrl+I` Import to Media Bin, `I`/`O` Mark In/Out, `,` Insert source to timeline |
| **View / File** | `+`/`-` Zoom, `\` Fit timeline, `F` Frame 3D view, `Ctrl+O` Open, `Ctrl+S` Save `.meproj`, `Ctrl+E` Export FBX |

---

## Running Tests (PowerShell)

```powershell
$env:PYTHONIOENCODING="utf-8"
$env:QT_QPA_PLATFORM="offscreen"
python -B -m unittest discover -s tests -t .
```

Tests that require local FBX samples or a local MotionBricks environment are automatically skipped when not configured (set `MOTIONEDIT_SAMPLES_DIR` / `MOTIONEDIT_MB_ROOT` to run the full integration suite).

---

## License

[MIT License](LICENSE)
