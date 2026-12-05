# MotionEdit

[![Tests](https://github.com/Aikawa-ai/MotionEdit/actions/workflows/test.yml/badge.svg)](https://github.com/Aikawa-ai/MotionEdit/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab.svg)](pyproject.toml)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078d4.svg)](#必要なもの)
[![UI Languages](https://img.shields.io/badge/UI-EN%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-10b981.svg)](#主な機能)

**FilmCraft / Premiere 風の NLE タイムライン、2 画面（ソース／プログラム）モニター、SOMA 3D キャラクター表示、ローカル AI すき間生成（MotionBricks 連携）を備えた非破壊 FBX モーションエディタ。**

[English](README.md) | **日本語** | [简体中文](README.zh.md)

![MotionEdit 2 画面ワークスペース](docs/images/dual_monitor.png)

MotionEdit は、バイナリ FBX 7.4 ファイルの**アニメーションカーブだけ**を編集する Windows 向け軽量ツールです。メッシュ・スケルトン・スキンウェイト・マテリアルには一切触れず（バイト単位で保持）、総合 3D ツールを立ち上げることなく、映像編集ソフトと同じ感覚でモーションの切り貼り・ブレンド・ループ化・位置/回転調整ができます。

---

## 主な機能

### 1. FilmCraft / Premiere 風タイムライン編集
- **編集ツール（ショートカット切替）**:
  - **選択 (`V`)**: クリップ端ドラッグでトリム、並べ替え、複数選択（`Ctrl+クリック` / `Shift+クリック` / マーキー選択 / `Ctrl+A`）と一括削除・複製・移動。
  - **レーザー (`C`)**: スナップ付きカットガイド線を表示し、クリックしたフレーム位置で非破壊分割（通し編集で劣化ゼロ）。
  - **スリップ (`Y`)**: タイムライン上の長さを変えず、素材内の使用範囲だけをスライド。
  - **ロール (`N`)**: 隣り合う 2 ブロックの境界を同時に移動（全体の尺を維持）。
  - **すき間配置 (`G` / `Shift+ドラッグ`)**: クリップ本体を左右に動かしてブレンド重ねや AI 生成用のすき間を直感的に作成。
- **操作性**:
  - `J` / `K` / `L` シャトル再生（逆再生・停止・倍速 `2x`/`4x`）、`Q`/`W` 再生位置までの前後詰め、`Ctrl+K` 分割、`Delete`（リップル削除）/ `Shift+Delete`（すき間を残す削除）、`M` マーカー、完全 Undo/Redo（`Ctrl+Z` / `Ctrl+Y`）。
  - 最下段の**ミニマップ付きズーム＆スクロールバー**（中央ドラッグで横スクロール、左右丸ハンドルで収縮拡大、ダブルクリックで全体表示）。

### 2. 独立 2 画面ソースモニター & メディアビン
- **メディアビン (`Ctrl+I`)**: タイムラインを変更せずに FBX 素材を読み込んで一覧・検索。タイムラインの任意位置へドラッグ＆ドロップ配置可能。
- **ソースモニター**: タイムライン（プログラムモニター）を表示したまま左画面で素材を独立再生・SOMA 確認。`I` / `O` で In/Out 点を指定、`◆` / `M` で付けたソースマーカーはタイムライン上のクリップマーカーへ自動引き継ぎ。`,` キーやヘッダードラッグで即挿入。

### 3. FilmCraft 風クリッププロパティ & モーション仕上げ
![MotionEdit クリップトランスフォームプロパティ](docs/images/clip_transform.png)

- **3D トランスフォーム**: クリップごとに **位置 (`X / Y / Z` m)** と **回転 (`X / Y / Z` °)** を軸カラー付きスクラブ入力（横ドラッグで微調整）・クイック `-90° / +90° / 180°` 回転・リセットで編集可能（Undo/Redo・`.meproj`・FBX 書き出し・AI すき間生成に連動）。
- **ブレンド & 位置合わせ**: クォータニオン球面補間（`smoothstep` / `linear`）、水平位置・向き合わせ（`position` / `position+yaw` / `none`）、腰の高さ補正。
- **ループ化 & テイク名**: シームレスなループ化（`inplace` / `travel` / `travel+yaw`）と、出力ファイル名への自動テイク名変更（Unity 取り込み向け）。
- **多言語 UI 対応**: メニュー **表示 → 言語 / Language** から **日本語 / English / 简体中文** を再起動なしで即時切替可能。

### 4. ローカル AI 連携（任意・MotionBricks / SOMA）
MotionEdit 本体は **`numpy` と `PySide6` のみ** で動作します。ローカルに MotionBricks 環境と NVIDIA GPU がある場合、以下が利用できます：
- **SOMA 3D キャラクター表示**: OpenGL GPU スキニングで滑らかに SOMA キャラクターを表示（`SOMA` / `SOMA+ボーン` / `ボーン` 切替）。
- **AI すき間生成**: SOMA クリップ間に 16〜56 フレームのすき間を空け、MotionBricks で自然なつなぎ動きをローカル生成。
- **RGB MoCap → SOMA 骨格変換**: 「ファイル → RGB MoCap を SOMA に変換してビンへ追加…」または非 SOMA FBX のドラッグ＆ドロップ時の確認ダイアログから自動変換・キャッシュ。
- MotionBricks のフォルダや元の入力 FBX には一切書き込みません（作業キャッシュは `%LOCALAPPDATA%\MotionEdit\mb\` のみ）。

---

## インストールと起動

### 必要なもの
- Windows 10 / 11 (64-bit)
- Python 3.11 または 3.12
- `numpy >= 1.24`, `PySide6 >= 6.6`
- （任意）MotionBricks 環境 + NVIDIA GPU

### セットアップ

```powershell
git clone https://github.com/Aikawa-ai/MotionEdit.git
cd MotionEdit
pip install -e .
```

依存パッケージだけ入れる場合:

```powershell
pip install -r requirements.txt
```

### 起動

```powershell
python -m motionedit
# ファイルを指定して起動:
python -m motionedit gui a.fbx b.fbx
```

Windows デスクトップショートカット作成（コンソール非表示）:

```powershell
powershell -ExecutionPolicy Bypass -File tools\make_shortcut.ps1
```

### MotionBricks の場所設定（任意）
- 環境変数 `MOTIONEDIT_MB_ROOT` に MotionBricks のフォルダを指定するか、GUI メニュー **生成 → MotionBricks の場所…** から設定してください。

---

## コマンドライン (CLI)

```powershell
python -m motionedit info in.fbx [--json] [--bones]
python -m motionedit cut in.fbx out.fbx --start 10 --end 80
python -m motionedit concat a.fbx b.fbx c.fbx -o out.fbx `
  --blend 10,5 --align position --range 0:60 --range 5:
python -m motionedit loop walk.fbx walk_loop.fbx --blend 10 --root inplace
python -m motionedit render edit.meproj -o out.fbx `
  [--generate] [--allow-placeholder] [--overwrite]
python -m motionedit mbcheck [--engine]
```

- フレーム番号は **0 始まり**（`--end` / `--range` は両端を含む）。入力ファイルと同じパスへの上書きはガードされます。

---

## 主なショートカット

- **再生**: `Space` 再生/停止、`J`/`K`/`L` 逆再生・停止・倍速、`←`/`→` 1 フレーム（`Shift` で 10）、`Home`/`End` 先頭/末尾、`↑`/`↓` 編集点移動
- **ツール**: `V` 選択、`C` レーザー、`Y` スリップ、`N` ロール、`G` すき間配置、`S` スナップ、`Esc` キャンセル / 選択へ戻る
- **編集**: `Ctrl+K` 分割、`Delete` リップル削除、`Shift+Delete` すき間を残す削除、`Q`/`W` 前後詰め、`Ctrl+C/X/V/D` コピー/切り取り/貼り付け/複製、`Ctrl+A` 全選択、`Alt+←/→` 並べ替え、`M` マーカー、`Ctrl+Z/Y` 元に戻す/やり直し
- **ソース / ビン**: `Ctrl+I` ビンへ追加、`I`/`O` In/Out 設定、`,` タイムラインへ挿入
- **表示 / ファイル**: `+`/`-` ズーム、`\` 全体表示、`F` 3D 全体表示、`Ctrl+O` 開く、`Ctrl+S` プロジェクト保存、`Ctrl+E` FBX 書き出し

---

## テスト (PowerShell)

```powershell
$env:PYTHONIOENCODING="utf-8"
$env:QT_QPA_PLATFORM="offscreen"
python -B -m unittest discover -s tests -t .
```

ローカルの FBX サンプルや MotionBricks 環境がない場合は該当テストが自動スキップされます（フルテスト時は `MOTIONEDIT_SAMPLES_DIR` / `MOTIONEDIT_MB_ROOT` を設定してください）。

---

## ライセンス

[MIT License](LICENSE)
