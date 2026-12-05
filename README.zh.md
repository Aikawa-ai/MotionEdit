# MotionEdit

[![Tests](https://github.com/Aikawa-ai/MotionEdit/actions/workflows/test.yml/badge.svg)](https://github.com/Aikawa-ai/MotionEdit/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab.svg)](pyproject.toml)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078d4.svg)](#安装与启动)
[![UI Languages](https://img.shields.io/badge/UI-EN%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-10b981.svg)](#主要功能)

**一款非破坏性 FBX 动作编辑器，具备 FilmCraft / Premiere 风格非线性时间轴、双监视器（源视图／节目视图）、SOMA 3D 角色预览，以及可选的本地 MotionBricks AI 补间生成功能。**

[English](README.md) | [日本語](README.ja.md) | **简体中文**

![MotionEdit 双监视器工作区](docs/images/dual_monitor_en.png)

MotionEdit 仅修改二进制 FBX 7.4 文件中的**动画曲线**，完整保留模型网格、骨骼、蒙皮权重与材质（按字节保持原样）。无需启动沉重的 3D DCC 软件，即可像视频剪辑软件一样快速剪辑、拼接、混合、循环与调整 3D 角色动作。

---

## 主要功能

- **FilmCraft / Premiere 风格时间轴**: 选择 (`V`)、剃刀 (`C`)、滑移 (`Y`)、滚动 (`N`)、间距移动 (`G`)、多选与批量编辑、`J/K/L` 变速穿梭播放、完整撤销/重做 (`Ctrl+Z/Y`)，以及带缩略图的底部缩放滚动条。
- **独立双监视器 & 媒体箱**: 通过媒体箱 (`Ctrl+I`) 管理与搜索 FBX 素材；在左侧独立源监视器中预览 SOMA 3D 动作，使用 `I` / `O` 设定入出点、`◆` / `M` 添加源标记（插入后自动同步为时间轴片段标记），并通过 `,` 或拖拽标题栏快速插入时间轴。
- **片段 3D 变换属性面板**: 支持为每个片段独立设置 **位置 (`X/Y/Z` 米)** 与 **旋转 (`X/Y/Z` 度)**、彩色轴标签左右拖动微调、`-90°/+90°/180°` 快速转向与一键重置。
- **多语言界面**: 通过 **视图 → 语言 / Language** 无需重启即可实时切换 **简体中文 / 日本語 / English**。
- **可选本地 AI 集成 ([MotionBricks](https://github.com/NVlabs/MotionBricks) / SOMA)**: 本体仅需 `numpy` 与 `PySide6` 即可运行；配置本地 MotionBricks 与 NVIDIA GPU 后，可使用 OpenGL GPU 蒙皮 SOMA 角色预览、16–56 帧间隙 AI 补间生成，以及 RGB MoCap → SOMA 骨骼自动转换。

![MotionEdit 片段变换属性面板](docs/images/clip_transform_en.png)

---

## 安装与启动

```powershell
git clone https://github.com/Aikawa-ai/MotionEdit.git
cd MotionEdit
pip install -e .
python -m motionedit
```

## 测试 (PowerShell)

```powershell
$env:PYTHONIOENCODING="utf-8"
$env:QT_QPA_PLATFORM="offscreen"
python -B -m unittest discover -s tests -t .
```

## 许可证

[MIT License](LICENSE)
