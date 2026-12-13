"""GUI の多言語対応(日本語 / English / 简体中文)。

純 Python 辞書ベースでビルド不要。set_lang() + 各パネルの retranslate_ui() で
再起動なしに UI 全体の言語を即時切替できる。
"""
from __future__ import annotations

LANGS: tuple[str, ...] = ("ja", "en", "zh")
LANG_NAMES: dict[str, str] = {
    "ja": "日本語 (Japanese)",
    "en": "English",
    "zh": "简体中文 (Chinese)",
}

_CURRENT = "ja"

_DICT: dict[str, dict[str, str]] = {
    # メニュー
    "menu.file": {"ja": "ファイル(&F)", "en": "&File", "zh": "文件(&F)"},
    "menu.edit": {"ja": "編集(&E)", "en": "&Edit", "zh": "编辑(&E)"},
    "menu.view": {"ja": "表示(&V)", "en": "&View", "zh": "视图(&V)"},
    "menu.gen": {"ja": "生成(&G)", "en": "&Generate", "zh": "生成(&G)"},
    "menu.help": {"ja": "ヘルプ(&H)", "en": "&Help", "zh": "帮助(&H)"},
    "menu.language": {"ja": "言語 / Language", "en": "Language / 言語", "zh": "语言 / Language"},
    "menu.display_mode": {"ja": "3D 表示モード", "en": "3D Display Mode", "zh": "3D 显示模式"},

    # ファイルメニュー項目
    "act.open": {"ja": "開く…(FBX / プロジェクト)", "en": "Open… (FBX / Project)", "zh": "打开… (FBX / 项目)"},
    "act.add_clip": {"ja": "クリップを追加…", "en": "Add Clip…", "zh": "添加片段…"},
    "act.import_bin": {"ja": "メディアビンへ素材を追加…", "en": "Import to Media Bin…", "zh": "导入到媒体箱…"},
    "act.retarget_bin": {"ja": "RGB MoCap を SOMA に変換してビンへ追加…", "en": "Retarget RGB MoCap to SOMA…", "zh": "将 RGB MoCap 转换为 SOMA 并导入…"},
    "act.save_proj": {"ja": "プロジェクトを保存", "en": "Save Project", "zh": "保存项目"},
    "act.save_proj_as": {"ja": "名前を付けてプロジェクトを保存…", "en": "Save Project As…", "zh": "项目另存为…"},
    "act.prune_gen": {"ja": "使っていない生成結果を削除…", "en": "Prune Unused Generations…", "zh": "清理未使用的生成结果…"},
    "act.export": {"ja": "書き出し(FBX)…", "en": "Export (FBX)…", "zh": "导出 (FBX)…"},
    "act.quit": {"ja": "終了", "en": "Quit", "zh": "退出"},

    # 編集メニュー項目
    "act.undo": {"ja": "元に戻す", "en": "Undo", "zh": "撤销"},
    "act.redo": {"ja": "やり直し", "en": "Redo", "zh": "重做"},
    "act.split": {"ja": "再生位置で分割", "en": "Split at Playhead", "zh": "在播放头处分割"},
    "act.delete": {"ja": "削除(後ろを詰める)", "en": "Ripple Delete", "zh": "波纹删除"},
    "act.delete_gap": {"ja": "削除(すき間を残す)", "en": "Lift Delete (Leave Gap)", "zh": "提取删除 (保留间隙)"},
    "act.select_all": {"ja": "すべて選択", "en": "Select All", "zh": "全选"},
    "act.copy": {"ja": "コピー", "en": "Copy", "zh": "复制"},
    "act.cut": {"ja": "切り取り", "en": "Cut", "zh": "剪切"},
    "act.paste": {"ja": "貼り付け", "en": "Paste", "zh": "粘贴"},
    "act.dup": {"ja": "複製", "en": "Duplicate", "zh": "创建副本"},
    "act.tool_select": {"ja": "選択ツール", "en": "Select Tool", "zh": "选择工具"},
    "act.tool_razor": {"ja": "レーザーツール", "en": "Razor Tool", "zh": "剃刀工具"},
    "act.tool_slip": {"ja": "スリップツール", "en": "Slip Tool", "zh": "滑移工具"},
    "act.tool_roll": {"ja": "ロールツール", "en": "Roll Tool", "zh": "滚动工具"},
    "act.tool_slide": {"ja": "すき間配置ツール", "en": "Gap Slide Tool", "zh": "间隙移动工具"},
    "act.shuttle_rev": {"ja": "逆再生 / 逆倍速", "en": "Shuttle Reverse", "zh": "倒放 / 加速倒放"},
    "act.shuttle_stop": {"ja": "停止", "en": "Stop", "zh": "停止"},
    "act.shuttle_fwd": {"ja": "再生 / 倍速", "en": "Shuttle Forward", "zh": "播放 / 加速播放"},
    "act.mark_in": {"ja": "ソース In 点を設定", "en": "Mark Source In", "zh": "设置源入点 (In)"},
    "act.mark_out": {"ja": "ソース Out 点を設定", "en": "Mark Source Out", "zh": "设置源出点 (Out)"},
    "act.bin_insert": {"ja": "ソースをタイムラインへ挿入", "en": "Insert Source to Timeline", "zh": "将源插入时间轴"},
    "act.trim_start": {"ja": "先頭を再生位置まで詰める", "en": "Ripple Trim Start to Playhead", "zh": "波纹裁剪开头至播放头"},
    "act.trim_end": {"ja": "末尾を再生位置まで詰める", "en": "Ripple Trim End to Playhead", "zh": "波纹裁剪结尾至播放头"},
    "act.move_left": {"ja": "1 つ前へ", "en": "Move Clip Left", "zh": "向左移动片段"},
    "act.move_right": {"ja": "1 つ後ろへ", "en": "Move Clip Right", "zh": "向右移动片段"},
    "act.snap": {"ja": "スナップ", "en": "Snap", "zh": "吸附"},
    "act.marker": {"ja": "マーカーを追加 / 削除", "en": "Toggle Marker", "zh": "添加 / 删除标记"},

    # 表示メニュー項目
    "act.frame_all": {"ja": "3D ビューの全体を表示 (F)", "en": "Frame All in 3D View (F)", "zh": "3D 视图适应全部 (F)"},
    "act.source_monitor": {"ja": "ソースモニターを表示", "en": "Show Source Monitor", "zh": "显示源监视器"},
    "act.fit_tl": {"ja": "タイムラインの全体", "en": "Fit Timeline", "zh": "时间轴适应全部"},
    "act.zoom_in": {"ja": "ズームイン", "en": "Zoom In", "zh": "放大"},
    "act.zoom_out": {"ja": "ズームアウト", "en": "Zoom Out", "zh": "缩小"},
    "act.prev_edit": {"ja": "前の編集点", "en": "Previous Edit Point", "zh": "上一个编辑点"},
    "act.next_edit": {"ja": "次の編集点", "en": "Next Edit Point", "zh": "下一个编辑点"},
    "act.step_back": {"ja": "10 フレーム戻る", "en": "Step Back 10 Frames", "zh": "后退 10 帧"},
    "act.step_fwd": {"ja": "10 フレーム進む", "en": "Step Forward 10 Frames", "zh": "前进 10 帧"},
    "act.show_source": {"ja": "選んだブロックの素材を表示", "en": "Show Selected Clip Source", "zh": "显示所选片段源"},
    "act.escape": {"ja": "結果を表示 / 選択を外す", "en": "Show Result / Clear Selection", "zh": "显示结果 / 取消选择"},
    "act.batch_transition": {"ja": "一括つなぎモーション生成…", "en": "Batch Transition Generator…", "zh": "批量生成过渡动作…"},
    "act.usage": {"ja": "使い方", "en": "How to Use", "zh": "使用说明"},

    # ドックタブ名
    "dock.bin": {"ja": "メディアビン", "en": "Media Bin", "zh": "媒体箱"},
    "dock.seq": {"ja": "シーケンス", "en": "Sequence", "zh": "序列"},
    "dock.bones": {"ja": "ボーン", "en": "Bones", "zh": "骨骼"},
    "dock.joint": {"ja": "つなぎ目", "en": "Joint", "zh": "衔接"},
    "dock.clip": {"ja": "クリップ", "en": "Clip", "zh": "片段"},
    "dock.finish": {"ja": "仕上げ", "en": "Finish", "zh": "输出"},
    "dock.info": {"ja": "情報", "en": "Info", "zh": "信息"},

    # トランスポートバー
    "tb.loop": {"ja": "繰り返し再生", "en": "Loop Play", "zh": "循环播放"},
    "tb.export": {"ja": "書き出し…", "en": "Export…", "zh": "导出…"},
    "tb.tool.select": {"ja": "選択 V", "en": "Select V", "zh": "选择 V"},
    "tb.tool.razor": {"ja": "レーザー C", "en": "Razor C", "zh": "剃刀 C"},
    "tb.tool.slip": {"ja": "スリップ Y", "en": "Slip Y", "zh": "滑移 Y"},
    "tb.tool.roll": {"ja": "ロール N", "en": "Roll N", "zh": "滚动 N"},
    "tb.tool.slide": {"ja": "すき間配置 G", "en": "Slide G", "zh": "间距 G"},
    "tb.split": {"ja": "✂ 分割", "en": "✂ Split", "zh": "✂ 分割"},
    "tb.snap": {"ja": "スナップ S", "en": "Snap S", "zh": "吸附 S"},
    "tb.source": {"ja": "ソース", "en": "Source", "zh": "源视图"},
    "tb.fit": {"ja": "全体", "en": "Fit", "zh": "适应"},

    # 3D 表示モード
    "disp.mesh": {"ja": "SOMA", "en": "SOMA", "zh": "SOMA"},
    "disp.both": {"ja": "SOMA+ボーン", "en": "SOMA+Bones", "zh": "SOMA+骨骼"},
    "disp.bones": {"ja": "ボーン", "en": "Bones", "zh": "骨骼"},

    # モニター
    "mon.program_badge": {"ja": "プログラム", "en": "Program", "zh": "节目"},
    "mon.program_title": {"ja": "シーケンス結果", "en": "Sequence Output", "zh": "序列输出"},
    "mon.source_badge": {"ja": "ソース", "en": "Source", "zh": "源"},
    "mon.no_media": {"ja": "素材未選択", "en": "No media selected", "zh": "未选择素材"},
    "mon.drag_hint": {"ja": "ヘッダーをドラッグで配置", "en": "Drag header to timeline", "zh": "拖动标题栏放入时间轴"},
    "mon.insert": {"ja": "タイムラインへ挿入", "en": "Insert to Timeline", "zh": "插入时间轴"},

    # メディアビン
    "bin.search": {"ja": "素材を検索...", "en": "Filter media...", "zh": "搜索素材..."},
    "bin.count": {"ja": "{n} 件", "en": "{n} items", "zh": "{n} 项"},
    "bin.add": {"ja": "+ 素材追加", "en": "+ Import", "zh": "+ 导入素材"},
    "bin.remove": {"ja": "削除", "en": "Remove", "zh": "移除"},
    "bin.insert": {"ja": "タイムラインへ挿入", "en": "Insert to Timeline", "zh": "插入时间轴"},
    "bin.empty_title": {"ja": "FBX をここにドラッグ & ドロップ", "en": "Drag & drop FBX files here", "zh": "将 FBX 拖放到此处"},
    "bin.empty_sub": {"ja": "または下の「+ 素材追加」から読み込み", "en": "or click '+ Import' below", "zh": "或点击下方“+ 导入素材”"},

    # シーケンスパネル
    "seq.add": {"ja": "+ 追加", "en": "+ Add", "zh": "+ 添加"},
    "seq.remove": {"ja": "削除", "en": "Delete", "zh": "删除"},
    "seq.show_result": {"ja": "結果を表示", "en": "Show Result", "zh": "显示结果"},

    # ボーンツリー
    "bone.name": {"ja": "ボーン名", "en": "Bone Name", "zh": "骨骼名称"},

    # つなぎ目・すき間パネル
    "joint.joint": {"ja": "つなぎ目", "en": "Joint", "zh": "衔接点"},
    "joint.kind": {"ja": "種類", "en": "Type", "zh": "类型"},
    "joint.kind_blend": {"ja": "ブレンド(重ねる)", "en": "Crossfade Blend", "zh": "交叉淡入淡出"},
    "joint.kind_gap": {"ja": "すき間(生成で埋める)", "en": "AI Gap (Generate)", "zh": "AI 间隙生成"},
    "joint.blend": {"ja": "ブレンド", "en": "Blend", "zh": "混合帧数"},
    "joint.len": {"ja": "長さ", "en": "Length", "zh": "长度"},
    "joint.targets": {"ja": "target の枚数", "en": "Target Frames", "zh": "目标帧数"},
    "joint.travel": {"ja": "移動量", "en": "Travel Scale", "zh": "位移比例"},
    "joint.var": {"ja": "変化", "en": "Variation", "zh": "变化编号"},
    "joint.gen": {"ja": "生成", "en": "Generate", "zh": "生成"},
    "joint.gen_all": {"ja": "すべて生成", "en": "Generate All", "zh": "全部生成"},
    "joint.easing": {"ja": "補間", "en": "Easing", "zh": "缓动"},
    "joint.easing_smooth": {"ja": "なめらか", "en": "Smoothstep", "zh": "平滑"},
    "joint.easing_linear": {"ja": "直線", "en": "Linear", "zh": "线性"},
    "joint.align": {"ja": "位置合わせ", "en": "Alignment", "zh": "对齐方式"},
    "joint.align_pos": {"ja": "位置", "en": "Position", "zh": "位置"},
    "joint.align_pos_yaw": {"ja": "位置+向き", "en": "Position + Yaw", "zh": "位置 + 朝向"},
    "joint.align_none": {"ja": "なし", "en": "None", "zh": "无"},
    "joint.root": {"ja": "ルート", "en": "Root Bone", "zh": "根骨骼"},
    "joint.auto": {"ja": "自動", "en": "Auto", "zh": "自动"},

    # クリッププロパティ
    "clip.sec_clip": {"ja": "クリップ", "en": "Clip", "zh": "片段"},
    "clip.sec_trim": {"ja": "トリム", "en": "Trim", "zh": "裁剪"},
    "clip.sec_xf": {"ja": "トランスフォーム", "en": "Transform", "zh": "变换"},
    "clip.show_src": {"ja": "素材を表示", "en": "Show Source", "zh": "显示源"},
    "clip.start": {"ja": "開始", "en": "Start", "zh": "开始"},
    "clip.end": {"ja": "終了", "en": "End", "zh": "结束"},
    "clip.reset": {"ja": "↺ リセット", "en": "↺ Reset", "zh": "↺ 重置"},
    "clip.pos": {"ja": "位置 (m)", "en": "Position (m)", "zh": "位置 (m)"},
    "clip.rot": {"ja": "回転 (°)", "en": "Rotation (°)", "zh": "旋转 (°)"},
    "clip.yaw_quick": {"ja": "向き:", "en": "Yaw:", "zh": "朝向:"},
    "clip.xf_hint": {"ja": "軸ラベル(X/Y/Z)を左右ドラッグで微調整・ダブルクリックで 0", "en": "Drag X/Y/Z chip to scrub · Double-click to reset", "zh": "左右拖动 X/Y/Z 标签微调 · 双击归零"},
    "clip.empty": {"ja": "タイムラインでブロックを選ぶと範囲や位置・回転を編集できます", "en": "Select a clip on the timeline to edit trim and transform", "zh": "在时间轴中选择片段以编辑裁剪与变换"},
    "clip.multi": {"ja": "{n} 個のブロックを選択中", "en": "{n} clips selected", "zh": "已选择 {n} 个片段"},
    "clip.len_fmt": {"ja": "{n} f  (素材 {src} f)", "en": "{n} f  (src {src} f)", "zh": "{n} f  (源 {src} f)"},
    "clip.sec_time": {"ja": "タイムリマップ", "en": "Time Remapping", "zh": "时间重映射"},
    "clip.speed": {"ja": "速度:", "en": "Speed:", "zh": "速度:"},
    "clip.ramp_slow": {"ja": "スローランプ", "en": "Slow Ramp", "zh": "慢动作渐变"},
    "clip.freeze": {"ja": "フリーズ +15f", "en": "Freeze +15f", "zh": "定格 +15f"},
    "kf.ease_linear": {"ja": "リニア (一定)", "en": "Linear (Constant)", "zh": "线性 (匀速)"},
    "kf.ease_ease_in_out": {"ja": "イーズインアウト (滑らか)", "en": "Ease In-Out (Smooth)", "zh": "缓入缓出 (平滑)"},
    "kf.ease_ease_in": {"ja": "イーズイン (加速)", "en": "Ease In (Accelerate)", "zh": "缓入 (加速)"},
    "kf.ease_ease_out": {"ja": "イーズアウト (減速)", "en": "Ease Out (Decelerate)", "zh": "缓出 (减速)"},
    "kf.ease_step": {"ja": "ホールド (瞬間切替)", "en": "Hold (Instant Step)", "zh": "定格 (阶跃切换)"},
    "kf.tip_linear": {"ja": "リニア: 開始から終了までずっと一定の速度で変化します", "en": "Linear: Constant speed from start to end", "zh": "线性: 从起点到终点保持匀速变化"},
    "kf.tip_ease_in_out": {"ja": "イーズインアウト: ゆっくり動き出し、中間で速くなり、ゆっくり止まります（最も自然）", "en": "Ease In-Out: Starts slow, speeds up in the middle, slows to a stop (most natural)", "zh": "缓入缓出: 缓慢起步、中段加速、缓慢停止（最自然）"},
    "kf.tip_ease_in": {"ja": "イーズイン: ゆっくり動き出し、終わりに向かってだんだん速くなります", "en": "Ease In: Starts slow and accelerates toward the next keyframe", "zh": "缓入: 缓慢起步并逐渐加速"},
    "kf.tip_ease_out": {"ja": "イーズアウト: 勢いよく動き出し、終わりに向かってゆっくり減速して止まります", "en": "Ease Out: Starts fast and gently decelerates to a stop", "zh": "缓出: 快速起步并缓慢减速停止"},
    "kf.tip_step": {"ja": "ホールド: 次のキーフレームまで値を固定し、到達した瞬間に切り替わります", "en": "Hold: Keeps value constant until the next keyframe, then jumps instantly", "zh": "定格: 保持数值不变，直到下一个关键帧瞬间切换"},
    "kf.btn_prev_tip": {"ja": "前のキーフレームへ移動", "en": "Jump to previous keyframe", "zh": "跳转到上一个关键帧"},
    "kf.btn_toggle_tip": {"ja": "現在フレームにキーフレームを追加 / 削除", "en": "Add or remove keyframe at current frame", "zh": "在当前帧添加/删除关键帧"},
    "kf.btn_next_tip": {"ja": "次のキーフレームへ移動", "en": "Jump to next keyframe", "zh": "跳转到下一个关键帧"},
    "kf.btn_clear_tip": {"ja": "このクリップのキーフレームをすべて削除", "en": "Clear all keyframes on this clip", "zh": "清除此片段的所有关键帧"},
    "tb.audio_add": {"ja": "♪ 音声", "en": "♪ Audio", "zh": "♪ 音频"},
    "tb.audio_add_tip": {"ja": "タイムラインに音声トラック(WAV/MP3等)を追加", "en": "Add audio track (WAV/MP3) to timeline", "zh": "向时间轴添加音频轨 (WAV/MP3)"},
    "tb.audio_mute_tip": {"ja": "音声ミュート切替", "en": "Toggle master audio mute", "zh": "切换主音频静音"},
    "audio.menu_mute": {"ja": "ミュート", "en": "Mute", "zh": "静音"},
    "audio.menu_unmute": {"ja": "ミュート解除", "en": "Unmute", "zh": "取消静音"},
    "audio.menu_vol": {"ja": "音量 {p}%", "en": "Volume {p}%", "zh": "音量 {p}%"},
    "audio.menu_reset_offset": {"ja": "開始位置を 0f に戻す", "en": "Reset Offset to 0f", "zh": "重置偏移为 0f"},
    "audio.menu_remove": {"ja": "音声クリップを削除", "en": "Remove Audio Clip", "zh": "删除音频片段"},
    "tl.in_tag": {"ja": "開始", "en": "In", "zh": "入点"},
    "tl.out_tag": {"ja": "終了", "en": "Out", "zh": "出点"},

    # 仕上げ
    "fin.loop_enable": {"ja": "ループ化", "en": "Make Seamless Loop", "zh": "无缝循环"},
    "fin.blend": {"ja": "ブレンド", "en": "Blend", "zh": "混合"},
    "fin.root": {"ja": "ルート", "en": "Root Mode", "zh": "根位移"},
    "fin.loop_inplace": {"ja": "その場", "en": "In-Place", "zh": "原地"},
    "fin.loop_travel": {"ja": "前進を保つ", "en": "Keep Travel", "zh": "保持前进"},
    "fin.loop_travel_yaw": {"ja": "前進と旋回を保つ", "en": "Keep Travel + Yaw", "zh": "保持前进与转向"},
    "fin.hip_height": {"ja": "腰の高さを補正", "en": "Normalize Hip Height", "zh": "校正骨盆高度"},
    "fin.rename_takes": {"ja": "テイク名を出力ファイル名にする", "en": "Rename Take to Output File", "zh": "以输出文件名命名动画轨道"},

    # ドロップ時の SOMA 変換ダイアログ
    "drop.soma_title": {"ja": "SOMA 骨格への変換", "en": "Convert to SOMA Skeleton", "zh": "转换为 SOMA 骨骼"},
    "drop.soma_msg": {
        "ja": "SOMA 骨格ではない FBX が {n} 件含まれています:\n{names}\n\nMotionBricks のエンジンで SOMA 骨格に変換して読み込みますか?",
        "en": "{n} non-SOMA FBX file(s) detected:\n{names}\n\nRetarget to the SOMA skeleton using MotionBricks before importing?",
        "zh": "检测到 {n} 个非 SOMA 骨骼 FBX 文件:\n{names}\n\n是否使用 MotionBricks 转换为 SOMA 骨骼后导入？",
    },
    "drop.btn_convert": {"ja": "SOMA に変換して読み込む", "en": "Convert to SOMA & Import", "zh": "转换为 SOMA 并导入"},
    "drop.btn_keep": {"ja": "そのまま読み込む", "en": "Import As-Is", "zh": "直接导入"},
    "drop.btn_cancel": {"ja": "キャンセル", "en": "Cancel", "zh": "取消"},

    # 一括つなぎモーション生成ダイアログ (1 -> N)
    "batch.title": {"ja": "一括つなぎモーション生成 (1 → N)", "en": "Batch Transition Generator (1 → N)", "zh": "批量过渡动作生成 (1 → N)"},
    "batch.subtitle": {
        "ja": "1 つの開始モーション (A) から複数の接続先モーション (B, C, D…) へのつなぎを一括生成します",
        "en": "Generate seamless AI transitions from one Source motion (A) to multiple Target motions (B, C, D…)",
        "zh": "从一个源动作 (A) 批量生成到多个目标动作 (B, C, D…) 的无缝过渡动作",
    },
    "batch.sec_src": {"ja": "開始モーション (From / A)", "en": "Source Motion (From / A)", "zh": "源动作 (起始 / A)"},
    "batch.src_placeholder": {
        "ja": "開始モーション (FBX / BVH) を選択するかビンから指定…",
        "en": "Select a Source motion (FBX / BVH) or pick from Media Bin…",
        "zh": "选择源动作 (FBX / BVH) 或从媒体箱选取…",
    },
    "batch.browse": {"ja": "参照…", "en": "Browse…", "zh": "浏览…"},
    "batch.pick_from_bin": {"ja": "ビン / タイムライン:", "en": "Bin / Timeline:", "zh": "媒体箱 / 时间轴:"},
    "batch.pick_placeholder": {
        "ja": "ビン / 選択クリップから選ぶ…",
        "en": "Pick from Media Bin / Selected Clip…",
        "zh": "从媒体箱 / 所选片段选取…",
    },
    "batch.pick_selected_tag": {"ja": "[選択中] {name}", "en": "[Selected] {name}", "zh": "[已选中] {name}"},
    "batch.src_exit": {"ja": "終了フレーム", "en": "Exit Frame", "zh": "出口帧"},
    "batch.src_meta_fmt": {
        "ja": "全 {n} f  ({sec:.2f} 秒 @ {fps:g} fps)",
        "en": "{n} f total ({sec:.2f} s @ {fps:g} fps)",
        "zh": "共 {n} 帧 ({sec:.2f} 秒 @ {fps:g} fps)",
    },
    "batch.src_meta_empty": {"ja": "モーション未選択", "en": "No motion loaded", "zh": "未加载动作"},
    "batch.src_meta_err": {"ja": "読込エラー: {err}", "en": "Load error: {err}", "zh": "读取错误: {err}"},

    "batch.sec_targets": {"ja": "接続先モーション一覧 (To / B, C, D…)", "en": "Target Motions (To / B, C, D…)", "zh": "目标动作列表 (连接至 / B, C, D…)"},
    "batch.target_count": {"ja": "{n} 件", "en": "{n} target(s)", "zh": "{n} 个目标"},
    "batch.add_files": {"ja": "＋ ファイル追加…", "en": "+ Add Files…", "zh": "＋ 添加文件…"},
    "batch.add_from_bin": {"ja": "＋ ビンから一括追加", "en": "+ Add All from Bin", "zh": "＋ 从媒体箱批量添加"},
    "batch.remove": {"ja": "削除", "en": "Remove", "zh": "移除"},
    "batch.clear": {"ja": "クリア", "en": "Clear", "zh": "清空"},
    "batch.col_target": {"ja": "接続先ファイル", "en": "Target File", "zh": "目标文件"},
    "batch.col_entry": {"ja": "開始フレーム", "en": "Entry Frame", "zh": "入口帧"},
    "batch.col_output": {"ja": "出力ファイル名", "en": "Output Filename", "zh": "输出文件名"},
    "batch.col_status": {"ja": "状態", "en": "Status", "zh": "状态"},
    "batch.drop_hint": {
        "ja": "FBX / BVH ファイルをここへドラッグ＆ドロップ、または上のボタンから追加",
        "en": "Drag & drop FBX / BVH files here, or use the buttons above",
        "zh": "将 FBX / BVH 文件拖放到此处，或点击上方按钮添加",
    },

    "batch.st_waiting": {"ja": "待機中", "en": "Waiting", "zh": "等待中"},
    "batch.st_converting": {"ja": "SOMA 変換中…", "en": "Converting…", "zh": "转换中…"},
    "batch.st_generating": {"ja": "生成中…", "en": "Generating…", "zh": "生成中…"},
    "batch.st_done": {"ja": "完了", "en": "Done", "zh": "完成"},
    "batch.st_done_metric": {"ja": "完了 ({mm:.1f}mm / {deg:.1f}°)", "en": "Done ({mm:.1f}mm / {deg:.1f}°)", "zh": "完成 ({mm:.1f}mm / {deg:.1f}°)"},
    "batch.st_error": {"ja": "エラー", "en": "Error", "zh": "错误"},
    "batch.st_cancelled": {"ja": "中止", "en": "Cancelled", "zh": "已中止"},

    "batch.sec_settings": {"ja": "つなぎ生成 & 書き出し設定", "en": "Transition & Export Settings", "zh": "过渡生成与导出设置"},
    "batch.gap_len": {"ja": "すき間の長さ", "en": "Gap Length", "zh": "过渡长度"},
    "batch.gap_item": {"ja": "{g} f ({sec:.2f} 秒)", "en": "{g} f ({sec:.2f} s)", "zh": "{g} 帧 ({sec:.2f} 秒)"},
    "batch.align": {"ja": "位置合わせ", "en": "Alignment", "zh": "对齐方式"},
    "batch.output_mode": {"ja": "出力モード", "en": "Output Mode", "zh": "输出模式"},
    "batch.mode_transition_only": {"ja": "つなぎ区間のみ", "en": "Transition Only", "zh": "仅过渡区间"},
    "batch.mode_with_anchors": {"ja": "前後アンカー付き", "en": "With Anchors", "zh": "含前后锚点帧"},
    "batch.mode_full_concat": {"ja": "A+つなぎ+B 全連結", "en": "Full Concat (A+Gap+B)", "zh": "完整拼接 (A+过渡+B)"},
    "batch.variation": {"ja": "変化", "en": "Variation", "zh": "变化编号"},
    "batch.targets": {"ja": "ターゲット枚数", "en": "Targets", "zh": "目标帧数"},
    "batch.travel": {"ja": "移動量", "en": "Travel", "zh": "位移倍率"},
    "batch.format": {"ja": "出力形式", "en": "Format", "zh": "输出格式"},
    "batch.pattern": {"ja": "ファイル名パターン", "en": "Filename Pattern", "zh": "文件名模板"},
    "batch.overwrite": {"ja": "既存ファイルを上書き", "en": "Overwrite existing", "zh": "覆盖已有文件"},
    "batch.out_dir": {"ja": "出力フォルダ", "en": "Output Folder", "zh": "输出文件夹"},
    "batch.out_dir_placeholder": {"ja": "書き出し先フォルダを選択…", "en": "Select output folder…", "zh": "选择输出文件夹…"},
    "batch.open_folder": {"ja": "フォルダを開く", "en": "Open Folder", "zh": "打开文件夹"},
    "batch.add_to_bin": {"ja": "完了後にメディアビンへ追加", "en": "Add generated clips to Media Bin", "zh": "完成后添加到媒体箱"},
    "batch.auto_retarget": {"ja": "非 SOMA FBX を自動で SOMA 骨格に変換", "en": "Auto-convert non-SOMA FBX to SOMA", "zh": "自动将非 SOMA FBX 转换为 SOMA 骨骼"},
    "batch.status_retargeting_src": {"ja": "開始モーション (A) を SOMA 骨格へ自動変換中: {name}", "en": "Auto-converting source (A) to SOMA: {name}", "zh": "正在将起始动作 (A) 自动转换为 SOMA: {name}"},
    "batch.status_retargeting": {"ja": "SOMA 骨格へ自動変換中 ({cur}/{total}): {name}", "en": "Auto-converting to SOMA ({cur}/{total}): {name}", "zh": "正在自动转换为 SOMA ({cur}/{total}): {name}"},

    "batch.btn_start": {"ja": "一括生成を開始", "en": "Start Batch Generation", "zh": "开始批量生成"},
    "batch.btn_cancel": {"ja": "中止", "en": "Cancel", "zh": "中止"},
    "batch.btn_close": {"ja": "閉じる", "en": "Close", "zh": "关闭"},

    "batch.status_ready": {
        "ja": "開始モーションと接続先を指定して「一括生成を開始」を押してください",
        "en": "Choose Source & Targets, then click Start Batch Generation",
        "zh": "请选择源动作和目标动作，然后点击“开始批量生成”",
    },
    "batch.status_starting_engine": {"ja": "生成エンジンを起動中…", "en": "Starting generation engine…", "zh": "正在启动生成引擎…"},
    "batch.status_engine_stage": {"ja": "生成エンジンを準備中 ({stage}{pct})…", "en": "Preparing engine ({stage}{pct})…", "zh": "正在准备生成引擎 ({stage}{pct})…"},
    "batch.status_waiting_ref": {"ja": "SOMA 基準骨格を取得中…", "en": "Loading SOMA reference skeleton…", "zh": "正在获取 SOMA 基准骨骼…"},
    "batch.status_running": {"ja": "生成中 ({cur}/{total}): {name}", "en": "Generating ({cur}/{total}): {name}", "zh": "正在生成 ({cur}/{total}): {name}"},
    "batch.status_cancelling": {"ja": "中止しています…", "en": "Cancelling…", "zh": "正在中止…"},
    "batch.status_done": {"ja": "完了: {ok} 件成功 / {err} 件エラー", "en": "Finished: {ok} succeeded / {err} failed", "zh": "完成: {ok} 个成功 / {err} 个失败"},
    "batch.status_cancelled": {"ja": "中止しました ({ok} 件完了 / {err} 件エラー)", "en": "Cancelled ({ok} done / {err} failed)", "zh": "已中止 ({ok} 个完成 / {err} 个失败)"},
    "batch.status_engine_failed": {"ja": "生成エンジンエラー: {msg}", "en": "Engine error: {msg}", "zh": "生成引擎错误: {msg}"},
    "batch.err_engine_stopped": {"ja": "生成エンジンが予期せず停止しました", "en": "Generation engine stopped unexpectedly", "zh": "生成引擎意外停止"},
    "batch.err_no_src": {"ja": "開始モーション (A) を選択してください。", "en": "Please select a Source motion (A).", "zh": "请选择源动作 (A)。"},
    "batch.err_no_targets": {"ja": "接続先モーション (B, C, …) を 1 件以上追加してください。", "en": "Please add at least one Target motion (B, C, …).", "zh": "请至少添加一个目标动作 (B, C, …)。"},
    "batch.err_no_outdir": {"ja": "出力フォルダを指定してください。", "en": "Please choose an output folder.", "zh": "请选择输出文件夹。"},
    "batch.confirm_close_title": {"ja": "一括生成を実行中", "en": "Batch Generation in Progress", "zh": "正在执行批量生成"},
    "batch.confirm_close_msg": {"ja": "一括生成を実行中です。中止して閉じますか？", "en": "Batch generation is currently running. Cancel and close?", "zh": "批量生成正在进行中，确定要中止并关闭吗？"},
    "batch.dlg_pick_src": {"ja": "開始モーション (A) を選択", "en": "Select Source Motion (A)", "zh": "选择源动作 (A)"},
    "batch.dlg_pick_targets": {"ja": "接続先モーションを追加", "en": "Add Target Motions", "zh": "添加目标动作"},
    "batch.dlg_pick_outdir": {"ja": "出力フォルダを選択", "en": "Select Output Folder", "zh": "选择输出文件夹"},
    "batch.filter_motion": {"ja": "モーション (*.fbx *.bvh);;FBX (*.fbx);;BVH (*.bvh)", "en": "Motion (*.fbx *.bvh);;FBX (*.fbx);;BVH (*.bvh)", "zh": "动作文件 (*.fbx *.bvh);;FBX (*.fbx);;BVH (*.bvh)"},
    "batch.bin_none_added": {"ja": "メディアビンに追加できる他のクリップがありません", "en": "No other clips in Media Bin to add", "zh": "媒体箱中没有可添加的其他片段"},
}


def get_lang() -> str:
    return _CURRENT


def set_lang(lang: str) -> str:
    global _CURRENT
    _CURRENT = lang if lang in LANGS else "ja"
    return _CURRENT


def t(key: str, **fmt) -> str:
    entry = _DICT.get(key)
    if entry is None:
        return key
    text = entry.get(_CURRENT) or entry.get("ja") or key
    return text.format(**fmt) if fmt else text
