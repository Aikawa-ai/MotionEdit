"""コマンドライン(python -m motionedit …)。設計書 §5.4。"""
from __future__ import annotations

import argparse
import json
import sys
import traceback

from . import __version__
from .core.errors import MotionEditError


def _reconfigure_stdio() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def _parse_range(text: str) -> tuple[int | None, int | None]:
    if ":" not in text:
        raise argparse.ArgumentTypeError(f"範囲は 開始:終了 の形で指定してください: {text}")
    a, b = text.split(":", 1)
    try:
        return (int(a) if a.strip() else None, int(b) if b.strip() else None)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"範囲の数値が不正です: {text}") from e


def _parse_blend(text: str) -> int | list[int]:
    try:
        parts = [int(x) for x in text.split(",")]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"ブレンドのフレーム数が不正です: {text}") from e
    return parts[0] if len(parts) == 1 else parts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="motionedit", description="FBX のアニメーションだけを編集します")
    p.add_argument("--version", action="version", version=f"MotionEdit {__version__}")
    sub = p.add_subparsers(dest="cmd")

    pi = sub.add_parser("info", help="ファイルの情報を表示")
    pi.add_argument("input")
    pi.add_argument("--json", action="store_true", help="JSON で出力")
    pi.add_argument("--bones", action="store_true", help="ボーンの一覧も表示")

    pc = sub.add_parser("cut", help="フレーム範囲を切り出す(両端を含む、0 始まり)")
    pc.add_argument("input")
    pc.add_argument("output")
    pc.add_argument("--start", type=int, required=True)
    pc.add_argument("--end", type=int, required=True)
    pc.add_argument("--keep-take-names", action="store_true", help="テイク名を出力ファイル名に変えない")
    pc.add_argument("--overwrite", action="store_true")

    pl = sub.add_parser("loop", help="末尾を先頭へブレンドしてループさせる(最後のフレームは最初と同じポーズ)")
    pl.add_argument("input")
    pl.add_argument("output")
    pl.add_argument("--blend", type=int, required=True, help="ブレンドのフレーム数(1〜(フレーム数−1)//2)")
    pl.add_argument("--root", choices=["inplace", "travel", "travel+yaw"], default="inplace",
                    help="inplace: その場(既定) / travel: 前進を保つ / travel+yaw: 前進と旋回を保つ")
    pl.add_argument("--start", type=int, help="先に切り出す範囲の開始(0 始まり)")
    pl.add_argument("--end", type=int, help="先に切り出す範囲の終了(この番号を含む)")
    pl.add_argument("--easing", choices=["smoothstep", "linear"], default="smoothstep")
    pl.add_argument("--root-bone")
    pl.add_argument("--keep-take-names", action="store_true", help="テイク名を出力ファイル名に変えない")
    pl.add_argument("--overwrite", action="store_true")

    pk = sub.add_parser("concat", help="クリップを連結する")
    pk.add_argument("inputs", nargs="+")
    pk.add_argument("-o", "--output", required=True)
    pk.add_argument("--blend", type=_parse_blend, default=0, help="ブレンドのフレーム数(つなぎ目ごとなら 10,5)")
    pk.add_argument("--align", choices=["none", "position", "position+yaw"], default="position",
                    help="ルートの位置合わせ(既定 position)。ブレンド 0 のときは A の速度で 1 フレーム先に置く")
    pk.add_argument("--easing", choices=["smoothstep", "linear"], default="smoothstep")
    pk.add_argument("--range", type=_parse_range, action="append", dest="ranges",
                    help="クリップごとの切り出し 開始:終了(入力の順。省略は全体)")
    pk.add_argument("--root-bone")
    pk.add_argument("--no-hip-height", action="store_true", help="腰の高さの補正をしない")
    pk.add_argument("--loop", type=int, help="連結の結果をループ化する(ブレンドのフレーム数)")
    pk.add_argument("--loop-root", choices=["inplace", "travel", "travel+yaw"], default=None,
                    help="ループ化のルートの扱い(--loop と一緒に。既定 inplace)")
    pk.add_argument("--keep-take-names", action="store_true", help="テイク名を出力ファイル名に変えない")
    pk.add_argument("--overwrite", action="store_true")

    pr = sub.add_parser("render", help="プロジェクト(.meproj)を FBX に書き出す")
    pr.add_argument("project")
    pr.add_argument("-o", "--output", required=True)
    pr.add_argument("--generate", action="store_true", help="未生成のすき間を MotionBricks で生成する(GPU)")
    pr.add_argument("--allow-placeholder", action="store_true", help="未生成のすき間を仮の補間のまま書き出す")
    pr.add_argument("--keep-take-names", action="store_true", help="テイク名を出力ファイル名に変えない")
    pr.add_argument("--overwrite", action="store_true")
    pr.add_argument("--mb-root", help="MotionBricks の場所")

    pm = sub.add_parser("mbcheck", help="MotionBricks を使えるか調べる")
    pm.add_argument("--engine", action="store_true", help="エンジンも起動してみる(GPU)")
    pm.add_argument("--mb-root", help="MotionBricks の場所")

    pg = sub.add_parser("gui", help="GUI を起動")
    pg.add_argument("files", nargs="*")
    return p


_LOOP_ROOT_LABEL = {"inplace": "その場", "travel": "前進を保つ", "travel+yaw": "前進と旋回を保つ"}


def _print_result(res: dict) -> None:
    print(f"書き出しました: {res['output']}({res['frames']} フレーム)")
    lp = res.get("loop")
    if lp:
        line = (f"ループ化: ブレンド {lp['blend']}、周期 {lp['period']} フレーム(最後のフレームは最初と同じポーズ)、"
                f"ルート {lp['root']}({_LOOP_ROOT_LABEL[lp['root']]})、元の 1 周の移動 {lp['travel']:.3f} m")
        if lp["root"] == "travel+yaw":
            line += f"、1 周の旋回 {lp['yaw_deg']:.1f}°"
        print(line)
    _print_warnings(res["warnings"])


def _print_warnings(ws) -> None:
    for w in ws:
        print(f"警告: {w}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdio()
    args = build_parser().parse_args(argv)
    if args.cmd in (None, "gui"):
        from .gui.app import run
        return run(getattr(args, "files", []) or [])
    try:
        from .core import api
        if args.cmd == "info":
            info = api.inspect_file(args.input)
            if args.json:
                if not args.bones:
                    info = {k: v for k, v in info.items() if k != "bones"}
                print(json.dumps(info, ensure_ascii=False, indent=2))
            else:
                last = info["frames"] - 1
                print(f"ファイル    : {info['path']}")
                print(f"版          : {info['version']}(フッタ {info['footer_style']})")
                print(f"Creator     : {info['creator']}")
                print(f"軸          : 上 {info['up_axis']} / 前 {info['front_axis']}、1 単位 = {info['unit_scale']:g} cm")
                print(f"fps         : {info['fps']:g}")
                print(f"フレーム数  : {info['frames']}(0〜{last}、{info['duration']:.3f} 秒)")
                print(f"ルートボーン: {info['root_bone']}")
                print(f"モデル数    : {info['n_models']}(LimbNode {info['n_limb_nodes']})")
                print(f"カーブ数    : {info['n_curves']}")
                if args.bones:
                    print("ボーン:")
                    for b in info["bones"]:
                        flags = "".join(c if b[c.lower()] else "-" for c in "TRS")
                        print(f"  {flags}  {b['name']}  ({b['kind']}, 親 {b['parent']})")
            _print_warnings(info["warnings"])
            return 0
        if args.cmd == "cut":
            res = api.cut_file(args.input, args.output, args.start, args.end, overwrite=args.overwrite,
                               rename_takes=not args.keep_take_names)
            _print_result(res)
            return 0
        if args.cmd == "loop":
            res = api.loop_file(args.input, args.output, blend_frames=args.blend, root=args.root,
                                start=args.start, end=args.end, easing=args.easing, root_bone=args.root_bone,
                                overwrite=args.overwrite, rename_takes=not args.keep_take_names)
            _print_result(res)
            return 0
        if args.cmd == "concat":
            if args.loop_root is not None and args.loop is None:
                raise ValueError("--loop-root は --loop と一緒に指定してください")
            res = api.concat_files(args.inputs, args.output, ranges=_ranges(args), blend_frames=args.blend,
                                   align=args.align, easing=args.easing, root_bone=args.root_bone,
                                   overwrite=args.overwrite, hip_height=not args.no_hip_height,
                                   loop=args.loop, loop_root=args.loop_root or "inplace",
                                   rename_takes=not args.keep_take_names)
            _print_result(res)
            return 0
        if args.cmd == "render":
            return _render(args)
        if args.cmd == "mbcheck":
            return _mbcheck(args)
    except (MotionEditError, ValueError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError) as e:
        print(f"エラー: ファイルを開けません: {e.filename or e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    return 1


def _soma_ref(root, fetch: bool):
    from .core.soma import SomaRef
    from .mb import client, paths
    if paths.soma_ref_valid(None):
        return SomaRef.load(paths.soma_ref_path())
    if not fetch:
        return None
    return client.fetch_soma_ref(root=root)


def _has_gaps(project: str) -> bool:
    from .core.project import ProjectError, load_project
    try:
        return any(j.gap > 0 for j in load_project(project).spec.joints)
    except ProjectError:
        return False


def _render(args) -> int:
    from .core.project import ProjectError, render_project
    from .mb.client import BlockingEngine, MbError
    holder: dict = {}

    def gen(req):
        if "eng" not in holder:
            print("MotionBricks を起動しています…", file=sys.stderr)
            holder["eng"] = BlockingEngine(root=args.mb_root)
        return holder["eng"].generate(req)
    try:
        # すき間があれば、--generate がなくても基準骨格を取る(GPU なしで取れる。生成済みの結果を使うのに要る。監査4 A12)
        soma = None
        try:
            soma = _soma_ref(args.mb_root, args.generate or _has_gaps(args.project))
        except MbError as e:
            if args.generate:
                raise
            print(f"警告: 生成エンジンの情報を取れません({e})。`python -m motionedit mbcheck` を確かめてください",
                  file=sys.stderr)
        res = render_project(args.project, args.output, generator=gen if args.generate else None, soma_ref=soma,
                             allow_placeholder=args.allow_placeholder, overwrite=args.overwrite,
                             rename_takes=False if args.keep_take_names else None)
    except MbError as e:
        print(f"エラー: MotionBricks: {e}", file=sys.stderr)
        return 2
    except ProjectError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    finally:
        if "eng" in holder:
            holder["eng"].close()
    if res["generated"]:
        print(f"すき間を {res['generated']} 個生成しました")
    _print_result(res)
    return 0


def _mbcheck(args) -> int:
    from .mb import client, paths
    root = paths.mb_root(args.mb_root)
    print(f"MotionBricks : {root}")
    print(f"作業フォルダ : {paths.data_dir()}")
    why = paths.check_installation(root)
    if why:
        print(f"エラー: {why}", file=sys.stderr)
        return 2
    local = paths.local_plans()
    print(f"プラン       : {local[-1] if local else '(MotionEdit 側になし。初回の起動でコピーします)'}")
    try:
        ref = client.fetch_soma_ref(root=root, use_cache=False)
        print(f"基準骨格     : {len(ref.names)} 関節(取得できました)")
        if args.engine:
            with client.BlockingEngine(root=root) as eng:
                r = eng.ready
                print(f"エンジン     : 起動 {eng.startup_s:.1f} 秒、TensorRT {r.get('tensorrt')}、{r.get('device')}")
    except client.MbError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    print("使えます")
    return 0


def _ranges(args):
    if not args.ranges:
        return None
    r = list(args.ranges)
    if len(r) > len(args.inputs):
        raise ValueError(f"--range が入力の数({len(args.inputs)})より多く指定されています")
    return r + [None] * (len(args.inputs) - len(r))
