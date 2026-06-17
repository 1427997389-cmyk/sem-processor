"""
SEM 电镜图片批量处理 — CLI 入口
===============================

用法:
  python run_sem.py --dir <图片目录>                  # 交互模式（默认）
  python run_sem.py --dir <图片目录> --preview        # 仅预览第一张
  python run_sem.py --dir <图片目录> --batch          # 自动批量处理
  python run_sem.py --dir <图片目录> --scale 10 um    # 手动指定标尺

示例:
  python run_sem.py --dir ./raw-images/
  python run_sem.py --dir ./raw-images/ --preview
  python run_sem.py --dir ./raw-images/ --batch --scale 5 um
  python run_sem.py --dir ./raw-images/ --output ./results/ --no-enhance
"""

import sys
from pathlib import Path

# 确保 sem-tools 目录在 sys.path
sys.path.insert(0, str(Path(__file__).parent))

import click
from sem_processor import SEMProcessor, quick_process, ImageIO


@click.command()
@click.option("--dir", "-d", "input_dir", required=True,
              type=click.Path(exists=True), help="SEM 图片所在目录")
@click.option("--output", "-o", default=None,
              type=click.Path(), help="输出目录（默认: <input>/processed/）")
@click.option("--preview", is_flag=True, help="仅处理第一张图片并生成对比预览")
@click.option("--batch", is_flag=True, help="自动批量处理所有图片（跳过预览确认）")
@click.option("--scale", nargs=2, default=None,
              metavar="VALUE UNIT", help="手动指定标尺，如: --scale 10 um")
@click.option("--scale-pixels", type=int, default=0,
              help="标尺像素长度（可选）")
@click.option("--no-crop", is_flag=True, help="跳过裁剪")
@click.option("--no-enhance", is_flag=True, help="跳过增强")
@click.option("--no-scalebar", is_flag=True, help="跳过标尺绘制")
@click.option("--verbose", "-v", is_flag=True, help="详细输出")
def main(input_dir, output, preview, batch, scale, scale_pixels,
         no_crop, no_enhance, no_scalebar, verbose):
    """
    SEM 电镜图片批量处理工具

    自动检测数据栏和黑边 → 裁剪 → 增强 → 提取/重绘标尺 → 输出
    """

    input_dir = Path(input_dir)
    output_dir = Path(output) if output else input_dir / "processed"

    # 收集图片
    exts = {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp'}
    paths = sorted([p for p in input_dir.iterdir()
                    if p.suffix.lower() in exts and p.is_file()])

    if not paths:
        click.echo(f"❌ 未找到图片文件: {input_dir}", err=True)
        click.echo(f"   支持的格式: {', '.join(exts)}")
        return

    click.echo(f"📂 找到 {len(paths)} 张图片")
    for p in paths[:5]:
        click.echo(f"   {p.name}")
    if len(paths) > 5:
        click.echo(f"   ... 还有 {len(paths) - 5} 张")

    # 标尺手动参数
    manual_scale = None
    if scale:
        manual_scale = {
            'value': float(scale[0]),
            'unit': scale[1],
            'pixel_length': scale_pixels,
        }
        click.echo(f"📏 手动标尺: {scale[0]} {scale[1]}")

    # ── 预览模式 ────────────────────────────────────
    if preview:
        click.echo(f"\n🔍 预览模式: {paths[0].name}")

        proc = SEMProcessor()
        result = proc.process_one(paths[0], manual_scale=manual_scale)

        # 预览图
        preview_path = output_dir / "preview" / f"{paths[0].stem}_preview.png"
        proc.generate_preview(result, preview_path)

        click.echo(f"   预览图: {preview_path}")
        click.echo(f"   尺寸: {result['pixels'].shape}")
        click.echo(f"   标尺: {result.get('scale_info', {})}")

        if verbose:
            click.echo(f"\n📋 处理日志:")
            for line in proc.log:
                click.echo(f"   {line}")

        return

    # ── 批量模式 ────────────────────────────────────
    if batch:
        click.echo(f"\n⚙️  批量处理 {len(paths)} 张图片...")

        proc = SEMProcessor()

        # 按需禁用阶段
        if no_crop:
            proc.stages[0] = ("crop", proc.stages[0][1], False)
        if no_enhance:
            proc.stages[1] = ("enhance", proc.stages[1][1], False)
        if no_scalebar:
            proc.stages[2] = ("scalebar", proc.stages[2][1], False)

        def progress(i, total, name):
            bar = "█" * int((i + 1) / total * 20)
            click.echo(f"\r   [{bar:<20}] {i+1}/{total} {name}", nl=False)

        results = proc.process_batch(
            paths, output_dir, scale_info=manual_scale, on_progress=progress)

        ok = sum(1 for r in results if r['status'] == 'ok')
        click.echo(f"\n\n✅ 完成: {ok}/{len(results)} 张")
        click.echo(f"   TIF 成品: {output_dir / 'final'}")
        click.echo(f"   PNG 预览: {output_dir / 'preview'}")

        if verbose:
            for line in proc.log:
                click.echo(f"   {line}")
        return

    # ── 交互模式（默认）─────────────────────────────
    click.echo(f"\n🖐  交互模式 — 先处理第一张确认参数")

    proc = SEMProcessor()
    sample = proc.process_one(paths[0], manual_scale=manual_scale)

    # 保存对比预览
    preview_path = output_dir / "preview" / f"{paths[0].stem}_preview.png"
    proc.generate_preview(sample, preview_path)

    click.echo(f"\n   📷 样图预览: {preview_path}")
    click.echo(f"   📐 检测到标尺: {sample.get('scale_info', {})}")
    click.echo(f"   📋 处理步骤:")
    for line in proc.log:
        click.echo(f"      {line}")

    click.echo(f"\n   确认无误后，运行以下命令批量处理:")
    click.echo(f"   python run_sem.py --dir {input_dir} --batch "
               f"--output {output_dir}", nl=False)
    if scale:
        click.echo(f" --scale {scale[0]} {scale[1]}")
    else:
        click.echo()


if __name__ == "__main__":
    main()
