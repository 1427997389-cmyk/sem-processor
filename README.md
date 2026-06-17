# SEM Processor — 电镜图片批量处理工具

自动裁剪 SEM 数据栏/黑边、移除原图标尺、绘制出版物级新标尺，批量输出 16-bit TIF。

## 快速开始

```bash
pip install -r requirements.txt

# 预览第一张
python run_sem.py --dir ./images/ --preview

# 确认参数后批量处理
python run_sem.py --dir ./images/ --batch --scale 1 um
```

## Python API

```python
from sem_processor import quick_process

# 一行批量
quick_process('./images/', './output/', scale_value=1, scale_unit='µm', scale_pixels=305)

# 高级用法
from sem_processor import SEMProcessor, ImageIO
proc = SEMProcessor()
result = proc.process_one('sample.tif',
    manual_scale={'value': 1, 'unit': 'µm', 'pixel_length': 305})
ImageIO.save(result['pixels'], 'output.tif')
```

## 功能

| 阶段 | 说明 |
|------|------|
| 裁剪 | 自动检测数据栏（亮底/暗底）+ 黑边，三策略取最优 |
| 移除原标尺 | OpenCV inpainting 无缝擦除 |
| 增强 | 可选 CLAHE/锐化/去噪（默认全关，保留原图对比度） |
| 标尺渲染 | PIL 纯白无边框直线，文字在上方，支持 μm |
| 压缩包 | 支持 .zip / .rar / .7z 直接输入 |

## 已适配型号

| 型号 | 数据栏 | 标尺格式 |
|------|--------|----------|
| Hitachi SU8600 | 暗底亮字 | 虚线嵌入微区图底部 |

新型号自动检测，手动确认后保存到 `models.yaml`。

## 依赖

```
numpy opencv-python pillow scipy tifffile scikit-image matplotlib
rich click pyyaml imageio
```

OCR 功能需要 Tesseract：[Windows 安装包](https://github.com/UB-Mannheim/tesseract/wiki)

## License

MIT
