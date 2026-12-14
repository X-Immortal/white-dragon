# 白龙娘 · 三维肩像

角色原设出自 ZipZipPipe 的 [GPT 三视图](https://www.bilibili.com/opus/1238613841710940181)。这是一座静态肩像，后发在肩下收束，展示底座可单独隐藏。模型不含全身、骨骼或表情绑定。

![白龙娘正面、侧面和背面](renders/three-views.png)

## 查看模型

双击 [WhiteDragon.html](WhiteDragon.html)，用支持 WebGL 2 的 Chrome 或 Edge 打开。模型、原画和渲染程序都在这个文件内，离线即可查看。静态图另有[肖像](renders/portrait.png)和[脸部特写](renders/face.png)。

- 拖动旋转，右键拖动平移，滚轮缩放。双击画面或按 `0` 恢复当前预设视角。
- 按 `C` 切换「对照原图」，从正面、侧面、背面中选一个角度。拖动和缩放会同时作用于两幅画面。
- 按 `M` 切换白模，按 `F` 切换全屏。点击相机图标可保存当前角度的透明背景 PNG。

## 编辑模型

在 Blender 中打开 [WhiteDragon.blend](WhiteDragon.blend)。工程按部位组织四边面网格，底座在 `Display` 集合。默认相机为 `Portrait`，按 `F12` 渲染。另有脸部特写、正面、侧面、背面和四分之三视角相机。

网格的 `Pigment` 属性保存底色，`Portrait` 保存含明暗的顶点色。[WhiteDragon.glb](WhiteDragon.glb) 使用后者和 `KHR_materials_unlit`。预览页另行计算轮廓线和高光，因此不同查看器的线条与光泽会有差异。

## 从源码生成

以下 PowerShell 命令在项目根目录执行。生成模型和图片使用 Python 3.12 与 OpenGL 4.3，生成和校验工程使用 Blender 5.2.5 LTS。重新生成会覆盖同名成品，手工编辑过的工程请先另存。

```powershell
python -m pip install -r requirements.txt
python src/build.py
$blender = '..\tools\blender-5.2.5-windows-x64\blender.exe'
& $blender -b --factory-startup --python-exit-code 1 -P src/blender_scene.py
& $blender -b --factory-startup --python-exit-code 1 -P src/check_exports.py
python src/preview.py
python src/portraits.py
```

`src/preview.py` 默认读取 `../references/gpt/zipzippipe-bilibili-1238613841710940181-01.png`。原图放在其他目录时，可用 `--sheet` 指定同一份 2048 × 1152 PNG。
