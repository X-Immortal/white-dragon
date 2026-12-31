# 白龙娘 · 三维全身模型

角色原设出自 ZipZipPipe 的 [GPT 三视图](https://www.bilibili.com/opus/1238613841710940181)。模型采用双翼展开的站姿，长发垂至腰后，带鳞片的龙尾从裙摆后方卷起。服装遮住的躯干做了简化。

## 许可与二次创作

- **程序代码**采用 [MIT](LICENSE)。可以修改、分发和商用，分发代码或其实质性部分时请保留版权和许可声明。
- **原创美术资产**采用 [CC BY-NC-SA 4.0](LICENSE-ASSETS)。可以为非商业目的分享和改编。公开分享时请署名、附上许可链接并注明改动，改编作品按相同或兼容的许可共享。

角色原设和第三方素材遵循各自的授权。使用模型、制作动画或发布桌宠前，请查看[适用范围、素材来源和署名示例](NOTICE.md)。

## 编辑角色和动画

正式工程存放在 [blender/](blender/)，由 Git LFS 管理。首次使用时安装 [Git LFS](https://git-lfs.com/)，在仓库根目录运行以下命令，下载当前版本的工程文件。

```sh
git lfs install --local
git lfs pull
```

日常修改直接保存在 Blender 工程里。脚本按功能提交，角色造型、绑定或镜头定稿时，将有改动的工程和依赖它们的配套修改一起提交。

用 Blender 5.3 打开工程。以下六个工程通过相对路径引用，移动时请放在同一目录。只想看造型时，打开[展示棚](blender/WhiteDragon-Studio.blend)，将时间轴切到第 1 至 6 帧，按 `F12` 渲染当前视角。

| 工程 | 编辑内容 |
|---|---|
| [角色母版](blender/WhiteDragon-Character.blend) | 身体、五官、头发、龙角、双翼、龙尾、骨架和表情形态键。默认展示穿好服装的角色，站姿取自观星台第 82 帧。 |
| [观星台服装](blender/WhiteDragon-Costume.blend) | 裙装、广袖、鞋和配套饰品的网格、权重与材质。 |
| [动作库](blender/WhiteDragon-Actions.blend) | 两段表演的骨骼和表情关键帧。每段动作各有一个可播放、可编辑的场景。 |
| [展示棚](blender/WhiteDragon-Studio.blend) | 统一灯光下的六个机位，依次为正面、斜侧面、侧面、背面、肖像和脸部特写。 |
| [观星台](blender/WhiteDragon-Observatory.blend) | 思索、托星和吹散星光的镜头、灯光、星光特效与合成，600 帧，60 fps。 |
| [迈步探身](blender/WhiteDragon-Approach.blend) | 迈步、俯身和微笑时的跟拍镜头、星空布景与灯光，192 帧，30 fps。 |

服装工程按骨架的静置姿态展示衣物。角色母版链接整套服装，通过库覆盖（Library Override）把衣物绑定到角色骨架。修改现有衣物后，保存服装工程并重新打开母版即可试穿。

要试不同配色或裁剪，可把服装工程另存为新文件，沿用原有集合和物体名，再把角色母版中的服装库路径改到新文件。新增衣物需要在母版里绑定骨架，改动网格拓扑后要检查蒙皮权重。

在动作库顶部的场景选择器中，选择 `Consider and lift the star` 编辑观星台表演，或选择 `Step and lean` 编辑迈步探身。每段动作同时控制骨架和 36 组表情形态键。两个镜头工程各自链接角色母版和对应动作，重新打开即可看到改动。要用同一段表演拍新镜头，可将对应的镜头工程另存为新文件并更换相机或布景。侧脸的唇线会跟随当前场景的相机和头部朝向。

[静态模型](blender/WhiteDragon.blend)和[《初雪》](blender/WhiteDragon-Snow.blend)各自独立。

[展示图和字幕](renders/)随仓库提供。本地导出的 GLB、离线预览页和视频放在 `exports/`，Git 会忽略这个目录。

[渲染代码和资源](rendering/)供《第一束光》、离线预览页和历史生成脚本使用。要从几何参数和动作数据重建早期模型，见[历史工程重建说明](legacy/README.md)。

根目录的 `work/` 存放渲染帧、混音和本地实验。清理时请保留 `work/archive/` 中的独立版迈步工程和旧版验证数据，以及 `work/preview/` 中的观星台预览源码。预览页的构建产物单独写入 `work/preview/build/`。

![白龙娘正面、侧面和背面](renders/three-views.png)

## 观星台造型

[查看托星剧照](renders/observatory.png) · [打开 Blender 工程](blender/WhiteDragon-Observatory.blend)

白龙娘一脚略靠前，双手垂在裙侧。她偏头思索，左手食指轻轻靠近下巴，右手随肩膀向后摆。她垂眼看向指尖，翻开手掌，一颗星星从掌心升起。吹散星光后，她放下手，袖摆轻晃，慢慢落定。

[![静立、思索和托星，点击查看手势动画](renders/observatory-poses.png)](renders/observatory-gestures.webp)

打开 Blender 工程，默认看到第 82 帧的全身站姿。第 201 帧是思索，第 329 帧是托星，第 481 帧是吹气，第 579 帧袖口落定。按 `F12` 渲染时，合成器会水平翻转画面，让角色朝向左侧的对话区。

要调整观星台的全身姿势，在动作库的 `Consider and lift the star` 场景中选中骨架 `White Dragon · Performance`，切到姿态模式，打开视口的叠加显示。移动 `Hips` 调整重心，依次旋转 `Spine`、`Chest` 和 `Neck` 调整腰、胸和颈部的朝向。龙尾随骨盆移动，双翼随胸部转动。

`Foot controls` 集合中的 `FootIK` 控制落脚点，`KneePole` 引导膝盖朝向。绕局部 X 轴正向旋转 `ToeRoll`，鞋跟先抬起，支点从前脚掌移到鞋尖。`Skirt` 集合中的 `Drape` 随膝盖移动，`Hem` 随鞋在地面上移动，`TrainBack` 控制后裙摆。摆好腿后，可以单独调整这三处布料。

每只广袖由一张连通的网格构成，上端绕臂环收拢，另一圈开放边沿着袖口延伸至下摆。骨架的 `Sleeves` 集合中，`Cuff` 控制袖口，`Sleeve` 控制肘下垂褶，`Train` 控制下摆。后缀 `.L` 对应角色的左手，`.R` 对应右手。左手抬起时，袖口沿前臂向肘部回滑，`Fold.L` 撑开肘弯内侧的布料，`Gather.L` 带起下摆，`Pleat.L` 收拢肘后的余量。右袖口顺着前臂向下展开，垂褶落在手腕后方。

## 动画短片《初雪》

白龙娘在糖葫芦摊前认出你，抬手打了个招呼。一朵雪花悬在她的掌心上方。她凑近，轻轻把它吹向你。

[渲染短片](#重新渲染初雪)（10 秒，1080p，60 fps） · [查看剧照](renders/first-snow.png) · [下载 Blender 工程](blender/WhiteDragon-Snow.blend)

短片由 Blender Cycles 渲染。角色采用三渲二风格，银发、龙角和衣料用三档明暗表现体积，雪花的蓝光随手势在掌心移动。MP4 内含立体声配乐、衣袖摩擦声、手链轻响和呼气声，无对白，单独发送即可观看。

## 动画短片《第一束光》

白龙娘从终端里探出头，借来一个光标，在夜空里画出一头鲸。[渲染短片](#重新渲染第一束光)（68 秒，1080p，60 fps）。视频内含普通话合成配音、立体声配乐和中文字幕，单独发送 MP4 即可观看。剪辑时可另取 [SRT 字幕](renders/subtitles/first-light.srt)。

## 查看模型

`exports/idle.mp4` 和 `exports/turntable.mp4` 是两段 60 fps 的无声视频。肖像动画用 8 秒展示转头、眨眼、微笑和展翼。全身环绕用 16 秒绕角色一周，能看到长发和龙尾的摆动。

用支持 WebGL 2 的 Chrome 或 Edge 打开 `exports/WhiteDragon.html`。文件内含模型、原画和渲染程序，可直接离线查看。静态图另有[全身](renders/full.png)、[肖像](renders/portrait.png)和[脸部特写](renders/face.png)。

- 默认显示全身，循环播放 8 秒的待机动画。系统开启「减少动态效果」时，点击播放按钮启动动画。
- 按 `K` 播放或暂停，拖动进度条定格动作。点停止按钮或按 `Esc` 恢复静态站姿。
- 按 `1` 至 `6` 依次切换全身、正面、侧面、背面、肖像和特写。
- 拖动旋转，右键拖动平移，滚轮缩放。双击画面或按 `0` 恢复当前预设视角。
- 按 `C` 进入「对照原图」，从正面、侧面、背面中选择角度。此时模型回到静态站姿，拖动和缩放会同时作用于两幅画面。点「头部对照」可在全身和头部之间切换。再次按 `C` 恢复之前的播放状态。
- 按 `M` 切换白模，按 `F` 切换全屏。点击相机图标可保存当前角度的透明背景 PNG。

## 编辑模型

用 Blender 打开 [WhiteDragon-Snow.blend](blender/WhiteDragon-Snow.blend) 可编辑《初雪》。按空格在相机视角预览动作，按 `F12` 查看当前帧的光照、材质和景深。时间轴上第 1、109、357、415、533 帧分别对应抬眼、挥手、掌心特写、吹雪和笑脸五个镜头的起点。

工程用 76 根骨骼控制动作，用形态键控制表情。立体声混音已内嵌。要调整声音的起止时间，选中扬声器对象 `First snow`，在非线性动画编辑器中移动音频片段。

白龙娘举起的是左手，对应画面右侧的 `Hand · L`。掌心、虎口和五指共用一张连续网格。选中骨架的 `Fingers` 集合里带 `.L` 后缀的骨骼可调整指节。按左右方向键逐帧查看。第 190 至 222 帧能看到手腕和指尖先后换向，第 375 至 390 帧能看到手腕下沉、指尖依次收拢。

在着色器编辑器中打开 `Frost · Hair` 或 `Frost · Hand`，通过 `Shadow break` 和 `Light break` 节点调整明暗分界。脸上的刘海投影来自头部网格的 `Fringe shade` 颜色属性，修改刘海造型后可用顶点绘制调整投影。

要编辑待机动画，在 Blender 中导入 `exports/WhiteDragon-Idle.glb`。其中的 `Idle` 动作使用 30 根骨骼控制上身、头发、耳饰、双翼和龙尾，用形态键控制视线、眨眼和微笑。若要按原采样率循环预览，导入前把场景帧率调至 60 fps，导入后将播放范围设为第 0 至 479 帧。第 480 帧与第 0 帧姿势相同。

要编辑静态模型，在 Blender 中打开 [WhiteDragon.blend](blender/WhiteDragon.blend)。工程按部位组织四边面网格，`Hair`、`Costume` 和 `Jewellery` 集合分别存放头发、服装和首饰，`Dragon` 集合存放龙翼和龙尾。

按 `F12` 可用默认相机 `Full figure` 渲染全身。另有肖像、脸部特写、正面、侧面、背面和四分之三视角相机。

网格的 `Pigment` 属性保存底色，`Portrait` 保存含明暗的顶点色。`exports/WhiteDragon.glb` 使用后者和 `KHR_materials_unlit`。预览页另行计算轮廓线和高光，因此不同查看器的线条与光泽会有差异。

## 检查和渲染 Blender 工程

以下命令在项目根目录的 PowerShell 中运行。[穿模检查](tools/clearance.py)读取当前场景里的白龙娘和服装，默认检查首尾帧与时间轴标记帧。在命令末尾加 `-- --all` 可逐帧检查。检查完成后会回到原来的帧。

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender --factory-startup -b --disable-autoexec blender/WhiteDragon-Observatory.blend `
  --python-exit-code 1 -P tools/clearance.py
& $blender --factory-startup -b --disable-autoexec blender/WhiteDragon-Approach.blend `
  --python-exit-code 1 -P tools/clearance.py
& $blender --factory-startup -b --disable-autoexec blender/WhiteDragon-Actions.blend `
  -S "Step and lean" --python-exit-code 1 -P tools/clearance.py
```

- 各段动作都会检查袖身连通性、袖边长度、臂环贴合、前臂扭转，以及手指、衣袖、挂饰、头发、五官和龙翼等部位的穿插。
- 角色母版和观星台还会测试弯腰、屈膝、抬跟、左右脚迈步和转身，检查鞋底高度、膝盖朝向以及裙摆与腿、鞋饰和腰饰的穿插。
- 观星台根据 `At ease`、`Consider`、`Guiding star`、`Exhale` 和 `Settle` 五个标记检查抬手和落袖的高度，以及侧脸唇线与脸颊的距离。

[批量渲染](tools/cycles_render.py)沿用工程的机位、帧范围和输出路径，优先使用 OptiX，未检测到可用设备时使用 CPU。工程里的 `//../work/` 指向项目根目录下的 `work/`。例如，以下命令会将展示棚的六个视角渲染到 `work/studio/`。

```powershell
& $blender --factory-startup -b --disable-autoexec blender/WhiteDragon-Studio.blend `
  --python-exit-code 1 -P tools/cycles_render.py
```

### 观星台环绕镜头

[环绕渲染](tools/showcase.py)在当前 Blender 进程中加入星盘地面、背景和相机运动。把 `-a` 换成 `-f 329` 可单独渲染托星画面。完整动画的帧序列写入 `work/observatory/frames/`。FFmpeg 把它们合成为 `exports/observatory.mp4`，已有同名视频时请指定新文件名。

```powershell
& $blender --factory-startup -b --disable-autoexec blender/WhiteDragon-Observatory.blend `
  --python-exit-code 1 -P tools/showcase.py -a
New-Item -ItemType Directory -Force -Path exports | Out-Null
wsl.exe --exec ffmpeg -n -xerror -framerate 60 -start_number 1 -i work/observatory/frames/f%04d.png `
  -frames:v 600 -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_trc=bt709" `
  -c:v libx264 -preset slow -crf 15 -g 120 -colorspace bt709 -color_primaries bt709 -color_trc bt709 `
  -movflags +faststart exports/observatory.mp4
```

### 迈步探身动画

白龙娘转过头，往前走两步，左手轻拢在胸前。她俯身看向下方，抬眼一笑，起身时放下左手。

```powershell
& $blender --factory-startup -b --disable-autoexec blender/WhiteDragon-Approach.blend `
  --python-exit-code 1 -P tools/cycles_render.py
```

渲染结果保存在 `work/observatory/approach/`。第 34 帧右脚落地，第 50 帧左脚跟上，第 78 帧俯身，第 105 帧抬眼，第 121 帧闭眼笑。

### 重新渲染初雪

[《初雪》工程](blender/WhiteDragon-Snow.blend)将帧序列写入 `work/first-snow/frames/`。合成视频前，确认 `work/first-snow/first-snow.wav` 是要使用的混音。若只有工程文件，可从 Blender 解包内嵌混音。

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender --factory-startup -b --disable-autoexec blender/WhiteDragon-Snow.blend `
  --python-exit-code 1 -P tools/cycles_render.py
wsl.exe --exec ffmpeg -n -xerror -framerate 60 -start_number 1 -i work/first-snow/frames/f%04d.png `
  -i work/first-snow/first-snow.wav -t 10 `
  -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_trc=bt709" `
  -c:v libx264 -preset slow -crf 15 -g 120 -colorspace bt709 -color_primaries bt709 -color_trc bt709 `
  -c:a aac -b:a 256k -movflags +faststart work/first-snow/first-snow.mp4
```

FFmpeg 安装在 Windows 的 PATH 中时，去掉 `wsl.exe --exec`。输出文件已存在时，请指定新文件名。剧照取自第 190 帧。

## 重新渲染第一束光

[短片脚本](film/movie.py)默认从 `exports/WhiteDragon-Idle.glb` 读取网格、骨骼和表情。镜头、表演和星鲸动画由 `film/` 下的脚本控制。口型取自独立人声，光环随立体声混音的频谱变化。

原版短片目录 `../first-light/` 需包含 `dialogue.py`、`dialogue.flac` 和 `build/mix.wav`。若缺少混音，在该目录的原版 Python 环境中运行 `python score.py`。短片使用 Windows 字体目录中的 Noto Serif SC、微软雅黑、Baskerville Old Face、Consolas、Times New Roman 和 Segoe UI Symbol。可用环境变量 `FILM_FONTS` 指定目录。

在 Windows 上使用 Python 3.12 和支持 OpenGL 4.3 的显卡，在项目根目录运行以下命令。若 FFmpeg 安装在 Windows 的 PATH 中，省略 `--wsl`。

```powershell
python -m pip install -r requirements.txt
python film/movie.py --wsl
python film/movie.py --wsl --start 32 --end 40 --width 1280 --output work/first-light/whale.mp4
```

默认生成 `work/first-light/first-light.mp4`（1920 × 1080、60 fps），可用 `--output` 指定其他路径。完整渲染还会在输出目录的 `subtitles/` 下写出 SRT。加 `--clean` 可去掉对白字幕，完整渲染时 SRT 与视频放在一起。

要使用[重建的待机模型](legacy/README.md)，在命令末尾加 `--model work/rebuild/WhiteDragon-Idle.glb`。
