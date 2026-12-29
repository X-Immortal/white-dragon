# 白龙娘 · 三维全身模型

角色原设出自 ZipZipPipe 的 [GPT 三视图](https://www.bilibili.com/opus/1238613841710940181)。模型采用双翼展开的站姿，长发垂至腰后，带鳞片的龙尾从裙摆后方卷起。服装遮住的躯干做了简化。

仓库包含三个 Blender 工程、制作脚本和展示图。GLB 模型、离线预览页和 MP4 视频保存在本地，生成步骤见[从源码生成](#从源码生成)。

![白龙娘正面、侧面和背面](renders/three-views.png)

## 观星台造型

[查看托星剧照](renders/observatory.png) · [打开 Blender 工程](WhiteDragon-Observatory.blend)

白龙娘一脚略靠前，双手垂在裙侧。她偏头思索，左手食指轻轻靠近下巴，右手随肩膀向后摆。她垂眼看向指尖，翻开手掌，一颗星星从掌心升起。吹散星光后，她放下手，袖摆轻晃，慢慢落定。

[![静立、思索和托星，点击查看手势动画](renders/observatory-poses.png)](renders/observatory-gestures.webp)

打开 Blender 工程，默认看到第 82 帧的全身站姿。第 201 帧是思索，第 329 帧是托星，第 481 帧是吹气，第 579 帧袖口落定。按 `F12` 渲染时，合成器会水平翻转画面，让角色朝向左侧的对话区。

要摆全身姿势，在大纲视图选中骨架 `White Dragon · Performance`，切到姿态模式，打开视口的叠加显示。移动 `Hips` 调整重心，依次旋转 `Spine`、`Chest` 和 `Neck` 调整腰、胸和颈部的朝向。龙尾随骨盆移动，双翼随胸部转动。

`Foot controls` 集合中的 `FootIK` 控制落脚点，`KneePole` 引导膝盖朝向。绕局部 X 轴正向旋转 `ToeRoll`，鞋跟先抬起，支点从前脚掌移到鞋尖。`Skirt` 集合中的 `Drape` 随膝盖移动，`Hem` 随鞋在地面上移动，`TrainBack` 控制后裙摆。摆好腿后，可以单独调整这三处布料。

每只广袖由一张连通的网格构成，上端绕臂环收拢，另一圈开放边沿着袖口延伸至下摆。骨架的 `Sleeves` 集合中，`Cuff` 控制袖口，`Sleeve` 控制肘下垂褶，`Train` 控制下摆。后缀 `.L` 对应角色的左手，`.R` 对应右手。左手抬起时，袖口沿前臂向肘部回滑，`Fold.L` 撑开肘弯内侧的布料，`Gather.L` 带起下摆，`Pleat.L` 收拢肘后的余量。右袖口顺着前臂向下展开，垂褶落在手腕后方。

## 动画短片《初雪》

白龙娘在糖葫芦摊前认出你，抬手打了个招呼。一朵雪花悬在她的掌心上方。她凑近，轻轻把它吹向你。

[渲染短片](#重新渲染初雪)（10 秒，1080p，60 fps） · [查看剧照](renders/first-snow.png) · [下载 Blender 工程](WhiteDragon-Snow.blend)

短片由 Blender Cycles 渲染。角色采用三渲二风格，银发、龙角和衣料用三档明暗表现体积，雪花的蓝光随手势在掌心移动。MP4 内含立体声配乐、衣袖摩擦声、手链轻响和呼气声，无对白，单独发送即可观看。

## 动画短片《第一束光》

白龙娘从终端里探出头，借来一个光标，在夜空里画出一头鲸。[渲染短片](#重新渲染第一束光)（68 秒，1080p，60 fps）。视频内含普通话合成配音、立体声配乐和中文字幕，单独发送 MP4 即可观看。剪辑时可另取 [SRT 字幕](renders/subtitles/first-light.srt)。

## 查看模型

[渲染肖像动画和全身环绕](#重新渲染肖像动画和全身环绕)可得到两段 60 fps 的无声视频。肖像动画用 8 秒展示转头、眨眼、微笑和展翼。全身环绕用 16 秒绕角色一周，能看到长发和龙尾的摆动。

用支持 WebGL 2 的 Chrome 或 Edge 打开本地生成的 `WhiteDragon.html`。文件内含模型、原画和渲染程序，可直接离线查看。静态图另有[全身](renders/full.png)、[肖像](renders/portrait.png)和[脸部特写](renders/face.png)。

- 默认显示全身，循环播放 8 秒的待机动画。系统开启「减少动态效果」时，点击播放按钮启动动画。
- 按 `K` 播放或暂停，拖动进度条定格动作。点停止按钮或按 `Esc` 恢复静态站姿。
- 按 `1` 至 `6` 依次切换全身、正面、侧面、背面、肖像和特写。
- 拖动旋转，右键拖动平移，滚轮缩放。双击画面或按 `0` 恢复当前预设视角。
- 按 `C` 进入「对照原图」，从正面、侧面、背面中选择角度。此时模型回到静态站姿，拖动和缩放会同时作用于两幅画面。点「头部对照」可在全身和头部之间切换。再次按 `C` 恢复之前的播放状态。
- 按 `M` 切换白模，按 `F` 切换全屏。点击相机图标可保存当前角度的透明背景 PNG。

## 编辑模型

用 Blender 打开 [WhiteDragon-Snow.blend](WhiteDragon-Snow.blend) 可编辑《初雪》。按空格在相机视角预览动作，按 `F12` 查看当前帧的光照、材质和景深。时间轴上第 1、109、357、415、533 帧分别对应抬眼、挥手、掌心特写、吹雪和笑脸五个镜头的起点。

工程用 76 根骨骼控制动作，用形态键控制表情。立体声混音已内嵌。要调整声音的起止时间，选中扬声器对象 `First snow`，在非线性动画编辑器中移动音频片段。

白龙娘举起的是左手，对应画面右侧的 `Hand · L`。掌心、虎口和五指共用一张连续网格。选中骨架的 `Fingers` 集合里带 `.L` 后缀的骨骼可调整指节。按左右方向键逐帧查看。第 190 至 222 帧能看到手腕和指尖先后换向，第 375 至 390 帧能看到手腕下沉、指尖依次收拢。

从源码调整《初雪》时，三张动作表的 `frame` 都对应 Blender 的第 1 至 600 帧，每帧一行。修改后按下文的步骤重新生成动画工程。

- [头部与表情](winter/poses/expression.csv)记录上身和头部转角、两侧耳尖、视线、眼睑、眉毛与口型。视线和表情使用百分数，转角使用度。
- [肩膀与手臂](winter/poses/arm.csv)记录两侧肩膀、左腕位置、肘部弯曲方向、手臂和手腕的转角。调节 `upperRoll` 可以让上臂沿自身轴线转动，保持肘部和手腕的位置。腕部坐标采用角色局部坐标系，Y 轴向上，每单位为 0.36 毫米。肘部位置根据腕部目标和上下臂长度计算。
- [左手五指](winter/poses/fingers.csv)记录各指根部和中间关节的弯曲角度、指间张开幅度及拇指对掌角度。末节随中间关节弯曲。头发、衣袖和挂饰的跟随动作由[动作脚本](winter/performance.py)计算，一同写入骨骼关键帧。

在着色器编辑器中打开 `Frost · Hair` 或 `Frost · Hand`，通过 `Shadow break` 和 `Light break` 节点调整明暗分界。脸上的刘海投影来自头部网格的 `Fringe shade` 颜色属性，修改刘海造型后可用顶点绘制调整投影。

要编辑待机动画，先[导出模型](#从源码生成)，再在 Blender 中导入 `WhiteDragon-Idle.glb`。其中的 `Idle` 动作使用 30 根骨骼控制上身、头发、耳饰、双翼和龙尾，用形态键控制视线、眨眼和微笑。若要按原采样率循环预览，导入前把场景帧率调至 60 fps，导入后将播放范围设为第 0 至 479 帧。第 480 帧与第 0 帧姿势相同。

要编辑静态模型，在 Blender 中打开 [WhiteDragon.blend](WhiteDragon.blend)。工程按部位组织四边面网格，`Hair`、`Costume` 和 `Jewellery` 集合分别存放头发、服装和首饰，`Dragon` 集合存放龙翼和龙尾。

按 `F12` 可用默认相机 `Full figure` 渲染全身。另有肖像、脸部特写、正面、侧面、背面和四分之三视角相机。

网格的 `Pigment` 属性保存底色，`Portrait` 保存含明暗的顶点色。`src/build.py` 导出的 `WhiteDragon.glb` 使用后者和 `KHR_materials_unlit`。预览页另行计算轮廓线和高光，因此不同查看器的线条与光泽会有差异。

## 从源码生成

以下 PowerShell 命令在项目根目录执行。生成模型和图片使用 Python 3.12 与 OpenGL 4.3，生成和校验工程使用 Blender 5.2.5 LTS。重新生成会覆盖同名成品，手工编辑过的工程请先另存。

```powershell
python -m pip install -r requirements.txt
python src/build.py
python src/idle.py
```

`build.py` 和 `idle.py` 依次生成静态模型 `WhiteDragon.glb` 和待机动画 `WhiteDragon-Idle.glb`。如需重建 Blender 工程并检查导出结果，继续执行以下命令。

```powershell
$blender = '..\tools\blender-5.2.5-windows-x64\blender.exe'
& $blender -b --factory-startup --python-exit-code 1 -P src/blender_scene.py
& $blender -b --factory-startup --python-exit-code 1 -P src/check_exports.py
```

生成两份 GLB 后，可在本地制作离线预览页 `WhiteDragon.html` 和静态展示图。

```powershell
python src/preview.py
python src/portraits.py
```

`src/preview.py` 默认读取 `../references/gpt/zipzippipe-bilibili-1238613841710940181-01.png`。原图放在其他目录时，可用 `--sheet` 指定同一份 2048 × 1152 PNG。

### 重新渲染肖像动画和全身环绕

视频脚本通过 Chrome 逐帧读取 `WhiteDragon.html` 中的动作，叠加星空和水面，用 FFmpeg 的 `libx264` 编码。生成预览页后，在装有 Node.js、Chrome 和 FFmpeg 的环境中运行以下命令。

```powershell
npm install --no-save --no-package-lock playwright
node src/movies.cjs
```

若 Chrome 和 Node.js 位于 Windows，FFmpeg 位于 WSL，将第二条命令换成 `node src/movies.cjs --wsl`。

### 重新生成观星台造型

从 `WhiteDragon.blend` 重建观星台工程时，在[头部脚本](observatory/head.py)中调整脸型、五官、发束和龙角，在[站姿脚本](observatory/stance.py)中调整重心、脚步和手臂长度，在[全身绑定脚本](observatory/balance.py)中调整脚底支点、腿部关节和裙摆权重，在[衣袖裁片](observatory/wardrobe.py)中调整袖口和垂褶。

[动作脚本](observatory/pose.py)控制肩肘、手指和袖摆的运动，[表情脚本](observatory/attention.py)控制视线、头部和面部动作，[星光脚本](observatory/starlight.py)控制星体在掌心上方的生成、旋转和飘散。

```powershell
$blender = '..\tools\blender-5.2.5-windows-x64\blender.exe'
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P observatory/make.py
```

[穿模检查](observatory/clearance.py)会摆出弯腰、屈膝、抬跟、左右脚迈步和转身六种姿势，检查鞋底与地面的距离、膝盖朝向、发尾与龙尾的接触，以及裙子与双腿、鞋饰和腰饰的穿插。脚本还会检查两片袖身的连通性和开口，对照第 82 帧的站姿检查袖边长度、抬手时的下摆高度及各标记姿势的穿插。加上 `-- --all` 会逐帧检查衣袖是否自交、手指是否彼此穿插、发束是否穿过耳廓，以及手、衣袖、挂饰、龙角、龙翼和龙尾是否穿过相邻部件。

```powershell
& $blender --factory-startup -b --disable-autoexec WhiteDragon-Observatory.blend `
  --python-exit-code 1 -P observatory/clearance.py -- --all
```

[全身动画](observatory/showcase.py)在渲染时加入星盘地面，相机缓慢绕行。工程里保存的是固定机位。

```powershell
& $blender --factory-startup -b --disable-autoexec WhiteDragon-Observatory.blend `
  --python-exit-code 1 -P observatory/showcase.py -a
Copy-Item -LiteralPath work/observatory/frames/f0329.png -Destination renders/observatory.png
wsl.exe --exec ffmpeg -y -xerror -framerate 60 -start_number 1 -i work/observatory/frames/f%04d.png `
  -frames:v 600 -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_trc=bt709" `
  -c:v libx264 -preset slow -crf 15 -g 120 -colorspace bt709 -color_primaries bt709 -color_trc bt709 `
  -movflags +faststart renders/observatory.mp4
```

### 生成迈步探身动画

白龙娘转过头，往前走两步，左手轻拢在胸前。她俯身看向下方，抬眼一笑，起身时放下左手。[迈步和探身动作](observatory/footwork.py)沿用观星台工程里的手指和衣袖绑定，[表情与镜头](observatory/approach.py)单独控制视线、眨眼和取景。

```powershell
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P observatory/approach.py
```

脚本读取 `WhiteDragon-Observatory.blend`，生成 `work/observatory/WhiteDragon-Approach.blend`。动画长 6.4 秒，共 192 帧。第 34 帧右脚落地，第 50 帧左脚跟上，第 78 帧俯身，第 105 帧抬眼，第 121 帧闭眼笑。命令末尾加 `-a` 可将每帧渲染到 `work/observatory/approach/`。

起步和收步的节奏参考俄亥俄州立大学 ACCAD [Open Motion Project 的 Female 1 Walking](https://accad.osu.edu/research/motion-lab/mocap-system-and-data)（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）。

### 重新渲染初雪

以下命令在项目根目录运行，使用 Blender 5.2.5 LTS 和 WSL 中的 FFmpeg。第一条 Blender 命令从 `WhiteDragon.blend` 生成 [动画工程](WhiteDragon-Snow.blend)，并将混音写入 `work/first-snow/first-snow.wav`。如果已经在 Blender 里修改过动画，跳过这一步，单独运行 `python winter/soundtrack.py` 即可重建原始混音。

```powershell
$blender = '..\tools\blender-5.2.5-windows-x64\blender.exe'
& $blender --factory-startup -b --python-exit-code 1 -P winter/make.py
& $blender --factory-startup -b WhiteDragon-Snow.blend --python-exit-code 1 -P winter/cycles_render.py
wsl.exe --exec ffmpeg -y -xerror -framerate 60 -start_number 1 -i work/first-snow/frames/f%04d.png `
  -i work/first-snow/first-snow.wav -t 10 `
  -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_trc=bt709" `
  -c:v libx264 -preset slow -crf 15 -g 120 -colorspace bt709 -color_primaries bt709 -color_trc bt709 `
  -c:a aac -b:a 256k -movflags +faststart renders/first-snow.mp4
```

渲染脚本优先使用支持 OptiX 的显卡，未检测到时使用 CPU。FFmpeg 安装在 Windows 的 PATH 中时，去掉 `wsl.exe --exec`。渲染结果保存在 `work/first-snow/frames/`，剧照取自第 190 帧。

### 重新渲染第一束光

先按[从源码生成](#从源码生成)中的说明运行 `src/build.py` 和 `src/idle.py`。[短片脚本](film/movie.py) 直接读取 `WhiteDragon-Idle.glb` 的网格、骨骼和表情。镜头、表演和星鲸动画由 `film/` 下的脚本控制。口型取自独立人声，光环随立体声混音的频谱变化。

原版短片目录 `../first-light/` 需包含 `dialogue.py`、`dialogue.flac` 和 `build/mix.wav`。若缺少混音，在该目录的原版 Python 环境中运行 `python score.py`。短片使用 Windows 字体目录中的 Noto Serif SC、微软雅黑、Baskerville Old Face、Consolas、Times New Roman 和 Segoe UI Symbol。可用环境变量 `FILM_FONTS` 指定目录。

安装本项目的 Python 依赖后，在 Windows 上运行以下命令。若 FFmpeg 安装在 Windows 的 PATH 中，省略 `--wsl`。

```powershell
python film/movie.py --wsl --output first-light.mp4
python film/movie.py --wsl --start 32 --end 40 --width 1280 --output whale.mp4
```

默认生成 1920 × 1080、60 fps 的 MP4，完整渲染还会在输出目录的 `subtitles/` 下写出 SRT。加 `--clean` 可去掉对白字幕，完整渲染时 SRT 与视频放在一起。
