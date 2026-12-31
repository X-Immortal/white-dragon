# 从源码重建早期模型和动画

[模型生成脚本](model/build.py)从几何参数构建静态角色，动画脚本使用这份角色和动作数据生成独立场景。脚本复用项目根目录中的[渲染代码和资源](../rendering/)与 [Blender 工具](../tools/)。重复运行会覆盖 `work/rebuild/` 里的同名文件。要编辑或渲染当前工程，见[制作指南](../docs/production.md)。

## 生成静态模型和待机动画

以下 PowerShell 命令在项目根目录执行。生成模型和图片需要 Python 3.12 与 OpenGL 4.3。按安装位置设置 `$blender`。

```powershell
python -m pip install -r requirements.txt
python legacy/model/build.py
python legacy/model/idle.py
```

`build.py` 生成静态模型 `WhiteDragon.glb` 和四边面数据 `sculpture.npz`。`idle.py` 读取静态模型，生成带骨架、表情和待机动画的 `WhiteDragon-Idle.glb`。

要重建观星台或《初雪》，先用四边面数据生成 `work/rebuild/WhiteDragon.blend`。第二条 Blender 命令检查模型和两份 GLB 的网格、颜色和动画。

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P legacy/model/blender_scene.py
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P legacy/model/check_exports.py
```

离线预览页 `work/rebuild/WhiteDragon.html` 使用待机 GLB 和原画。静态图脚本直接生成全身、肖像、脸部特写和三视图，保存在 `work/rebuild/renders/`。

```powershell
python legacy/model/preview.py
python legacy/model/portraits.py
```

`legacy/model/preview.py` 默认读取 `../references/gpt/zipzippipe-bilibili-1238613841710940181-01.png`。原图放在其他目录时，可用 `--sheet` 指定同一份 2048 × 1152 PNG。

## 重新渲染肖像动画和全身环绕

视频脚本通过 Chrome 逐帧读取 `WhiteDragon.html` 中的动作，叠加星空和水面，用 FFmpeg 的 `libx264` 编码。生成预览页后，在装有 Node.js、Chrome 和 FFmpeg 的环境中运行以下命令。

```powershell
npm install --no-save --no-package-lock playwright
node legacy/model/movies.cjs
```

若 Chrome 和 Node.js 位于 Windows，FFmpeg 位于 WSL，将第二条命令换成 `node legacy/model/movies.cjs --wsl`。两段视频写入 `work/rebuild/renders/`，文件名为 `idle.mp4` 和 `turntable.mp4`。

## 重建观星台造型

运行[观星台生成脚本](observatory/make.py)，从 `work/rebuild/WhiteDragon.blend` 生成独立工程 `work/rebuild/WhiteDragon-Observatory.blend`。

[头部脚本](observatory/head.py)控制脸型、五官、发束和龙角，[站姿脚本](observatory/stance.py)控制重心、脚步和手臂长度，[全身绑定脚本](observatory/balance.py)控制脚底支点、腿部关节和裙摆权重，[衣袖裁片](observatory/wardrobe.py)控制袖口和垂褶。

[动作脚本](observatory/pose.py)控制肩肘、手指和袖摆的运动，[表情脚本](observatory/attention.py)控制视线、头部和面部动作，[星光脚本](observatory/starlight.py)控制星体在掌心上方的生成、旋转和飘散。

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P legacy/observatory/make.py
```

要核对尺寸，可用[姿势测量脚本](observatory/measure_poses.py)计算指定帧的头部、手臂和手指位置，用[网格测量脚本](observatory/measure_meshes.py)查看工程中服装和身体部位的边界与截面。位置和尺寸均以毫米为单位。

```powershell
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P legacy/observatory/measure_poses.py
& $blender --factory-startup -b --disable-autoexec work/rebuild/WhiteDragon-Observatory.blend `
  --python-exit-code 1 -P legacy/observatory/measure_meshes.py
```

## 重建迈步探身动作

[迈步和探身动作](observatory/footwork.py)沿用观星台工程里的手指和衣袖绑定，[表情与镜头](observatory/approach.py)单独控制视线、眨眼和取景。

先重建观星台。脚本从重建工程的第 82 帧取站姿，从第 82 至 180 帧采样抬手动作，另存到 `work/rebuild/WhiteDragon-Approach.blend`。

```powershell
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P legacy/observatory/approach.py
```

起步和收步的节奏参考俄亥俄州立大学 ACCAD [Open Motion Project 的 Female 1 Walking](https://accad.osu.edu/research/motion-lab/mocap-system-and-data)（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）。

## 重建初雪

从源码调整《初雪》时，三张动作表的 `frame` 都对应 Blender 的第 1 至 600 帧，每帧一行。修改后按下文的步骤重新生成动画工程。

- [头部与表情](first-snow/poses/expression.csv)记录上身和头部转角、两侧耳尖、视线、眼睑、眉毛与口型。视线和表情使用百分数，转角使用度。
- [肩膀与手臂](first-snow/poses/arm.csv)记录两侧肩膀、左腕位置、肘部弯曲方向、手臂和手腕的转角。调节 `upperRoll` 可以让上臂沿自身轴线转动，保持肘部和手腕的位置。腕部坐标采用角色局部坐标系，Y 轴向上，每单位为 0.36 毫米。肘部位置根据腕部目标和上下臂长度计算。
- [左手五指](first-snow/poses/fingers.csv)记录各指根部和中间关节的弯曲角度、指间张开幅度及拇指对掌角度。末节随中间关节弯曲。头发、衣袖和挂饰的跟随动作由[动作脚本](first-snow/performance.py)计算，一同写入骨骼关键帧。

[《初雪》生成脚本](first-snow/make.py)读取 `work/rebuild/WhiteDragon.blend`，把动画工程写入 `work/rebuild/WhiteDragon-Snow.blend`。混音随工程打包，同时保存在 `work/rebuild/first-snow/first-snow.wav`。

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender --factory-startup -b --disable-autoexec --python-exit-code 1 -P legacy/first-snow/make.py
& $blender --factory-startup -b --disable-autoexec work/rebuild/WhiteDragon-Snow.blend `
  --python-exit-code 1 -P tools/cycles_render.py
wsl.exe --exec ffmpeg -y -xerror -framerate 60 -start_number 1 -i work/rebuild/first-snow/frames/f%04d.png `
  -i work/rebuild/first-snow/first-snow.wav -t 10 `
  -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_trc=bt709" `
  -c:v libx264 -preset slow -crf 15 -g 120 -colorspace bt709 -color_primaries bt709 -color_trc bt709 `
  -c:a aac -b:a 256k -movflags +faststart work/rebuild/first-snow/first-snow.mp4
```

可单独运行 `python legacy/first-snow/soundtrack.py` 生成原始混音。FFmpeg 安装在 Windows 的 PATH 中时，去掉 `wsl.exe --exec`。
