# 白龙娘的许可范围与署名

本项目由 [Immortal_X（X-Immortal）](https://github.com/X-Immortal) 基于 ZipZipPipe 的 GPT 白龙娘形象制作。以下许可仅覆盖项目贡献者有权授权的内容。

## 程序代码

[MIT 许可证](LICENSE)适用于 `film/`、`legacy/`、`rendering/` 和 `tools/` 中的原创程序实现，包括 Python 脚本、着色器、网页模板、样式和 JavaScript。分发代码或其实质性部分时，保留 [LICENSE](LICENSE) 中的版权和许可声明。

例如，可以把网格插值算法用于商业游戏。若同时复用白龙娘的造型或动作，还需遵守相应的美术资产许可和原作者的使用条件。

## 原创美术资产

下列内容采用[知识共享署名—非商业性使用—相同方式共享 4.0 国际许可协议](LICENSE-ASSETS)（[CC BY-NC-SA 4.0 中文说明](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)）。

- [Blender 工程](blender/)中的原创三维建模、服装、材质、绑定、动作、布景、灯光和镜头设计。
- [动作表](legacy/first-snow/poses/)及生成脚本中体现上述造型、表情和动作的原创创作内容。
- [展示图](renders/)中的原创静帧和 WebP 动画。

导出为 GLB 或将模型嵌入网页、桌宠时，所用美术资产仍适用上述条件。分享时请保留作者、来源、许可链接和已有的修改说明，并注明自己的改动。公开分享改编作品时，对自己贡献的改编部分使用同一许可、具有相同许可要素的后续版本或兼容许可。

### 署名示例

发布换装模型时，可以在作品介绍或随附说明中写明下列信息，并按实际情况替换改动内容。

> 角色原设由 [ZipZipPipe](https://space.bilibili.com/4168597) 绘制，见 [GPT 三视图](https://www.bilibili.com/opus/1238613841710940181)。
>
> 三维模型与绑定来自 [Immortal_X 的白龙娘项目](https://github.com/X-Immortal/white-dragon)。
>
> 本次改动为重新设计袖口和裙摆。三维模型的原创部分和本次改编按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 共享。

## 原设与其他素材

- **角色原设与原画**由 ZipZipPipe 创作。使用时请保留作者署名，遵循原作者的非商业使用和二次创作说明，见[《AI娘化》](https://www.pixiv.net/artworks/148186519)和[《“亿万”身家的她们》](https://www.bilibili.com/video/BV1bARXBYEZz/)。本项目的 CC 许可不覆盖原设和原画。[离线预览脚本](legacy/model/preview.py)会将外部三视图嵌入生成的网页，分发该网页时需另行核对原图的再分发许可。
- **迈步探身**的起步与收步节奏参考 [ACCAD / The Ohio State University 的 Open Motion Project「Female 1 Walking」](https://accad.osu.edu/research/motion-lab/mocap-system-and-data)。原始动捕数据采用 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，项目按角色比例和镜头节奏重新编排了动作。
- **音频与字幕**不随程序或美术资产一并授权。分发含内嵌混音的《初雪》工程，或复用《第一束光》的配音、配乐和[对白字幕](renders/subtitles/first-light.srt)时，请另行核对相应授权。
- **字体与软件依赖**遵循各自的许可。渲染时使用的系统字体和外部依赖由使用者自行安装。
