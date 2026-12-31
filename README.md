# Pygame-3D-Sandbox-without-opengl

一个使用 Pygame 制作的 3D 沙盒，**不使用 OpenGL**：基于 numpy + numba 的软件渲染器完成了 z-buffer、纹理贴图和齐次空间裁剪。

3D 世界中有一块屏幕，实时运行嵌入的 2D 沙盒 **IDU-2d**（[insjhx/IDU-2d](https://github.com/insjhx/IDU-2d)）。

![3D 沙盒与嵌入的 2D 屏幕](演示.png)

嵌入到 3D 世界屏幕中的 IDU-2d 2D 沙盒：

![IDU-2d 2D 沙盒](IDU_2d_demo.png)

## 特性

- [x] 软件渲染的 3D 方块世界，不依赖 OpenGL
- [x] z-buffer 深度测试、纹理贴图、齐次空间裁剪
- [x] 窗口大小可调整
- [x] 基本的合成、背包、熔炉等沙盒功能
- [x] 3D 世界中的 2D 屏幕，嵌入 IDU-2d 的 2D 沙盒
- [x] numpy + numba 加速计算

## 运行环境

- Python 3.10 及以上
- `pygame-ce`（不是经典 `pygame`）
- `numpy`、`numba`、`Pillow`

仓库已在 Python 3.13 + pygame-ce 2.5.9 + numpy 2.5.2 + numba 0.68.1 + Pillow 13.0.0 下测试。

### 安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

注意：IDU-2d 使用了 `pygame.FRect` 等 pygame-ce 特性，请使用 `pygame-ce` 而不是经典 `pygame`。如果环境中两者同时存在，建议在干净虚拟环境中安装。

首次启动会生成世界并编译 numba 函数，期间会显示“代码正在编译中”的启动画面；编译完成后进入主循环。请从仓库根目录运行，因为 `data/`、`textures/` 等素材使用相对路径。

### 远程桌面 / PRoot 兼容

在 Android PRoot 远程桌面中，鼠标输入可能以绝对坐标注入 X11；SDL 自动开启的相对鼠标模式会把绝对坐标误当成巨大的相对位移，表现为隐藏光标后视角突然跳转、拖动时旋转异常。

程序检测到 `platform.release()` 包含 `PRoot` 时，会自动改用“隐藏光标 + 绝对指针输入 + 边缘持续转向”的鼠标捕获方式。指针停在窗口边缘时视角会以固定速度继续转动，把鼠标移回窗口内部即可停止；这样不需要依赖客户端同步指针回中。其他设备仍然使用原来的 SDL 相对鼠标模式，行为不变。

同样在 PRoot 环境下，由于软键盘通常无法持续按住按键，移动键 `W`、`A`、`S`、`D` 会改为“点按切换、再点按停止”，`Space` 为单次跳跃，`C` 用于切换望远镜。普通设备仍然保持按住键的原有行为。

需要强制切换时，可设置环境变量：

- `INS_MOUSE_ABSOLUTE=1`：强制使用绝对指针回退模式。
- `INS_MOUSE_ABSOLUTE=0`：强制使用原来的相对鼠标模式。
- `INS_KEY_TOGGLE=1`：强制使用点按切换移动模式。
- `INS_KEY_TOGGLE=0`：强制使用普通按住键模式。

## 操作

### 3D 沙盒

| 操作 | 按键 |
| --- | --- |
| 移动 | `W` / `A` / `S` / `D` |
| 跳跃 / 潜行 / 疾跑 | `Space` / `LShift` / `R` |
| 飞行开关 | `Tab` |
| 望远镜 | `C` |
| 准星方向 | 移动鼠标 |
| 破坏方块 | 鼠标左键 |
| 放置方块 | 鼠标右键，或按住 `Ctrl` + 鼠标左键 |
| 切换快捷栏 | 滚轮或 `1`~`9` |
| 打开 / 关闭背包 | `E` |
| 释放鼠标 | `Esc` |

鼠标不在捕获状态时，点击窗口可重新捕获。物品栏、背包、合成等操作使用鼠标。

### 嵌入的 2D 沙盒

2D 屏幕中运行的是 IDU-2d 24H4 版本的嵌入版，操作沿用 IDU-2d：

操作前先把 3D 准星对准 2D 屏幕；2D 画面里的鼠标位置也由准星命中位置换算，挖掘和放置方块都使用这个位置。

- 2D 人物初始在地图最左侧，左侧是地图边界；一开始按 `A` 不会移动，按 `D` 向右走即可
- `A` / `D` 移动，`W` 跳跃，`Z` 下蹲
- `R` 疾跑 / 蓄力大跳
- `E` 打开背包，`Q` 扔出物品
- 数字键或滚轮选择物品
- 鼠标瞄准，左键挖掘，右键放置
- 背包内：鼠标取放物品，`S` 切换选择模式，`A` 平均分配，`D` 整理，`F` 填充选择框
- 普通设备上 2D 和 3D 键盘事件仍然共用；PRoot 回退模式下会自动按准星所在画面切换键盘焦点

PRoot 回退模式下的 2D 操作：

- 准星在 2D 屏幕上时，键盘只送给 2D 人物，3D 人物停下；准星离开屏幕后键盘自动回到 3D
- 由于软键盘通常只能点按，`A` / `D` 改为点按切换左右移动，`W` 点按跳一次，`Z` / `R` 点按切换下蹲 / 疾跑
- `E`、`Q`、数字键仍是一次性按键；鼠标滚轮也只作用于当前聚焦的那一边

2D 画面渲染在 3D 世界中的一块屏幕模型上；屏幕位置由 `window.py` 中的 `model_old` 决定。

## 与 IDU-2d 的关系

2D 部分来自 [insjhx/IDU-2d](https://github.com/insjhx/IDU-2d) 的 `IDU_24H4.py` 及其依赖文件（commit `9d9faa2`），许可证为 AGPL-3.0。

为了让它能作为“3D 世界中的一块屏幕”运行，`IDU_2d/` 内做了最小适配：

- 不再自己创建窗口和主循环，改为暴露 `screen`（Surface）和 `next(events, mouse_pos)`
- 鼠标事件的位置会从 3D 准星在 2D 屏幕上的命中位置映射到 2D 坐标
- 2D 界面里的鼠标坐标（包括对话按钮）也改用该映射位置，而不是窗口的全局鼠标位置
- 在 PRoot 软键盘回退模式下，根据 3D 准星是否命中 2D 屏幕切换键盘焦点，并将 2D 移动键适配为点按切换
- 包内相对导入、图片和字体路径解析
- 文字字体增加仓库自带字体的兜底，避免系统缺少相应字体时显示异常

原始 2D 项目的标识和许可证见 [IDU_2d/NOTICE.md](IDU_2d/NOTICE.md) 与 [IDU_2d/LICENSE](IDU_2d/LICENSE)。

## 项目结构

```text
.
├── main.py              # 3D 主循环、启动画面
├── window.py            # 3D 场景、事件和渲染
├── world.py / player.py / inventory.py / ...
├── render/              # 软件渲染器
├── data/                # 3D 模型、缩略图、字体和 UI 图片
├── textures/            # 3D 方块纹理
├── IDU_2d/              # 嵌入的 IDU-2d 2D 沙盒
├── requirements.txt
├── LICENSE              # AGPL-3.0
├── IDU_2d_demo.png      # 2D 沙盒截图
└── 演示.png             # 3D 沙盒与 2D 屏幕截图
```

2024 年发布的旧版纯 3D 项目仍保留在 `legacy-2024` 分支和 `legacy-2024-start` 标签中。

原作存档： [（v0.5）在 3D程序 里玩 2D！](https://github.com/InverseSkyTeam/ins-creations-archive/tree/main/29968040/python-54083744)

## 许可证

本项目整体采用 [GNU AGPL-3.0](LICENSE) 许可证；`IDU_2d/` 内的 2D 沙盒同样为 AGPL-3.0，见 [IDU_2d/LICENSE](IDU_2d/LICENSE)。
