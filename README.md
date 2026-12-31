# Pygame-3D-Sandbox-without-opengl

一个使用 Pygame 制作的 3D 沙盒，**不使用 OpenGL**：基于 numpy + numba 的软件渲染器完成了 z-buffer、纹理贴图和齐次空间裁剪。

3D 世界中有一块屏幕，实时运行嵌入的 2D 沙盒 **IDU-2d**（[insjhx/IDU-2d](https://github.com/insjhx/IDU-2d)）。

![3D 沙盒演示](演示.png)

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

### 安卓输入法说明

游戏读取的是原始按键事件。如果安卓输入法处于中文拼音、组合输入或其他文本输入状态，字母可能停留在输入法候选框里，游戏收不到；数字键因为是一次性触发，所以仍然正常。

建议：

1. 玩游戏时把安卓键盘切到英文（例如 Gboard 英文键盘）。
2. 需要输入中文时，使用容器内的 fcitx（按 `Ctrl+空格` 切换），不要直接在远程画面里使用安卓中文输入法组合输入。
3. 如果切到英文后字母仍不生效，在小小容器的 AVNC 设置中关闭“通过剪切板发送字符串”（位置：`控制 → 显示设置 → AVNC 设置 → 服务器`），然后重新连接。这个选项会把输入法提交的文字通过剪贴板粘贴到远程，游戏不会响应。
4. AVNC 虚拟按键里的 `Shift` / `Ctrl` 可以锁定，适合潜行和 `Ctrl` + 鼠标左键放置方块。
5. 也可以使用 AVNC 自带文本框发送 ASCII 按键：左缘滑出工具栏 → 打开虚拟按键 → 在按键页向左滑进入文本框 → 输入字母后回车。文本框中可表示的 ASCII 字符会按普通按键事件发送，配合本项目的点按切换即可操作。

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

- `A` / `D` 移动，`W` 跳跃，`Z` 下蹲
- `R` 疾跑 / 蓄力大跳
- `E` 打开背包，`Q` 扔出物品
- 数字键或滚轮选择物品
- 鼠标瞄准，左键挖掘，右键放置
- 2D 游戏和 3D 世界的键盘事件目前共用同一套按键；2D 画面内的详细操作以 IDU-2d 的说明为准

2D 画面渲染在 3D 世界中的一块屏幕模型上；屏幕位置由 `window.py` 中的 `model_old` 决定。

## 与 IDU-2d 的关系

2D 部分来自 [insjhx/IDU-2d](https://github.com/insjhx/IDU-2d) 的 `IDU_24H4.py` 及其依赖文件（commit `9d9faa2`），许可证为 AGPL-3.0。

为了让它能作为“3D 世界中的一块屏幕”运行，`IDU_2d/` 内做了最小适配：

- 不再自己创建窗口和主循环，改为暴露 `screen`（Surface）和 `next(events, mouse_pos)`
- 鼠标事件的位置会从 3D 准星在 2D 屏幕上的命中位置映射到 2D 坐标
- 2D 界面里的鼠标坐标（包括对话按钮）也改用该映射位置，而不是窗口的全局鼠标位置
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
└── 演示.png
```

2024 年发布的旧版纯 3D 项目仍保留在 `legacy-2024` 分支和 `legacy-2024-start` 标签中。

## 许可证

本项目整体采用 [GNU AGPL-3.0](LICENSE) 许可证；`IDU_2d/` 内的 2D 沙盒同样为 AGPL-3.0，见 [IDU_2d/LICENSE](IDU_2d/LICENSE)。
