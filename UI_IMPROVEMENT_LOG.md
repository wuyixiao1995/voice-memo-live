# UI 改进记录 — voice-memo-live v5

> 日期: 2026-07-16 | 基于 v4 (SenseVoice GGUF) 的 UI 重构

---

## 改进概览

| # | 改进项 | 状态 | 说明 |
|---|--------|------|------|
| 1 | 布局重构：最新文本居中 + 历史上方 | ✅ 完成 | LiveDisplay 组件 + 历史滚动区上移 |
| 2 | 麦克风 Logo | ✅ 完成 | QPainter 自定义绘制麦克风图标 |
| 3 | 一键清空（无确认） | ✅ 完成 | 去掉 QMessageBox，直接清空 |
| 4 | 窗口置顶开关 | ✅ 完成 | 📌 按钮切换 WindowStaysOnTopHint |

---

## 一、布局重构：最新文本居中 + 历史上方

### 问题
v4 布局中，所有识别结果以卡片形式从下往上堆叠，最新的在最下面。用户希望最新的一句话居中突出显示，而历史记录放在上面。

### 方案
新增 `LiveDisplay` 组件，将布局改为：

```
┌──────────────────────────────────┐
│ 📌 [🎤] 实时转写  [● 监听中]    │  ← 顶栏
├──────────────────────────────────┤
│ ┌─ 历史记录（可滚动）──────────┐ │
│ │ #1 之前说的第一句话  10:30:00│ │  ← 历史区 (QStackedWidget)
│ │ #2 之前说的第二句话  10:31:00│ │     stretch=1 填充剩余空间
│ │ #3 ...                      │ │
│ └──────────────────────────────┘ │
├──────────────────────────────────┤
│         刚刚说的...              │
│    "最新识别的文字内容"          │  ← LiveDisplay (90-150px, 居中)
│                                  │
├──────────────────────────────────┤
│ 共 N 条记录  单击复制·双击编辑  │  ← 底栏
└──────────────────────────────────┘
```

### 交互逻辑
- **首次说话**: 直接显示在 LiveDisplay
- **5秒内连续说话**: 追加到 LiveDisplay 文本
- **停顿 > 5秒再说话**: 当前 LiveDisplay 文本归档为历史卡片（上方），新文本显示在 LiveDisplay
- **无历史时**: LiveDisplay 仍可见，历史区显示空状态引导

### 代码变更
- 新增 `LiveDisplay(QFrame)` 类（~75行）：居中展示最新文本，支持淡入动画和追加
- `_setup_ui()`: 布局重构，`_history_stack`(stretch=1) + `live_display`(固定高度)
- `_build_history_area()`: 使用 `QStackedWidget` 切换空状态/卡片区
- `_on_result()`: 重写逻辑 — 5秒内追加LiveDisplay，否则归档→新建

---

## 二、麦克风 Logo

### 问题
v4 使用 Unicode 字符 `◈` 作为图标，不够直观和专业。

### 方案
使用 `QPainter` 自定义绘制麦克风图标，包含三个部分：

```
  ╭────╮     ← 胶囊体 (rounded rect, 浅色填充)
  │    │
  ╰────╯
   ╲  ╱      ← 握柄 (梯形, 实心填充)
    ╲╱
   ╰──╯      ← 底座 (弧线)
```

### 代码变更
- 新增 `MicrophoneIcon(QWidget)` 类（~58行）：`paintEvent` 中用 `QPainterPath` 绘制
- QtGui 导入新增: `QPainter, QPen, QPainterPath, QRectF`
- `_build_topbar()`: 用 `MicrophoneIcon(size=18)` 替换原来的 `QLabel("◈")`

---

## 三、一键清空（无确认弹窗）

### 问题
v4 点击清空或 Ctrl+L 会弹出确认对话框，用户觉得多余。

### 方案
- 清空按钮直接连接 `_clear()`
- Ctrl+L 快捷键直接连接 `_clear()`
- `_confirm_clear()` 保留为空壳方法（兼容性），内部直接调用 `_clear()`
- `_clear()` 同时重置 `LiveDisplay` 和 `_live_text`

### 代码变更
- `_build_topbar()`: `self._clear_btn.clicked.connect(self._clear)`
- `_setup_shortcuts()`: `sc_clear.activated.connect(self._clear)`
- `EmptyState` 提示文字: "Ctrl+L = 直接清空"

---

## 四、窗口置顶开关

### 问题
用户希望窗口可以"钉"在所有窗口最前面，不被其他窗口覆盖。需要一个开关来控制。

### 方案
在顶栏最左侧添加 📌 按钮（QPushButton, checkable），点击切换 `WindowStaysOnTopHint`：

- **未激活**: 灰色图标，透明背景
- **悬停**: 亮色文字，深色背景
- **已激活**: 蓝色背景，深色文字（视觉反馈明确）

```python
def _toggle_pin(self):
    if self._pinned:
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
    else:
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowStaysOnTopHint)
    self.show()  # 必须 show() 才能让 WindowFlags 生效
```

### 代码变更
- `MainWindow.__init__()`: 新增 `self._pinned = False`
- `_build_topbar()`: 新增 📌 按钮（28x28, checkable）
- 新增 `_toggle_pin()` 方法

---

## 文件变更清单

| 文件 | 变更类型 | 说明 |
|------|---------|------|
| `mic_gui.py` | 修改 | 主要变更文件 |
| `UI_IMPROVEMENT_LOG.md` | 新增 | 本文件 |

### mic_gui.py 具体变更

| 区域 | 行号范围 | 变更内容 |
|------|---------|---------|
| 导入区 | 20-34 | 新增 `QStackedWidget`, `QPainter`, `QPen`, `QPainterPath`, `QRectF` |
| MicrophoneIcon | 624-681 | **新增** — 自定义麦克风图标组件 |
| LiveDisplay | 687-758 | **新增** — 实时文本居中展示组件 |
| MainWindow.__init__ | 765-777 | 新增 `_pinned`, `_live_text` 属性 |
| _setup_ui | 780-819 | 布局重构：历史上方 + LiveDisplay 居中 |
| _build_topbar | 821-942 | 新增 📌 按钮、麦克风图标、清空直连 |
| _build_history_area | 944-1004 | 重命名+改用 QStackedWidget |
| _setup_shortcuts | 1053-1060 | Ctrl+L → `_clear`（无确认） |
| _on_result | 1172-1206 | 重写：LiveDisplay + 归档逻辑 |
| _delete_card | 1210-1225 | 引用 `_history_stack` 替换 `scroll` |
| _scroll_history_to_bottom | 1235-1239 | 新增，替换旧的 `_scroll_to_bottom` |
| _confirm_clear | 1298-1301 | 简化为直接调用 `_clear()` |
| _toggle_pin | 1303-1314 | **新增** — 窗口置顶切换 |
| _clear | 1316-1334 | 新增 LiveDisplay 重置 |
| EmptyState | 595-598 | 提示文字更新 |

---

## 验证

- [x] Python 语法编译通过
- [x] 无重复方法定义
- [x] 所有 `self.scroll` 引用已替换
- [x] 所有 `self.empty_state` 引用使用 `_history_stack`
- [x] 导入完整性检查（QStackedWidget, QPainter 系列）
- [ ] 运行时测试（需要麦克风 + SenseVoice 模型环境）

---

## 运行

```bash
cd D:\my_file\项目库\voice-memo-live
python mic_gui.py
# 或双击 run.bat
```
