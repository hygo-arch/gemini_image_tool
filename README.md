# Gemini 参考图生成脚本

这是一个本地可运行的小工具，支持：

- 拖拽上传多张参考图
- 输入 prompt
- 一次生成 N 张图片（默认 10，最大 20）
- 每张图独立重试（每张最多 3 次尝试），单张失败不再拖垮整批
- 生成过程**流式刷新**进度与已保存图片，不再干等全部完成
- 自动保存到你指定目录
- 自动记住你上次使用的模型与画幅比例（下次启动自动回填）
- 自动保留最近 10 条 prompt 历史（**仅在生成成功后写入**，失败不污染历史）
- 生成记录自动写入 CSV
- 一键删除当前保存目录中的已生成图片
- 调用 Gemini API 生成图片（支持实时 / Batch 两种模式）

## 文件结构

```
gemini_image_tool/
├── app.py         # 入口：python app.py
├── ui.py          # Gradio 界面 + 事件处理
├── gemini_api.py  # Gemini API 封装（含重试）+ 图片保存/删除
├── state.py       # app_state.json 原子写入 + CSV 记录
├── requirements.txt
└── README.md
```

## 1) 安装依赖

```bash
cd "gemini_image_tool"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) 启动

```bash
python app.py
```

启动后在浏览器打开 Gradio 页面，输入 API Key、模型名和 prompt，拖拽参考图后点击“生成”。

你可以在页面中设置：

- `生成张数`：默认 10
- `分辨率（画幅比例）`：支持 `1:1` / `2:3` / `3:2` / `3:4` / `4:3` / `9:16` / `16:9` / `21:9`（或使用模型默认）
- `保存目录`：默认 `./generated_images`
- `并发生成模式`：默认开启
- `并发数`：默认 4（越高越快，也更容易触发接口限流，最大 10）
- 每张图最多重试 2 次（共最多 3 次请求），若仍失败会在最终消息里列出错误原因
- `Prompt 历史（最近 10 条）`：可多选历史 prompt，点击按钮回填到输入框
- `追加模式`：勾选后会将历史 prompt 追加到当前输入内容后面（自动跳过已存在内容，去重时忽略大小写与多余空白）；不勾选则替换当前内容
- `查询可用模型`：可实时查询当前 key 可用模型
- `删除所有生成图片`：删除当前 `保存目录` 下 `gemini_*.png`
- `实时生成`：流式返回结果（图片一张一张出现，下方消息实时更新"已完成 X/N"）
- `Batch生成`：走 Batch API（通常更省成本，但需要排队/轮询）；任务创建成功后会把 `batches/<id>` 写入本地历史，轮询过程中页面会**实时显示当前状态**而不是干等
- `历史 Batch 任务`：下拉查看最近 50 条已记录的任务（时间 + 完整任务名），`将所选填入补拉框` 可一键填到补拉输入框；`刷新 Batch 历史` 从磁盘重新加载
- `按任务ID补拉结果`：当 Batch 超时或你稍后再取结果时，可输入 `batches/<id>` 拉取并保存；补拉成功时也会把该 ID 记入历史

图片会按时间戳自动命名并保存，例如：

`gemini_20260313_153045_01.png`

记录会写到项目目录下：

`generation_records.csv`

其中包含 `request_elapsed_sec` 字段（本次请求耗时，单位秒）。

模型偏好、Prompt 历史与 **Batch 任务 ID 历史**会写到项目目录下：

`app_state.json`（其中 `batch_job_history` 为列表，每项含 `created_at` 与 `name`）

## 3) API Key 在哪里填

- 方式 A：页面顶部的 `Gemini API Key` 输入框（推荐最直接）
- 方式 B：先在终端设置环境变量，页面会自动带入

## 4) 模型说明

默认模型是：

`gemini-2.0-flash-preview-image-generation`

如果你的账号地区或权限不支持该模型，可在界面里直接改模型名重试。

关于“分辨率”：

- 在当前 `generateContent` 图像生成接口中，可稳定设置的是 `aspect_ratio`（画幅比例）。
- 精确像素宽高（例如固定 `1024x1024`）通常由模型侧决定，不是这个页面直接设置的参数。

## 5) Batch 超时后如何补拉

如果 `Batch生成` 因轮询超时没有保存图片，你可以：

1. 在页面中输入 `补拉 Batch 任务名`（支持 `batches/<id>` 或仅 `<id>`）。
2. 点击 `按任务ID补拉结果`。
3. 若任务状态为 `SUCCEEDED`，工具会把结果保存到当前 `保存目录` 并展示到画廊。

若当前状态不是 `SUCCEEDED`（例如 `RUNNING` / `PENDING`），页面会提示当前状态，你可稍后重试。

```bash
export GEMINI_API_KEY="你的key"
python app.py
```

## 6) 近期优化

- **拆分模块**：原来的单文件 `app.py` 拆成 `app.py` / `ui.py` / `gemini_api.py` / `state.py`，便于维护。
- **每张图独立重试**：`gemini_api.generate_one` 内置重试与退避，单张失败不会炸掉整个并发批次。
- **错误收集而非静默跳过**：串行模式不再「第一次没返回图就 break」，每张独立尝试并在最终消息里汇总失败原因。
- **流式结果**：实时生成是 Gradio 生成器函数（`yield`），图片一张一张出现，进度条实时刷新；Batch 模式轮询状态时页面也会定期刷新当前状态。
- **原子 state 写入**：`app_state.json` 通过临时文件 + `os.replace` 写入，并用进程内锁串行化，避免并发写冲突。
- **共享 client**：单次调用内所有请求共享同一个 `genai.Client`，少创建 N 个连接对象。
- **Prompt 历史只在成功后写入**：不会被无图返回/参数错误污染。
- **现代化 Gradio API**：所有 `gr.Xxx.update(...)` 改用 `gr.update(...)`，未来升级到 Gradio 4.x/5.x 无需大改。
