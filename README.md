# 多模型参考图生成脚本

这是一个本地可运行的小工具，支持：

- 粘贴一个 API Key，自动识别 Gemini / ChatGPT / Claude
- 自动列出该 Key 可用模型，并在旁边显示预估成本
- 拖拽上传多张参考图
- 输入 prompt
- 一次生成 N 张图片（默认 10，最大 20）
- 每张图独立重试（每张最多 3 次尝试），单张失败不再拖垮整批
- 对无效 Key、未知模型、参数错误立即失败，不再空耗重试
- 生成过程**流式刷新**进度与已保存图片，不再干等全部完成
- 自动保存到你指定目录
- 自动记住上次使用的模型、画幅比例、输出尺寸、生成张数和保存目录
- 自动保留最近 10 条 prompt 历史（**仅在生成成功后写入**，失败不污染历史）
- 生成记录自动写入 CSV
- 一键删除当前保存目录中的已生成图片
- Gemini 支持实时 / Batch 两种模式；ChatGPT 走实时生成

## 文件结构

```
gemini_image_tool/
├── app.py         # 入口：python app.py
├── ui.py          # Gradio 界面 + 事件处理
├── gemini_api.py  # Gemini API 封装（含重试）+ 图片保存/删除
├── openai_image.py
├── claude_api.py
├── providers.py   # Key 识别、模型列表、按厂商出图
├── pricing.py     # 公开标价估算
├── state.py       # app_state.json 原子写入 + CSV 记录
├── studio.css     # 页面样式
├── test_helpers.py
├── requirements.txt
├── .env.example
└── README.md
```

## 1) 安装依赖

需要 Python 3.10 或更高版本。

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

启动后在浏览器打开 Gradio 页面，粘贴 API Key。工具会按 Key 前缀识别厂商；识别成功后自动列出模型，并显示每张图的预估成本。然后输入 prompt，拖拽参考图，点击“生成”。

你可以在页面中设置：

- `生成张数`：默认 10
- `画幅比例`：支持 `1:1` / `2:3` / `3:2` / `3:4` / `4:3` / `4:5` / `5:4` / `9:16` / `16:9` / `21:9` / `1:4` / `4:1` / `1:8` / `8:1`（或使用模型默认）
- `输出尺寸`：`1K` / `2K` / `4K`（或使用模型默认）
- `保存目录`：默认 `./generated_images`
- `并发生成模式`：默认开启
- `并发数`：默认 4（越高越快，也更容易触发接口限流，最大 10）
- 每张图最多重试 2 次（共最多 3 次请求），若仍失败会在最终消息里列出错误原因
- `Prompt 历史（最近 10 条）`：可多选历史 prompt，点击按钮回填到输入框
- `追加模式`：勾选后会将历史 prompt 追加到当前输入内容后面（自动跳过已存在内容，去重时忽略大小写与多余空白）；不勾选则替换当前内容
- `常用图像模型`：可快速填入当前常用模型名
- `查询可用模型`：可实时查询当前 key 可用模型
- `删除所有生成图片`：删除当前 `保存目录` 下 `gemini_*.png`
- `实时生成`：流式返回结果（图片一张一张出现，下方消息实时更新"已完成 X/N"）
- `Batch生成`：仅 Gemini 可用，走 Batch API（通常更省成本，但需要排队/轮询）；任务创建成功后会把 `batches/<id>` 写入本地历史，轮询过程中页面会**实时显示当前状态**而不是干等
- `历史 Batch 任务`：下拉查看最近 50 条已记录的任务（时间 + 完整任务名），`将所选填入补拉框` 可一键填到补拉输入框；`刷新 Batch 历史` 从磁盘重新加载
- `按任务ID补拉结果`：当 Batch 超时或你稍后再取结果时，可输入 `batches/<id>` 拉取并保存；补拉成功时也会把该 ID 记入历史

图片会按时间戳自动命名并保存，例如：

`gemini_20260313_153045_123_01.png`

记录会写到项目目录下：

`generation_records.csv`

其中包含 `request_elapsed_sec` 字段（本次请求耗时，单位秒），以及 `aspect_ratio`、`image_size`。

模型偏好、Prompt 历史与 **Batch 任务 ID 历史**会写到项目目录下：

`app_state.json`（其中 `batch_job_history` 为列表，每项含 `created_at` 与 `name`）

## 3) API Key 在哪里填

- 方式 A：页面顶部的 `API Key` 输入框（推荐最直接）
- 方式 B：先在终端设置环境变量，页面会自动带入
- 方式 C：在项目目录放一个 `.env` 文件

支持的环境变量：`GEMINI_API_KEY`、`GOOGLE_API_KEY`、`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`。

```bash
export GEMINI_API_KEY="你的key"
python app.py
```

Key 识别规则：

- Gemini：`AIza...` 或 `AQ.`
- ChatGPT / OpenAI：`sk-...`、`sk-proj-...`
- Claude：`sk-ant-...`

Claude 目前可以识别 Key 并列出模型，但不能直接生成照片或插画。出图请用 Gemini 或 ChatGPT。

## 4) 模型说明

Gemini 默认模型是：

`gemini-3.1-flash-image`

ChatGPT 默认模型是：

`gpt-image-2.6-flare`

如果你的账号地区或权限不支持该模型，可在界面里直接改模型名重试。

成本显示是公开标价估算，方便比较模型，不等于最终账单。

## 隐私

API Key 只在本机使用，不会写进代码仓库。下面这些文件只留在本地，已被 `.gitignore` 排除：

- `.env`
- `app_state.json`（含 Prompt 历史）
- `generation_records.csv`
- `generated_images/`

关于画幅和尺寸：

- `aspect_ratio` 控制画幅比例。
- `image_size` 控制 `1K` / `2K` / `4K` 输出档位。
- 精确像素宽高仍由模型侧按档位决定，不是这个页面直接填写的任意宽高。

## 5) Batch 超时后如何补拉

如果 `Batch生成` 因轮询超时没有保存图片，你可以：

1. 在页面中输入 `补拉 Batch 任务名`（支持 `batches/<id>` 或仅 `<id>`）。
2. 点击 `按任务ID补拉结果`。
3. 若任务状态为 `SUCCEEDED`，工具会把结果保存到当前 `保存目录` 并展示到画廊。

若当前状态不是 `SUCCEEDED`（例如 `RUNNING` / `PENDING`），页面会提示当前状态，你可稍后重试。

## 6) 近期优化

- **默认可运行环境**：虚拟环境改为当前 Python 3.13，依赖升级到 Gradio 6 与 google-genai 3.x。
- **默认模型更新**：从已过时的 `gemini-2.0-flash-preview-image-generation` 换成 `gemini-3.1-flash-image`，并自动去掉 `models/` 前缀。
- **输出尺寸**：新增 `1K` / `2K` / `4K` 选项，并补齐当前模型支持的画幅比例。
- **更聪明的重试**：鉴权失败、模型不存在、参数错误会立刻返回；限流和临时网络错误才退避重试。
- **参考图失败可见**：读不到的参考图会提示，而不是静默跳过。
- **CSV 记录修复**：旧记录缺 `aspect_ratio` 表头的问题会在下次写入时自动对齐。
- **记住更多上次设置**：保存目录、生成张数、输出尺寸会在下次启动时回填。
