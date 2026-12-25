# LangChain 智能体 5 天实训 · 学生代码包

5 天每天一个可运行项目，逐日迭代同一个「智安居智能家居售后客服」。
本包**不含**虚拟环境和 API Key，需要你按下面的步骤在自己的电脑上装一次环境。

## 目录结构

```
code/
├── common.py              # 公共模块：模型初始化（云端 API / Ollama 双轨）
├── requirements.txt       # 依赖清单（版本已锁定，勿改成 >=）
├── .env.example           # 环境变量模板（复制为 .env 后填自己的 Key）
├── README.md              # 本文件：环境搭建说明
├── day1/chain_qa.py       # V1 链式问答 + 提示词四步迭代
├── day2/rag_kb.py         # V2 RAG 知识库搭建与检索
├── day3/react_agent.py    # V3 ReAct 工具调用 Agent
├── day4/multi_agent.py    # V4 LangGraph 多 Agent 编排
├── day5/
│   ├── fastapi_app.py     # V5 FastAPI 服务化
│   └── README_day5.md     # Day5 单独说明
└── tasks/                 # 5 天学习任务单（学生版 Word 文档，01~05）
```

> **所有命令都要在 `code/` 根目录（本文件夹）下执行**。代码里有路径修正，从其他目录启动可能找不到 `common.py`。

---

## 方案 A · 云端 API（推荐，无需 GPU）

用智谱 GLM 的 OpenAI 兼容接口。你需要先去 [智谱开放平台](https://open.bigmodel.cn/) 注册账号，申请一个自己的 API Key（有新用户免费额度）。**不要向任何人透露你的 Key。**

### 第 1 步：确认 Python 版本

打开 PowerShell（Win + X → 终端），输入：

```powershell
python --version
```

需要 **Python 3.10 ~ 3.12**。如果是 3.13 或提示"不是内部或外部命令"，先去 [python.org](https://www.python.org/downloads/) 下载 3.12 安装，安装时勾选 **Add Python to PATH**。

### 第 2 步：创建虚拟环境

在 `code/` 根目录下执行：

```powershell
python -m venv .venv
```

完成后会出现一个 `.venv` 文件夹（里面是独立的 Python 环境，与系统隔离）。

### 第 3 步：激活虚拟环境

```powershell
.\.venv\Scripts\Activate.ps1
```

激活成功后，命令行最左边会出现 `(.venv)` 字样。

> **如果报错"无法加载文件 Activate.ps1，因为在此系统上禁止运行脚本"**：这是 Windows 默认安全策略，执行一次下面这行（只对当前窗口有效，安全）：
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> ```
> 然后重新执行第 3 步的激活命令。
>
> **如果不想激活**（比如执行策略改不了）：可以跳过激活，后面所有 `python` 都换成 `.\.venv\Scripts\python.exe`，效果完全一样。

### 第 4 步：安装依赖

```powershell
python -m pip install -r requirements.txt
```

下载慢或报 `ReadTimeoutError` 时，加清华源重试：

```powershell
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> 依赖版本已在 `requirements.txt` 中**锁定**（如 `langchain==0.3.25`）。**不要**改成 `>=`，否则会装到 LangChain 1.x，代码里的旧接口会全部报错。

### 第 5 步：生成并填写 `.env`

复制模板：

```powershell
Copy-Item .env.example .env
```

用记事本或 VS Code 打开 `.env`，把这一行：

```
LLM_API_KEY=YOUR_API_KEY_HERE
```

改成你自己的 Key，例如：

```
LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

其余行保持默认即可（已配置为智谱 GLM）。保存。

> `.env` 里默认 `LLM_PROVIDER=cloud`，不用改。注意 **`.env` 千万不要发给别人或传到网上**。

### 第 6 步：验证环境

```powershell
python day1/chain_qa.py
```

看到 8 道测试题都有回答（其中"点外卖""开别人家锁"会被拒答），说明环境搭建成功。

再用一条命令确认版本锁对了：

```powershell
python -c "import langchain; print(langchain.__version__)"
```

应输出 `0.3.25`。

---

## 方案 B · Ollama 本地模型（需 GPU，可选）

跳过方案 A 的第 5 步，改为：

1. 安装 [Ollama](https://ollama.com/)，然后拉取模型：
   ```powershell
   ollama pull qwen:7b
   ollama pull quentinz/bge-large-zh-v1.5:latest
   ```
2. 编辑 `.env`，把第一行改成 `LLM_PROVIDER=ollama`，其余不用动。
3. 同样运行 `python day1/chain_qa.py` 验证。

> `common.py` 已封装双轨切换，业务代码一行都不用改。

---

## 每天怎么运行

在 `code/` 根目录下：

| 天 | 命令 | 说明 |
|---|---|---|
| Day1 | `python day1/chain_qa.py` | 8 题提示词效果 |
| Day2 | `python day2/rag_kb.py` | 自动在 `day2/faq_docs/` 生成样本文档 |
| Day3 | `python day3/react_agent.py` | 打印 Thought/Action/Observation 推理轨迹 |
| Day4 | `python day4/multi_agent.py` | 10 个路由用例 + HITL 演示 |
| Day5 | `python day5/fastapi_app.py` | **启动一个常驻服务**，见下方说明 |

### Day5 特别说明

`python day5/fastapi_app.py` 启动后，屏幕停在 `Application startup complete.` **是正常的**——服务在待命，不会自动退出。此时：

- 浏览器打开 `http://127.0.0.1:8000/docs`，可在线调试 `/` 和 `/chat` 两个接口；
- 或另开一个 PowerShell 窗口运行其他脚本发请求；
- 要停止服务，回到该窗口按 **Ctrl + C**。

---

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `python` 提示不是内部命令 | Python 没装或没加 PATH，重装 3.12 并勾选 Add Python to PATH |
| `Activate.ps1` 禁止运行 | 执行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` 后重试 |
| `No module named 'langchain.schema'` | 装到了 LangChain 1.x；确认用的虚拟环境，删掉 `.venv` 重装锁版本依赖 |
| `cannot import name 'create_react_agent'` | 同上，版本不对 |
| `AttributeError: 'Document' object has no attribute 'content'` | 代码被改回了 `d.content`；正确写法是 `d.page_content` |
| 请求模型报 401 / Key 无效 | `.env` 里的 Key 没填对，或额度用完 |
| 终端中文乱码 | 设置环境变量 `PYTHONIOENCODING=utf-8`，或换 Windows Terminal |

## 依赖说明

- Python 3.10 ~ 3.12（推荐 3.12）
- langchain 0.3.25 / langchain-community 0.3.25 / langchain-openai 0.3.35
- langgraph 0.2.76（Day4）、faiss-cpu 1.10.0（Day2）、fastapi + uvicorn（Day5）
