# Day5 · V5 FastAPI 服务化

把前 4 天做好的「企业智能客服助手」封装成 REST 服务，让 WebUI（Streamlit）或其它系统通过 HTTP 调用它。

## 架构分层

```
WebUI(Streamlit)  →  API(FastAPI, day5/fastapi_app.py)  →  LLM / 向量库
浏览器 / 前端界面       HTTP 接口 + Pydantic 参数校验        get_llm() 双轨模型 + FAISS 检索
```

服务把「模型调用」和「数据处理」藏在接口后面，前端只认 JSON，不再关心 Prompt、切片和向量库细节。

## 启动服务

在 `code/` 目录下执行（先按 `code/README.md` 配好 `.env`）：

```bash
uvicorn day5.fastapi_app:app --reload
```

`--reload` 表示改代码后自动重启，仅开发时使用。也可 `python day5/fastapi_app.py` 直接启动（默认 `127.0.0.1:8000`）。

## 接口一览

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/` | 健康检查，返回服务信息、版本、架构说明 |
| POST | `/chat` | 主对话接口，请求 `{"query": "..."}`，返回 `{"answer": "...", "intent": "..."}` |
| GET | `/docs` | FastAPI 自动生成的交互式接口文档（无需手写代码） |

## 验证服务

**1. 健康检查**

```bash
curl http://127.0.0.1:8000/
```

预期返回：

```json
{"service":"企业智能客服 API","version":"V5","status":"ok","docs":"/docs","architecture":"WebUI(Streamlit) → API(FastAPI) → LLM/向量库"}
```

**2. 主对话接口**

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "智能门锁有几种开锁方式？"}'
```

预期返回（答案由模型生成，意图由关键词规则识别）：

```json
{"answer":"1. 指纹  2. 密码  3. 门禁卡  4. 机械钥匙","intent":"产品咨询"}
```

**3. 交互式文档**

浏览器打开 <http://127.0.0.1:8000/docs>，可看到自动生成的 Swagger UI，点开 `POST /chat` →「Try it out」即可在页面上直接填参数调试；机器可读的 OpenAPI 规范在 `/openapi.json`。

> 若 `/chat` 返回 503，通常是 `.env` 没配 `DEEPSEEK_API_KEY`（云轨）或 Ollama 没启动（本地轨），按 `code/README.md` 的双轨说明检查即可。

## 企业级增强（选做）

主线代码用最简实现跑通「服务化」概念，下面 5 项是生产落地时可逐步叠加的增强，每项一句话说清它解决什么问题：

| 选做项 | 解决什么问题 |
| --- | --- |
| MinerU 文档解析 | 解决 PDF / 扫描件里表格、公式、图片文字抽不准的问题，把复杂版式文档高质量转成可切片的干净文本。 |
| FAISS → Milvus 切换 | 解决 FAISS 单机内存库不能持久化、无法水平扩展、缺少元数据过滤的问题，换成可生产部署的分布式向量数据库。 |
| 稠密 + 稀疏混合检索 | 解决纯向量检索对精确关键词（型号、错误码、专有名词）召回差的问题，让语义相近和字面匹配同时进入候选集。 |
| RRF 融合重排 | 解决多路检索分数口径不同、无法直接合并排序的问题，用倒数排名融合统一排序后再交给大模型。 |
| LangSmith 可观测性 | 解决线上「答得不好却查不到原因」的问题，记录每次调用的 Prompt、检索片段、耗时与 Token 消耗，方便追踪与评测。 |

> 这些增强都不影响主线代码运行，建议先跑通 Day5 服务，再按兴趣逐项实践。
