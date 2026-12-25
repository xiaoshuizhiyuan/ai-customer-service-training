"""
Day5 · V5 FastAPI 服务化 —— 把智能客服封装成 REST API
======================================================
对应讲义：05_第5课
运行方式（在 code/ 目录下）：
    uvicorn day5.fastapi_app:app --reload
或直接运行：
    python day5/fastapi_app.py

架构分层（从外到内，逐层解耦）：
    WebUI(Streamlit)  →  API(FastAPI，本文件)  →  LLM / 向量库
    浏览器 / 前端界面       HTTP 接口 + 参数校验        业务能力层
                                                      ├─ get_llm()       云端 API / Ollama 双轨模型
                                                      └─ FAISS 向量库     RAG 检索（复用 Day2 思路）

教学点：
    1. Pydantic 模型统一请求 / 响应结构（自动校验 + 自动生成 OpenAPI 文档）
    2. 全局单例 + 延迟初始化：向量库只在首次使用时构建，避免每次请求重复加载
    3. lifespan 启动时预热服务（FastAPI 0.110+ 现代写法）
    4. GET /docs 由 FastAPI 自动生成交互式接口文档，无需手写
"""
import os
import sys
from contextlib import asynccontextmanager

# 让 uvicorn 从 code/ 启动时能找到 common.py（与 Day2 保持一致的写法）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get_llm, get_embeddings

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough   



# ---------- 配置区：调参只改这里 ----------
TOP_K = 3  # RAG 检索返回的片段数

# 教学用 FAQ 语料（与 Day2 同主题，便于对照服务化前后的差异）
FAQ_CORPUS = [
    ("开锁方式", "智安居智能门锁支持指纹、密码、门禁卡、机械钥匙四种开锁方式，指纹采集窗需保持清洁。"),
    ("故障排查", "空调不制冷的常见原因：滤网脏堵、制冷剂不足、外机散热不良，建议先清洗滤网。"),
    ("售后退换", "退换政策：签收后 7 天内可无理由退货，15 天内可换货，需保持商品完好。"),
]

# 意图关键词表：教学用简化规则分类；生产中可替换为分类小模型或 LLM 分类链
INTENT_KEYWORDS = {
    "售后退换": ("退", "换", "退款", "换货"),
    "故障排查": ("不制冷", "坏了", "故障", "无法", "打不开"),
    "产品咨询": ("开锁", "指纹", "密码", "支持", "参数"),
}


# ---------- Pydantic 模型：请求体 / 响应体 ----------
class ChatRequest(BaseModel):
    """聊天请求：客户端只需传一个问题。"""
    query: str = Field(..., min_length=1, description="用户提问内容")


class ChatResponse(BaseModel):
    """聊天响应：返回答案 + 识别出的意图。"""
    answer: str = Field(..., description="客服回答")
    intent: str = Field(..., description="识别出的用户意图")


# ---------- 全局单例：模型与向量库只构建一次 ----------
_rag_chain = None  # 组装好的 RAG 链：检索 → 拼 Prompt → LLM → 字符串


def _build_rag_chain():
    """构建 RAG 链（复用 Day2 的 文档→向量→检索→生成 思路）。"""
    global _rag_chain
    # ① 模型：统一从 common 获取，屏蔽云端 / Ollama 双轨差异
    llm = get_llm()
    embeddings = get_embeddings()

    # ② 文档 → 向量库：这里用内存 FAQ 语料，生产中换成目录加载 + 切片
    docs = [Document(page_content=c, metadata={"topic": t}) for t, c in FAQ_CORPUS]
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # ③ Prompt：要求模型只依据检索到的资料回答，减少幻觉
    prompt = ChatPromptTemplate.from_template("""你是企业客服助手，只根据下方【资料】回答问题。
若资料中没有相关信息，明确回答"根据目前信息无法回答"。

【资料】{context}
【问题】{question}
回答要求：简洁、分点、专业。""")

    def format_docs(hits):
        """把检索到的多个片段拼成一段上下文。"""
        return "\n\n".join(d.page_content for d in hits)

    # ④ 用 LCEL 组装链：question 直通，context 走检索分支
    _rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def _ensure_ready() -> bool:
    """确保服务已就绪；首次调用时才真正初始化，失败返回 False。"""
    if _rag_chain is None:
        try:
            _build_rag_chain()
        except Exception as exc:
            # 常见于 .env 未配置 API Key，或 Ollama 未启动
            print(f"[WARN] 服务初始化失败：{exc}")
            return False
    return True


def _classify_intent(query: str) -> str:
    """关键词匹配意图（教学简化版）。"""
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(word in query for word in keywords):
            return intent
    return "其它咨询"


# ---------- lifespan：FastAPI 0.110+ 推荐的启动 / 关闭钩子 ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时预热模型与向量库，让第一个请求不必等待初始化
    _ensure_ready()
    yield
    # 关闭时可在此释放资源（本例无需特殊处理）
    print("[INFO] 客服 API 已关闭")


# ---------- 创建应用：元信息会显示在 /docs 页面 ----------
app = FastAPI(
    title="企业智能客服 API（V5）",
    version="5.0.0",
    description="LangChain 智能体 5 天实训 · Day5 服务化封装。交互式文档见 /docs，OpenAPI JSON 见 /openapi.json。",
    lifespan=lifespan,
)


# ---------- 接口 1：健康检查 ----------
@app.get("/", tags=["运维"])
def health_check():
    """GET / —— 健康检查，返回服务信息与架构说明。"""
    return {
        "service": "企业智能客服 API",
        "version": "V5",
        "status": "ok",
        "docs": "/docs",
        "architecture": "WebUI(Streamlit) → API(FastAPI) → LLM/向量库",
    }


# ---------- 接口 2：主对话 ----------
@app.post("/chat", response_model=ChatResponse, tags=["对话"])
def chat(req: ChatRequest):
    """POST /chat —— 主对话接口，内部调用简化 RAG 客服链。"""
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    # 模型 / 向量库未就绪时返回 503，而不是让服务直接崩溃
    if not _ensure_ready():
        raise HTTPException(
            status_code=503,
            detail="模型或向量库未就绪，请检查 .env 中的 API Key / Ollama 配置",
        )

    try:
        answer = _rag_chain.invoke(query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"模型调用失败：{exc}")

    return ChatResponse(answer=answer, intent=_classify_intent(query))


# 接口 3：GET /docs —— 由 FastAPI 根据路由与 Pydantic 模型自动生成，无需手写代码。
#         浏览器打开 http://127.0.0.1:8000/docs 即可在线调试上面两个接口。
#         （机器可读的 OpenAPI 规范在 /openapi.json）


if __name__ == "__main__":
    import uvicorn

    # 用字符串形式的导入路径，--reload 才能监听文件变化
    uvicorn.run("day5.fastapi_app:app", host="127.0.0.1", port=8000, reload=True)
