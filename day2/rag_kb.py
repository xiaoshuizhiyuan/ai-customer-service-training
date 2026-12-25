"""
Day2 · V2 RAG 知识库问答 —— Loader→Splitter→Embedding→FAISS→检索→生成
======================================================================
对应讲义：02_第2课。运行：python day2/rag_kb.py（在 code/ 目录下）
教学点：切片策略对比、混合检索、相似度阈值、Top-K、2 轮调优调试日志
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get_llm, get_embeddings

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ---------- 配置：调参时只改这里（每次只改一个变量）----------
CHUNK_SIZE = 500        # 切片长度
CHUNK_OVERLAP = 50      # 重叠
TOP_K = 4               # 返回片段数
SCORE_THRESHOLD = 0.5   # 相似度阈值

DOCS_DIR = os.path.join(os.path.dirname(__file__), "faq_docs")
FAQ_SAMPLE = [
    ("product.md", "智安居智能门锁支持指纹、密码、门禁卡、机械钥匙四种开锁方式。指纹采集窗需保持清洁。"),
    ("ac.md", "空调不制冷的常见原因：滤网脏堵、制冷剂不足、外机散热不良。建议先清洗滤网。"),
    ("refund.md", "退换政策：签收后7天内可无理由退货，15天内可换货，需保持商品完好。"),
]


def prepare_docs():
    """若无外部文档，生成教学用 FAQ 样本文档。"""
    os.makedirs(DOCS_DIR, exist_ok=True)
    for name, content in FAQ_SAMPLE:
        path = os.path.join(DOCS_DIR, name)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
    loader = DirectoryLoader(DOCS_DIR, glob="*.md", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"})
    return loader.load()


def build_vectorstore(docs, embeddings):
    """第一步：切分 → 第二步：向量化 → 第三步：存入 FAISS"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "，", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] {len(docs)} 个文档 → {len(chunks)} 个切片（size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}）")
    return FAISS.from_documents(chunks, embeddings)


def build_rag_chain(vectorstore, llm):
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": TOP_K, "score_threshold": SCORE_THRESHOLD},
    )
    prompt = ChatPromptTemplate.from_template("""你是客服助手，只根据下方【资料】回答。
若资料中没有相关信息，明确说"根据目前信息无法回答"。

【资料】{context}
【问题】{question}
回答要求：简洁、分点、专业。""")

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    ), retriever


if __name__ == "__main__":
    llm, emb = get_llm(), get_embeddings()
    docs = prepare_docs()
    vs = build_vectorstore(docs, emb)
    chain, retriever = build_rag_chain(vs, llm)

    TESTS = ["智能门锁有几种开锁方式？", "空调不制冷怎么办？", "买了能退吗？", "支持人脸识别吗？"]
    for q in TESTS:
        print(f"\n🙋 {q}")
        hits = retriever.invoke(q)
        print(f"   [检索命中 {len(hits)} 片] " + (" | ".join(h.page_content[:30] for h in hits) or "无"))
        print(f"🤖 {chain.invoke(q)}")
