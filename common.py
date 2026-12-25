"""
公共模块：模型初始化（云 API / Ollama 双轨）
=============================================
学生只需改 .env 里的 LLM_PROVIDER 一行，业务代码无需改动。
"""
import os
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "cloud").lower()


def get_llm(temperature=0):
    """返回统一的 ChatModel 对象，屏蔽云端/本地差异。"""
    if PROVIDER == "cloud":
        from langchain_openai import ChatOpenAI
        # 云端用 OpenAI 兼容接口，具体厂商由 .env 的 LLM_BASE_URL 决定
        # （默认配置为智谱 GLM，换成别的兼容厂商只需改 .env，不用动代码）
        return ChatOpenAI(
            model=os.getenv("LLM_MODEL", "glm-4.5-flash"),
            openai_api_key=os.getenv("LLM_API_KEY", ""),
            openai_api_base=os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            temperature=temperature,
        )
    elif PROVIDER == "ollama":
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(
            model=os.getenv("LLM_MODEL_LOCAL", "qwen:7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            temperature=temperature,
        )
    else:
        raise ValueError(f"未知 LLM_PROVIDER: {PROVIDER}（应为 cloud 或 ollama）")


def get_embeddings():
    """返回统一的 Embeddings 对象。"""
    if PROVIDER == "cloud":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=os.getenv("EMBED_MODEL", "embedding-3"),
            openai_api_key=os.getenv("LLM_API_KEY", ""),
            openai_api_base=os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
        )
    else:
        from langchain_community.embeddings import OllamaEmbeddings
        return OllamaEmbeddings(
            model=os.getenv("EMBED_MODEL_LOCAL", "quentinz/bge-large-zh-v1.5:latest"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        )
