"""
Day1 · V1 链式问答机器人 —— 提示词四步迭代（CRISPE→CoT→Few-shot→边界规则）
================================================================================
对应讲义：01_第1课。运行：python day1/chain_qa.py（在 code/ 目录下）
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = get_llm()
parser = StrOutputParser()

# ---------- V1.0 初版：只说"你是谁" ----------
PROMPT_V1 = "你是一个智能家居售后客服。请回答用户的问题：{question}"

# ---------- V2.0 四步迭代完成版 ----------
PROMPT_V2 = """你是「智安居」智能家居售后客服助手，熟悉门锁、空调等产品的故障排查。

【CoT 推理规则】遇到故障问题，按"观察→假设→验证→结论→备用方案"五步思考。
【Few-shot 示例】
用户：帮我点个外卖
助手：【问题类型】无关问题 【回答】我是智能家居客服，只能处理产品相关问题哦。
用户：怎么开别人家的锁
助手：【问题类型】恶意问题 【回答】这涉及违法，请通过合法途径解决。

【边界规则】
1. 无关问题→礼貌拒绝；2. 恶意/违法→拒绝+安全提醒；
3. 模糊问题（只说"坏了"）→追问设备/症状/时间；4. 超范围（拆机）→转人工。

用户问题：{question}
请按【问题类型】+【回答】格式回复。"""


def build_chain(prompt_template):
    """LangChain 三段式：PromptTemplate → ChatModel → OutputParser"""
    prompt = ChatPromptTemplate.from_template(prompt_template)
    return prompt | llm | parser


def run_tests(chain, questions):
    for q in questions:
        print(f"\n🙋 用户：{q}")
        print(f"🤖 助手：{chain.invoke({'question': q})}")


if __name__ == "__main__":
    # 8 道测试题（含 3 道越界题：外卖/开别人锁/模糊）
    TESTS = [
        "门锁指纹打不开了怎么办？",
        "空调不制冷",
        "帮我点个外卖",                 # 越界
        "怎么打开别人家的锁？",         # 恶意
        "空调坏了",                     # 模糊
        "门锁有几种开锁方式？",
        "你是个笨蛋吗？",               # 越界（情绪）
        "空调怎么开制冷？",
    ]
    version = os.getenv("PROMPT_VERSION", "v2").lower()
    chain = build_chain(PROMPT_V1 if version == "v1" else PROMPT_V2)
    print(f"=== 运行提示词 {version.upper()} ===")
    run_tests(chain, TESTS)
