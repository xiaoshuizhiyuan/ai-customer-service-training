"""
Day4 · V4 LangGraph 多 Agent 编排 —— 意图路由 + 专业分支 + 记忆 + 人工确认
================================================================================
对应讲义：04_第4课。运行：python day4/multi_agent.py（在 code/ 目录下）

教学点：
1. AgentState(TypedDict)：贯穿全流程的"共享状态"，所有节点读写同一份。
2. StateGraph + add_conditional_edges：意图识别节点分流到 3 条专业分支
   （售前咨询 / 退换货 / 故障排查），每条分支独立回答后汇入 END。
3. MemorySaver：Checkpoint 持久化，靠 thread_id 记住同一会话的历史消息。
4. HITL（Human-In-The-Loop）：退款等敏感操作先拦截、请求人工确认再执行。

注意：所有模型统一由 common.get_llm() 提供，本文件不自行初始化模型。
"""
import sys, os
from typing import Annotated, TypedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get_llm

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

llm = get_llm()

# ------------------------------------------------------------------------------
# 第 1 步：定义共享状态 AgentState
# - messages 用 Annotated[list, add_messages]：新消息"追加"而非覆盖，实现多轮记忆
# - intent / kb_result / answer 等字段由各节点逐步填充
# ------------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话历史（自动追加）
    intent: str                              # 意图识别结果：售前咨询/退换货/故障排查
    kb_result: str                           # 检索到的知识片段
    answer: str                              # 最终回答
    need_confirm: bool                       # HITL：是否需要人工确认
    confirmed: bool                          # HITL：人工是否已确认（由外部传入）


# 教学用知识库：真实项目应替换为 Day2 的 RAG 检索结果
KB = {
    "售前咨询": (
        "智安居智能门锁支持指纹、密码、门禁卡、机械钥匙四种开锁方式；"
        "空调 X1 保修 6 年，支持全国上门安装，下单后 48 小时内预约。"
    ),
    "退换货": (
        "签收后 7 天内可无理由退货，15 天内可换货，商品需保持完好、配件齐全；"
        "退款原路退回，3-5 个工作日到账。"
    ),
    "故障排查": (
        "指纹打不开：先清洁指纹采集窗、重新录入指纹、检查电池电量；"
        "空调不制冷：先清洗滤网，再检查制冷剂与外机散热；"
        "Wi-Fi 断连：确认路由器 2.4G 频段，重置网关后重新配网。"
    ),
}

# 意图标签（分类器只输出这三个之一）
INTENT_LABELS = ("售前咨询", "退换货", "故障排查")


# ------------------------------------------------------------------------------
# 第 2 步：各个图节点
# ------------------------------------------------------------------------------
def recognize_intent(state: AgentState) -> dict:
    """节点① 意图识别：让 LLM 把用户问题归到三类之一。"""
    question = state["messages"][-1].content
    prompt = f"""你是客服意图分类器。只输出下面三个标签之一，不要解释：
售前咨询 / 退换货 / 故障排查

分类标准：
- 售前咨询：问产品功能、规格、价格、保修、安装等购买前问题
- 退换货：退货、换货、退款、签收天数、售后政策
- 故障排查：产品坏了、打不开、不制冷、连不上、报错等故障

用户问题：{question}
标签："""
    raw = llm.invoke(prompt).content.strip()
    # 容错：只要输出里含关键词就归到对应类，否则默认走售前
    intent = next((label for label in INTENT_LABELS if label in raw), "售前咨询")
    return {"intent": intent, "messages": [AIMessage(content=f"[意图识别] {intent}")]}


def answer_with_kb(question: str, kb: str, role: str) -> str:
    """工具函数：把问题 + 知识片段交给 LLM，生成最终回答（三条分支共用）。"""
    prompt = f"""你是智能家居售后助手"智安居"，当前角色：{role}。
只根据下面的【知识库】回答，不要编造知识库里没有的信息。

【知识库】{kb}
【用户问题】{question}

回答要求：简洁、分点、专业；若知识库无法解决，建议转人工。"""
    return llm.invoke(prompt).content.strip()


def pre_sales_node(state: AgentState) -> dict:
    """节点②-a 售前咨询分支：查售前知识 → 回答。"""
    question = state["messages"][-1].content
    kb = KB["售前咨询"]
    answer = answer_with_kb(question, kb, "售前顾问")
    return {
        "messages": [AIMessage(content=answer)],
        "intent": "售前咨询", "kb_result": kb, "answer": answer,
        "need_confirm": False,
    }


def troubleshoot_node(state: AgentState) -> dict:
    """节点②-b 故障排查分支：查排障知识 → 回答。"""
    question = state["messages"][-1].content
    kb = KB["故障排查"]
    answer = answer_with_kb(question, kb, "故障排查工程师")
    return {
        "messages": [AIMessage(content=answer)],
        "intent": "故障排查", "kb_result": kb, "answer": answer,
        "need_confirm": False,
    }


def refund_node(state: AgentState) -> dict:
    """节点②-c 退换货分支：含 HITL——真正的"办理"动作必须先人工确认。"""
    question = state["messages"][-1].content
    kb = KB["退换货"]

    # HITL 判定：出现"办理/我要…退款/退货"等动作词，且尚未确认 → 先拦截
    action_words = ("办理", "我要退", "给我退", "申请退款", "退钱")
    is_action = any(w in question for w in action_words)
    confirmed = state.get("confirmed", False)

    if is_action and not confirmed:
        answer = (
            "⚠️ 检测到你要办理退款/退货，这属于敏感操作。\n"
            "请先确认：① 订单号 ② 退款原因。回复「确认办理」后我再提交申请。"
        )
        # 【生产环境接法】在支持的 langgraph 版本中可在此挂起等待人工：
        #   from langgraph.types import interrupt
        #   approved = interrupt({"action": "refund", "detail": question})
        #   if not approved: return {... "answer": "已取消退款申请"}
        return {
            "messages": [AIMessage(content=answer)],
            "intent": "退换货", "kb_result": kb, "answer": answer,
            "need_confirm": True, "confirmed": False,
        }

    # 已确认（或只是咨询政策）→ 正常回答 / 执行
    answer = answer_with_kb(question, kb, "退换货专员")
    if is_action and confirmed:
        answer = "✅ 已收到人工确认，退款申请已提交（教学演示，未真实调用退款接口）。\n" + answer
    return {
        "messages": [AIMessage(content=answer)],
        "intent": "退换货", "kb_result": kb, "answer": answer,
        "need_confirm": False, "confirmed": confirmed,
    }


# ------------------------------------------------------------------------------
# 第 3 步：路由函数 + 搭建 StateGraph
# ------------------------------------------------------------------------------
def route_by_intent(state: AgentState) -> str:
    """条件边路由：根据 intent 决定下一个节点名。"""
    mapping = {
        "售前咨询": "pre_sales",
        "退换货": "refund",
        "故障排查": "troubleshoot",
    }
    return mapping.get(state.get("intent", ""), "pre_sales")  # 未知意图默认走售前


def build_graph():
    workflow = StateGraph(AgentState)

    # 注册节点
    workflow.add_node("recognize_intent", recognize_intent)
    workflow.add_node("pre_sales", pre_sales_node)
    workflow.add_node("refund", refund_node)
    workflow.add_node("troubleshoot", troubleshoot_node)

    # 入口 → 意图识别；再用条件边分流到 3 条专业分支
    workflow.set_entry_point("recognize_intent")
    workflow.add_conditional_edges(
        "recognize_intent",
        route_by_intent,
        {"pre_sales": "pre_sales", "refund": "refund", "troubleshoot": "troubleshoot"},
    )

    # 三条分支各自回答后汇入 END
    workflow.add_edge("pre_sales", END)
    workflow.add_edge("refund", END)
    workflow.add_edge("troubleshoot", END)

    # MemorySaver 做 Checkpoint：按 thread_id 保存/恢复会话状态
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


app = build_graph()


if __name__ == "__main__":
    # 10 个测试用例：(用户问题, 期望分支) —— 覆盖三条分支 + 默认路由
    TESTS = [
        # --- 售前咨询（3）---
        ("这款智能门锁有几种开锁方式？", "售前咨询"),
        ("空调 X1 保修多久？", "售前咨询"),
        ("你们支持上门安装吗？", "售前咨询"),
        # --- 退换货（3）---
        ("签收第 5 天了还能退吗？", "退换货"),
        ("15 天内可以换货吗？", "退换货"),
        ("退款一般多久到账？", "退换货"),
        # --- 故障排查（3）---
        ("门锁指纹打不开了怎么办？", "故障排查"),
        ("空调不制冷是什么问题？", "故障排查"),
        ("智能门锁突然连不上 Wi-Fi 了", "故障排查"),
        # --- 越界/默认路由（1）---
        ("帮我点个外卖", "售前咨询"),
    ]

    print("========== 10 个路由测试用例 ==========")
    for i, (question, expected) in enumerate(TESTS, 1):
        # 每个用例用独立 thread_id，避免记忆串台
        config = {"configurable": {"thread_id": f"test-{i}"}}
        result = app.invoke({"messages": [HumanMessage(content=question)]}, config=config)
        hit = result.get("intent", "?")
        flag = "OK" if hit == expected else "DIFF"
        print(f"\n[{i:02d}] 🙋 {question}")
        print(f"     期望分支={expected} | 实际路由={hit} [{flag}]")
        print(f"     🤖 {result['answer']}")

    # ---------- HITL 人工确认演示 ----------
    print("\n========== HITL 人工确认演示 ==========")
    q = "我要办理退款，订单 SO20240001"
    # 阶段一：未确认 → 被拦截
    r1 = app.invoke(
        {"messages": [HumanMessage(content=q)]},
        config={"configurable": {"thread_id": "hitl-demo-1"}},
    )
    print(f"[阶段一·未确认] need_confirm={r1['need_confirm']} | {r1['answer']}")

    # 阶段二：模拟人工确认后（confirmed=True）→ 执行
    r2 = app.invoke(
        {"messages": [HumanMessage(content=q)], "confirmed": True},
        config={"configurable": {"thread_id": "hitl-demo-2"}},
    )
    print(f"[阶段二·已确认] need_confirm={r2['need_confirm']} | {r2['answer']}")
