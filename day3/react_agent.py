"""
Day3 · V3 ReAct 工具调用 Agent —— 让大模型边思考边调用工具
================================================================
对应讲义：03_第3课。运行：python day3/react_agent.py（在 code/ 目录下）

教学点：
1. @tool 装饰器：把普通 Python 函数变成大模型可调用的 Tool（函数名/文档字符串即工具说明）。
2. ReAct 范式：Thought（思考）→ Action（选工具）→ Action Input（传参）→ Observation（结果），
   循环多步直到得出 Final Answer。
3. AgentExecutor：驱动"模型↔工具"循环；max_iterations 防止死循环。
4. intermediate_steps：完整推理轨迹，课堂重点观察它，理解 Agent 与链式调用的本质区别。

注意：所有模型统一由 common.get_llm() 提供，本文件不自行初始化模型。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get_llm

from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain.agents import create_react_agent, AgentExecutor

# ------------------------------------------------------------------------------
# 第 1 步：定义 3 个自定义工具（@tool 会把函数签名 + docstring 自动转成工具描述）
# ------------------------------------------------------------------------------
def _clean_arg(value) -> str:
    """清洗工具入参。

    大模型写完 Action Input 后常顺手续写 Observation，而 ReAct 解析器只按文本
    切分，于是 '299,0.8\\nObservation: ...' 整段被当成参数传给工具 → 报错 →
    模型用同样参数重试 → 死循环直到 max_iterations。这里统一截掉续写部分。
    """
    text = str(value or "")
    for marker in ("Observation:", "Observation：", "Observation", "Thought:", "\nObserv"):
        if marker in text:
            text = text.split(marker)[0]
    return text.strip().strip('"').strip("'").strip()


# 模拟订单库：真实项目中这里应换成数据库 / ERP 接口查询
MOCK_ORDERS = {
    "SO20240001": {"status": "已发货", "amount": 299.0, "item": "智能门锁 Pro"},
    "SO20240002": {"status": "待付款", "amount": 499.0, "item": "空调 X1"},
    "SO20240003": {"status": "已完成", "amount": 199.0, "item": "智能门铃"},
}


@tool
def check_order(order_id: str) -> str:
    """查询订单状态。输入订单号（如 SO20240001），返回该订单的状态、金额与商品名。"""
    order = MOCK_ORDERS.get(order_id.strip().upper())
    if not order:
        return f"未查询到订单 {order_id}，请核对订单号是否正确。"
    return (f"订单 {order_id}：商品={order['item']}，状态={order['status']}，"
            f"金额={order['amount']}元")


@tool
def get_refund_policy(topic: str = "") -> str:
    """查询退换货政策。参数 topic 可留空（或填"退货""换货"），返回签收天数限制与商品完好要求。"""
    _ = _clean_arg(topic)  # 参数仅用于满足 ReAct 格式，政策内容与 topic 无关
    return ("退换政策：签收后 7 天内可无理由退货，15 天内可换货；"
            "商品需保持完好、配件齐全。退款原路退回，预计 3-5 个工作日到账。")


@tool
def calculate_price(spec: str) -> str:
    """计算折扣后的到手价。spec 格式为「原价,折扣」，如 "299,0.8" 表示原价 299 元打 8 折。"""
    # 文本 ReAct 协议下 Action Input 是一整段字符串，多参数工具会被塞给第一个
    # 位置参数而报 "missing 1 required positional argument"，所以用单字符串入参，
    # 函数内部自己拆分。
    raw = _clean_arg(spec).replace("，", ",")
    parts = [p for p in raw.replace("x", "*").replace("×", "*").split(",") if p.strip()]
    try:
        if len(parts) >= 2:
            price, discount = float(parts[0]), float(parts[1])
        elif "*" in raw:
            price, discount = (float(x) for x in raw.split("*"))
        else:
            return "参数格式应为「原价,折扣」，例如 299,0.8"
    except ValueError:
        return f"无法解析参数 {spec!r}，格式应为「原价,折扣」，例如 299,0.8"

    if not 0 < discount <= 1:
        return "折扣率应在 0 到 1 之间（如 0.8 表示 8 折）。"
    final = round(price * discount, 2)
    return f"原价 {price} 元 × {discount} 折 = 到手价 {final} 元（优惠 {round(price - final, 2)} 元）"


# ------------------------------------------------------------------------------
# 第 2 步：手写 ReAct 提示词模板
# create_react_agent 要求模板必须包含 4 个变量：{tools} {tool_names} {input} {agent_scratchpad}
# agent_scratchpad 会由 AgentExecutor 自动填入历史 Thought/Action/Observation。
# ------------------------------------------------------------------------------
REACT_PROMPT = """你是一个智能家居售后助手"智安居"，可以调用下面的工具来回答问题。

可用工具：
{tools}

请严格使用如下格式逐步推理（每次只输出一步）：
Question: 用户的问题
Thought: 你应该思考下一步该做什么
Action: 要调用的工具名，必须是 [{tool_names}] 之一
Action Input: 传给工具的参数
Observation: 工具返回的结果
……（Thought/Action/Action Input/Observation 可重复多步）
Thought: 我现在已经知道最终答案了
Final Answer: 给用户的最终回答

规则：
- 需要事实数据时必须先调用工具，不要凭空编造订单信息或政策。
- 一次只调用一个工具；拿到 Observation 后再决定下一步。
- 如果在一次回复里给出了 Final Answer，就直接结束，不要再调用工具。

开始！

Question: {input}
Thought:{agent_scratchpad}"""


def build_agent(llm):
    """把「模型 + 工具 + ReAct 提示词」装配成可运行的 AgentExecutor。"""
    tools = [check_order, get_refund_policy, calculate_price]
    prompt = PromptTemplate.from_template(REACT_PROMPT)
    # create_react_agent：按 ReAct 格式把 模型+工具+提示词 组装成一个 Agent
    agent = create_react_agent(llm, tools, prompt)
    # AgentExecutor：驱动循环；max_iterations 是防死循环的"刹车"
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,               # 设为 True 可看 LangChain 原生逐步日志
        max_iterations=8,            # 最多 8 轮 Thought/Action，超出则强制停止
        handle_parsing_errors=True,  # 模型输出格式偶尔不合规时，把错误回喂让它重试
        return_intermediate_steps=True,
    )


def print_trajectory(intermediate_steps):
    """打印 Thought / Action / Observation 轨迹——课堂观察 Agent 推理的窗口。"""
    print("\n----- 推理轨迹 (intermediate_steps) -----")
    for i, (action, observation) in enumerate(intermediate_steps, 1):
        print(f"  [第 {i} 步]")
        print(f"    Thought/Action 原文: {action.log.strip()}")
        print(f"    Action(工具): {action.tool}   Action Input(参数): {action.tool_input}")
        print(f"    Observation(结果): {observation}")
    print("---------------------------------------")


if __name__ == "__main__":
    executor = build_agent(get_llm())

    TESTS = [
        # 单工具：查订单
        "帮我查一下订单 SO20240001 的状态？",
        # 单工具：查政策
        "签收 5 天了还能退吗？退换政策是怎样的？",
        # 单工具：算价格
        "一件 299 元的商品打 8 折，到手价多少？",
        # ★ 多步综合任务：查订单 → 查政策 → 算价格（课堂重点跑这条）
        ("我的订单 SO20240001 到哪了？我想退货，先告诉我退换政策；"
         "另外这件商品原价 299 元，如果按 8 折回购，到手价是多少？"),
    ]

    for q in TESTS:
        print(f"\n🙋 用户：{q}")
        result = executor.invoke({"input": q})
        print_trajectory(result["intermediate_steps"])
        print(f"🤖 最终回答：{result['output']}")
