
"""
4x4 网格世界的强化学习可复现实验，仅依赖 Python 标准库。运行后产生：
- results.json：环境参数、价值表、最优策略与多随机种子统计；
- learning_curves.csv：跨种子、逐局奖励的均值与标准差；
- gridworld-environment.svg：环境、动作空间与奖励约定示意图；
- gridworld-value-iteration.svg：价值传播过程与最优策略；
- gridworld-q-learning.svg：Q-Learning 学习曲线与探索率对比。

运行方式：
    python3 gridworld_q_learning.py --output-dir output/value-experiment

既有值迭代，又有qlearning。qlearning是实验对象，值迭代是精确标准。
"""

from __future__ import annotations  # 允许类型注解使用后置/尚未定义的名称（PEP 563）

import argparse           # 解析命令行参数（输出目录、配图目录）
import csv                # 写出 learning_curves.csv
import html               # 转义 SVG 文本中的特殊字符（如 & < >）
import json               # 写出 results.json
import random             # 提供可复现的伪随机源 random.Random(seed)
from dataclasses import dataclass          # 用装饰器快速生成 TrainingRun 数据类
from pathlib import Path                   # 跨平台的文件路径对象
from statistics import fmean, pstdev       # fmean=算术均值，pstdev=总体标准差
from typing import Callable                # 标注“可调用对象”类型（ε 调度函数）


# gridworld环境
State = tuple[int, int]  # 状态即网格坐标 (行, 列)，元组

GRID_SIZE = 4            # 网格边长，构成 4x4 = 16 个状态
START: State = (0, 0)    # 起点
TRAP: State = (1, 1)     # 陷阱（踩中本局立即结束、重罚）
GOAL: State = (3, 3)     # 终点（到达本局立即结束、重奖）
TERMINALS = {TRAP, GOAL} # 终止状态集合

# 动作：(名称, 行列偏移)。索引顺序与下方 ARROWS 严格对应，画图时保持一致。
ACTIONS: tuple[tuple[str, State], ...] = (  # 每个元素是tuple[str, State]，不定长
    ("up", (-1, 0)),     # 上：行 -1
    ("down", (1, 0)),    # 下：行 +1
    ("left", (0, -1)),   # 左：列 -1
    ("right", (0, 1)),   # 右：列 +1
)
ARROWS = ("↑", "↓", "←", "→")  # 与 ACTIONS 同序的展示符号

STEP_REWARD = -0.01   # 每走一步的轻微惩罚，鼓励尽快到达终点
TRAP_REWARD = -1.0    # 进入陷阱的惩罚
GOAL_REWARD = 1.0     # 到达终点的奖励
GAMMA = 0.95          # 折扣因子：未来奖励按 γ 打折
ALPHA = 0.15          # Q-Learning 的学习率
EPISODES = 500        # 每个种子训练的智能体-环境交互轮数
N_SEEDS = 30          # 独立重复实验的种子数（用于统计均值/方差）
MAX_STEPS = 100       # 单局最多走的步数，防止死循环


def all_states() -> list[State]:
    """枚举全部 16 个状态（按行优先顺序）。"""
    # 等同于两层循环，列表里存元组
    return [(row, col) for row in range(GRID_SIZE) for col in range(GRID_SIZE)]


# 状态转移函数
def transition(state: State, action: int) -> tuple[State, float, bool]:
    """执行一次确定性转移，返回 (下一状态, 该步奖励, 是否结束)。

    奖励挂在“进入下一状态的那一步”上。进入终点/陷阱即结束本局，
    因此终止状态没有后继价值，可避免把终止奖励重复计算两次。
    """

    if state in TERMINALS:           # 已在终止态：原地不动、无奖励、结束
        return state, 0.0, True

    dr, dc = ACTIONS[action][1]      # 取出该动作的行列偏移，3层元组，取出2层
    next_state = (state[0] + dr, state[1] + dc)
    if not (0 <= next_state[0] < GRID_SIZE and 0 <= next_state[1] < GRID_SIZE):
        next_state = state           # 越界视为“撞墙”，留在原地

    if next_state == GOAL:           # 进入终点：重奖、结束
        return next_state, GOAL_REWARD, True
    if next_state == TRAP:           # 进入陷阱：重罚、结束
        return next_state, TRAP_REWARD, True
    return next_state, STEP_REWARD, False  # 普通一步：轻微惩罚、继续


# 动作价值计算，价值迭代
def action_value(values: dict[State, float], state: State, action: int) -> float:
    """给定价值表，算在 state 执行 action 的即时奖励 + 折扣后继价值。"""
    next_state, reward, done = transition(state, action)
    # 如果done为真，return返回reward，若为假，返回else后面的
    return reward if done else reward + GAMMA * values[next_state]  # 终止态无后继价值


# 值迭代，作为qlearning的对比。
def value_iteration(tolerance: float = 1e-12) -> tuple[dict[State, float], list[dict[State, float]]]:  # 字典dict[key, value]
    """同步价值迭代（动态规划）。history[0] 为全 0 初始化，用于画价值传播图。"""

    # 冒号是字典本体
    # state和float都是不可变类型，深浅拷贝相同。
    values = {state: 0.0 for state in all_states()}  # 所有状态价值初始化为 0
    # 浅拷贝，复制的是引用，但如果是不可变类型，深浅拷贝相同。
    history = [values.copy()]                        # 记录每轮扫描后的快照

    for _ in range(1_000):                           # 最多迭代 1000 轮
        """
        值迭代计算value时，计算一个value需要其它values参与，若刚更新一个value，就用这个新value值去计算其它value，这不是值迭代。
        copy()是为了在本轮计算期间提供一个只读的、一致的旧值快照，所有value更新都根据这个旧的快照。
        """
        updated = values.copy()  # 同步更新：本轮统一读旧值
        for state in all_states():
            if state not in TERMINALS:               # 终止态价值保持 0，不参与更新
                # 生成器表达式，语法形式为 expr for var in iterable，惰性迭代器，不会存储所有Q值，节省内存。
                # 生成器表达式和列表推导式语法相同，区别是外面的[]。
                # 值迭代就是用最大动作价值更新状态价值
                updated[state] = max(                # 贝尔曼最优方程：取最优动作的价值
                    action_value(values, state, action)
                    for action in range(len(ACTIONS))
                )
        delta = max(abs(updated[state] - values[state]) for state in all_states())  # 最大变化量
        values = updated
        history.append(values.copy())
        if delta < tolerance:                # 两轮间的最大状态价值差小于某数，收敛则提前结束
            break
    else:  # for正常结束时执行，break结束不执行
        raise RuntimeError("Value iteration did not converge within 1000 sweeps")  # 兜底报错

    return values, history


def optimal_actions(values: dict[State, float], state: State) -> list[int]:
    """依据收敛价值表，找出使 action_value 最大（并列容忍 1e-10）的所有最优动作。"""
    if state in TERMINALS:                           # 终止态无动作
        return []
    candidates = [action_value(values, state, action) for action in range(len(ACTIONS))]  # 该状态下，所有动作的得分
    best = max(candidates)
    return [index for index, value in enumerate(candidates) if abs(value - best) < 1e-10]


def linear_epsilon(episode: int, start: float = 1.0, end: float = 0.05) -> float:
    """线性衰减的探索率：前期多探索、后期多利用（1.0 -> 0.05）。"""
    progress = min(episode / (EPISODES - 1), 1.0)    # 训练进度比例（截断到 1），训练轮数占总轮数百分比
    return start + progress * (end - start)


# callable(object)参数是对象，返回布尔值。如果该对象是可调用的，返回True。可调用的对象包括函数、方法、类实例（如果实现了__call__方法）等。
# 类型提示，Callable[[ArgType1, ArgType2], ReturnType]表示一个接受ArgType1和ArgType2作为参数，并返回ReturnType的可调用对象。
def constant_epsilon(value: float) -> Callable[[int], float]:
    """固定探索率：返回一个忽略 episode、恒等于 value 的调度函数。（这个value和价值不一样）"""
    # lambda 参数列表: 表达式。返回的是一个函数。
    return lambda _episode: value


@dataclass  # dataclass注解会自动为该类生成__init__、__repr__、__eq__等方法
class TrainingRun:  # 总共有3 * 30个TrainingRun
    """一次完整训练（某 ε 调度的某种子seed）的结果容器。"""
    rewards: list[float]              # 每局累计奖励
    steps: list[int]                  # 每局实际步数
    q_values: list[list[list[float]]] # 训练后的 Q 表（行×列×动作）


def zero_q_table() -> list[list[list[float]]]:
    """构造全 0 的 Q 表：4×4 网格，每个状态存 4 个动作的 Q 值。"""
    # 3重列表
    return [
        [[0.0 for _ in ACTIONS] for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]


def best_action_indices(q_values: list[list[list[float]]], state: State) -> list[int]:
    """在给定 Q 表中，返回某状态取值最大（并列全列）的动作索引列表。"""
    row = q_values[state[0]][state[1]]
    best = max(row)
    # enumerate()将可迭代对象组合成(index, value)的序列，返回一个可迭代的enumerate对象，使你在循环中无需手动维护计数器。
    # 这里的if是过滤器（filter），丢弃false的元素，不能加else。if放在for前面时，才是三元表达式，才能加else。
    # 因为是float，所以不能用==，差值小于一个很小的数就行。
    return [index for index, value in enumerate(row) if abs(value - best) < 1e-12]  # 最优动作可能有几个，放入列表


# 3 * 30 * 500局游戏
# 一个随机数种子的训练（500）
def train_q_learning(seed: int, epsilon_schedule: Callable[[int], float]) -> TrainingRun:
    """在一个固定随机种子下训练 Q-Learning，返回该次训练结果。"""

    # random模块提供的所有顶层函数，都是一个内部隐藏的Random对象的函数，如random.seed(42)，这个隐藏的Random是全局共享的。
    # 为了不相互干扰，可以新建局部的Random对象。
    rng = random.Random(seed)          # 独立随机源：保证同一 seed 结果可复现
    # Q-Learning根本不维护状态价值v
    q_values = zero_q_table()          # Q 表全 0 初始化
    rewards: list[float] = []          # 收集每局奖励
    steps_per_episode: list[int] = []  # 收集每局步数

    for episode in range(EPISODES):    # 逐局训练
        state = START                  # 每局从起点重新开始
        episode_reward = 0.0           # 累计本局奖励
        epsilon = epsilon_schedule(episode)  # 取本局探索率，每一局的epsilon可能不一样

        for step in range(1, MAX_STEPS + 1):
            # ε-greedy 选动作：以 ε 概率随机探索，否则贪心选当前最优动作（并列随机挑一个）
            if rng.random() < epsilon:
                action = rng.randrange(len(ACTIONS))  # [0, len(ACTIONS))的随机整数
            else:
                action = rng.choice(best_action_indices(q_values, state))

            next_state, reward, done = transition(state, action)
            # off-policy：用下一状态的 max Q 作为目标，与实际所选动作无关
            next_best = 0.0 if done else max(q_values[next_state[0]][next_state[1]])  # max(Q(s', a'))
            old_value = q_values[state[0]][state[1]][action]  # action value
            td_target = reward + GAMMA * next_best               # TD 目标 = r + γ·maxQ(s')
            # Q-Learning 核心更新：Q(s,a) <- Q(s,a) + α[目标 − 旧值]
            q_values[state[0]][state[1]][action] += ALPHA * (td_target - old_value)  # Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]

            episode_reward += reward   # 累计即时奖励
            state = next_state         # 状态推进，这里才是实际执行，transition和action_value都不是实际执行
            if done:                   # 到达终止态即结束本局
                break

        rewards.append(episode_reward)
        steps_per_episode.append(step)

    return TrainingRun(rewards, steps_per_episode, q_values)


def greedy_evaluation(q_values: list[list[list[float]]]) -> dict[str, float]:
    """训练后用纯贪心策略（不探索）在确定环境中评估一次；并列按索引取首个，保证确定性。"""

    state = START                      # 从起点走
    total_reward = 0.0
    path = [state]                     # 记录走过的路径（含起点）
    for step in range(1, MAX_STEPS + 1):
        action = best_action_indices(q_values, state)[0]  # 贪心：取索引最小的最优动作
        next_state, reward, done = transition(state, action)
        total_reward += reward
        state = next_state
        path.append(state)
        if done:
            return {                                       # 正常结束，返回评估指标
                "success": float(state == GOAL),           # 是否成功到达终点（1.0/0.0）
                "steps": float(step),                      # 所用步数
                "reward": total_reward,                    # 累计奖励
                "path": path,                              # 实际路径
            }
    # return的类型是dict[str, float | list[State]]，赋值给dict[str, float]类型，但是python不会强制检查
    return {"success": 0.0, "steps": float(MAX_STEPS), "reward": total_reward, "path": path}  # 步数耗尽仍未成功


def aggregate_runs(runs: list[TrainingRun]) -> dict[str, list[float]]:
    """跨种子聚合：逐局对奖励求均值与总体标准差，对步数求均值。"""
    # 30个seed，每个seed都有500局，对所有seed的同一局次，求平均，结果是500长的列表，每个元素是30个数的平均
    reward_mean = [fmean(run.rewards[i] for run in runs) for i in range(EPISODES)]
    # 总体标准差和样本标准差的区别？贝塞尔校正
    reward_std = [pstdev(run.rewards[i] for run in runs) for i in range(EPISODES)]
    step_mean = [fmean(run.steps[i] for run in runs) for i in range(EPISODES)]
    return {"reward_mean": reward_mean, "reward_std": reward_std, "step_mean": step_mean}


def moving_average(values: list[float], window: int = 20) -> list[float]:
    """窗口滑动平均：画曲线时削弱随机毛刺、突出整体趋势。"""
    # 该点的值是该点前20个数的平均值
    result = []
    for index in range(len(values)):
        left = max(0, index - window + 1)              # 窗口左边界（开头不足时收缩）
        result.append(fmean(values[left:index + 1]))   # 对窗口内取均值
    return result


# 一种epsilon的所有实验
def run_schedule(name: str, schedule: Callable[[int], float]) -> dict[str, object]:
    """在某 ε 调度下跑完全部 N_SEEDS 个种子，聚合学习曲线并汇总评估指标。"""
    runs = [train_q_learning(seed, schedule) for seed in range(N_SEEDS)]  # 30 次独立训练，随机数种子就是0-29
    aggregate = aggregate_runs(runs)                                       # 逐局均值/方差
    evaluations = [greedy_evaluation(run.q_values) for run in runs]        # 每个模型贪心评估
    return {
        "name": name,
        "runs": runs,
        "aggregate": aggregate,
        "last_100_reward": fmean(                 # 全部种子最后 100 局的平均奖励（收敛水平）
            # 前面的for是外层循环
            reward for run in runs for reward in run.rewards[-100:]
        ),
        "success_rate": fmean(result["success"] for result in evaluations),  # 贪心成功率
        "evaluation_steps": fmean(result["steps"] for result in evaluations),# 贪心平均步数
        "evaluation_reward": fmean(result["reward"] for result in evaluations),
    }


def svg_text(x: float, y: float, text: str, size: int = 16, **attrs: object) -> str:
    """拼一个 SVG <text> 标签；属性名中的下划线转成 SVG 所需的连字符。"""
    attributes = " ".join(f'{key.replace("_", "-")}="{value}"' for key, value in attrs.items())
    return f'<text x="{x}" y="{y}" font-size="{size}" {attributes}>{html.escape(text)}</text>'


def value_color(value: float) -> str:
    """把价值映射成背景色（热力图效果）：价值越高越偏绿，越低越偏红。"""
    normalized = max(0.0, min(1.0, (value + 0.05) / 1.05))  # 将价值归一化到 [0,1]
    red = round(244 - 105 * normalized)                     # 归一化越大，红分量越少
    green = round(247 - 54 * normalized)
    blue = round(250 - 2 * normalized)
    return f"rgb({red},{green},{blue})"


def draw_grid(
    values: dict[State, float], x: int, y: int, title: str,
    policy: dict[State, list[int]] | None = None,
) -> str:
    """绘制一张 4×4 网格：可显示价值数值或最优策略箭头，并着色热力图。"""
    cell = 58  # 单元格边长
    parts = [svg_text(x + 2 * cell, y - 18, title, 18, text_anchor="middle", font_weight="600")]  # 标题居中
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)
            px, py = x + col * cell, y + row * cell  # 单元格左上角像素坐标
            # 陷阱/终点用固定色，其余按价值热力着色
            fill = "#fee2e2" if state == TRAP else "#dcfce7" if state == GOAL else value_color(values[state])
            parts.append(
                f'<rect x="{px}" y="{py}" width="{cell}" height="{cell}" '
                f'fill="{fill}" stroke="#64748b" stroke-width="1"/>'
            )
            if state == START:  # 起点左上角标 “S”
                parts.append(svg_text(px + 7, py + 16, "S", 12, fill="#475569", font_weight="700"))
            # 单元格中央文字：陷阱/终点用字母，否则按模式显示策略箭头或价值
            if state == TRAP:
                label = "X"
            elif state == GOAL:
                label = "G"
            elif policy is not None:
                label = "".join(ARROWS[action] for action in policy[state])  # 策略模式：画所有最优动作箭头
            else:
                label = f"{values[state]:.3f}"                               # 数值模式：显示价值
            parts.append(svg_text(px + cell / 2, py + 36, label, 16, text_anchor="middle", fill="#0f172a", font_weight="600"))
    return "".join(parts)


def render_environment_svg(path: Path) -> None:
    """绘制“环境图”：状态空间 + 动作空间示意（奖励/折扣在正文文字中说明）。"""

    width, height = 1120, 430          # 画布尺寸
    grid_x, grid_y, cell = 330, 70, 72 # 网格起点像素坐标与单元格大小
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<defs>',
        '<filter id="shadow" x="-10%" y="-10%" width="120%" height="120%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.10"/></filter>',
        '</defs>',
        '<rect width="100%" height="100%" rx="24" fill="#f8fafc"/>',  # 圆角背景
        '<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Songti SC,Noto Sans CJK SC,sans-serif">',
        f'<rect x="{grid_x - 18}" y="{grid_y - 18}" width="{4 * cell + 36}" height="{4 * cell + 36}" rx="18" fill="#ffffff" filter="url(#shadow)"/>',
    ]

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)
            x, y = grid_x + col * cell, grid_y + row * cell
            # 起点/陷阱/终点用不同填充与描边色区分
            if state == START:
                fill, stroke = "#dbeafe", "#2563eb"
            elif state == TRAP:
                fill, stroke = "#fee2e2", "#dc2626"
            elif state == GOAL:
                fill, stroke = "#dcfce7", "#16a34a"
            else:
                fill, stroke = "#ffffff", "#94a3b8"
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="{stroke}" stroke-width="{2 if state in {START, TRAP, GOAL} else 1}"/>')
            parts.append(svg_text(x + 9, y + 17, f"({row},{col})", 11, fill="#64748b"))  # 左上角坐标标注
            if state == START:
                parts.append(svg_text(x + cell / 2, y + 45, "S", 24, text_anchor="middle", font_weight="800", fill="#1d4ed8"))
            elif state == TRAP:
                parts.append(svg_text(x + cell / 2, y + 45, "X", 24, text_anchor="middle", font_weight="800", fill="#b91c1c"))
            elif state == GOAL:
                parts.append(svg_text(x + cell / 2, y + 45, "G", 24, text_anchor="middle", font_weight="800", fill="#15803d"))

    # 右侧四个方向箭头：仅说明状态空间与动作空间
    parts.append(svg_text(grid_x + 4 * cell + 92, grid_y + 152, "↑", 34, text_anchor="middle", font_weight="600", fill="#334155"))
    parts.append(svg_text(grid_x + 4 * cell + 92, grid_y + 230, "↓", 34, text_anchor="middle", font_weight="600", fill="#334155"))
    parts.append(svg_text(grid_x + 4 * cell + 52, grid_y + 191, "←", 34, text_anchor="middle", font_weight="600", fill="#334155"))
    parts.append(svg_text(grid_x + 4 * cell + 132, grid_y + 191, "→", 34, text_anchor="middle", font_weight="600", fill="#334155"))

    parts.append('</g></svg>')
    path.write_text("".join(parts), encoding="utf-8")


def render_value_svg(history: list[dict[State, float]], values: dict[State, float], path: Path) -> None:
    """绘制“价值迭代图”：上排展示价值逐轮传播的快照，下排展示最终 V* 与最优策略 π*。"""

    snapshots = [0, 1, 3, min(6, len(history) - 1)]  # 选取若干代表性扫描轮次作为快照
    width, height = 1120, 610
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Songti SC,Noto Sans CJK SC,sans-serif">',
        svg_text(560, 38, f"γ = {GAMMA}", 18, text_anchor="middle", font_weight="600", fill="#475569"),
    ]
    for index, sweep in enumerate(snapshots):        # 上排：V0/V1/V3/V6 价值传播过程
        parts.append(draw_grid(history[sweep], 40 + index * 270, 95, f"V_{sweep}"))

    # 下排：左为收敛价值表 V*，右为据此推出的最优策略 π*（格内用箭头表示走法）
    policy = {state: optimal_actions(values, state) for state in all_states() if state not in TERMINALS}
    parts.append(draw_grid(values, 175, 390, "V*"))
    parts.append(draw_grid(values, 710, 390, "π*", policy))
    parts.append('</g></svg>')
    path.write_text("".join(parts), encoding="utf-8")


def line_points(values: list[float], x: float, y: float, width: float, height: float, y_min: float, y_max: float) -> str:
    """把一维数值序列映射成 SVG polyline 的像素点串（x 均分、y 按值域缩放）。"""
    points = []
    for index, value in enumerate(values):
        px = x + index / (len(values) - 1) * width                                   # 横轴按索引线性铺开
        py = y + (y_max - value) / (y_max - y_min) * height                          # 纵轴反转（SVG y 向下）
        points.append(f"{px:.1f},{py:.1f}")
    return " ".join(points)


def render_learning_svg(schedule_results: list[dict[str, object]], path: Path) -> None:
    """把三种 ε 调度的（平滑后）学习曲线画在同一坐标系，配坐标轴与图例。"""

    width, height = 1120, 520
    chart_x, chart_y, chart_w, chart_h = 85, 55, 930, 380  # 绘图区位置与大小
    y_min, y_max = -1.25, 1.05                             # 纵轴（奖励）取值范围
    colors = ["#2563eb", "#d97706", "#7c3aed"]             # 三条曲线配色
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Songti SC,Noto Sans CJK SC,sans-serif">',
    ]

    for tick in [-1.0, -0.5, 0.0, 0.5, 1.0]:               # 横向网格线与纵轴刻度
        py = chart_y + (y_max - tick) / (y_max - y_min) * chart_h
        parts.append(f'<line x1="{chart_x}" y1="{py}" x2="{chart_x + chart_w}" y2="{py}" stroke="#e2e8f0"/>')
        parts.append(svg_text(chart_x - 12, py + 5, f"{tick:.1f}", 13, text_anchor="end", fill="#64748b"))
    for tick in [0, 100, 200, 300, 400, 500]:              # 横轴（训练局数）刻度与标签
        px = chart_x + tick / EPISODES * chart_w
        parts.append(f'<line x1="{px}" y1="{chart_y + chart_h}" x2="{px}" y2="{chart_y + chart_h + 6}" stroke="#64748b"/>')
        parts.append(svg_text(px, chart_y + chart_h + 25, str(tick), 13, text_anchor="middle", fill="#64748b"))
    parts.append(f'<line x1="{chart_x}" y1="{chart_y}" x2="{chart_x}" y2="{chart_y + chart_h}" stroke="#334155"/>')  # 纵轴
    parts.append(f'<line x1="{chart_x}" y1="{chart_y + chart_h}" x2="{chart_x + chart_w}" y2="{chart_y + chart_h}" stroke="#334155"/>')  # 横轴
    parts.append(svg_text(chart_x + chart_w / 2, chart_y + chart_h + 52, "k", 18, text_anchor="middle", font_style="italic", fill="#334155"))  # x 轴标题：局数 k
    parts.append(svg_text(28, chart_y + chart_h / 2, "R̄", 19, text_anchor="middle", font_style="italic", fill="#334155", transform=f"rotate(-90 28 {chart_y + chart_h / 2})"))  # y 轴标题（旋转）

    for result, color in zip(schedule_results, colors):    # 逐条绘制平滑曲线
        aggregate = result["aggregate"]
        smooth = moving_average(aggregate["reward_mean"], 20)  # 20 窗口滑动平均去毛刺
        parts.append(
            f'<polyline points="{line_points(smooth, chart_x, chart_y, chart_w, chart_h, y_min, y_max)}" '
            f'fill="none" stroke="{color}" stroke-width="3"/>'
        )

    card_x = 710                                            # 图例起始横坐标
    legend_labels = ("ε: 1.00 → 0.05", "ε = 0.05", "ε = 0.30")  # 三种调度图例
    for index, (result, color) in enumerate(zip(schedule_results, colors)):
        y = 78 + index * 34
        parts.append(f'<line x1="{card_x}" y1="{y}" x2="{card_x + 32}" y2="{y}" stroke="{color}" stroke-width="4"/>')
        parts.append(svg_text(card_x + 43, y + 5, legend_labels[index], 15, font_weight="600", fill="#0f172a"))
    parts.append('</g></svg>')
    path.write_text("".join(parts), encoding="utf-8")


def serializable_values(values: dict[State, float]) -> list[list[float]]:
    """把以坐标为键的价值表转成二维列表，便于写入 JSON。"""
    return [[values[(row, col)] for col in range(GRID_SIZE)] for row in range(GRID_SIZE)]


def copy_assets(source_dir: Path, assets_dir: Path | None) -> None:
    """若指定了 --assets-dir，则把三张 SVG 配图额外复制一份到该目录。"""
    if assets_dir is None:
        return
    assets_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        "gridworld-environment.svg",
        "gridworld-value-iteration.svg",
        "gridworld-q-learning.svg",
    ):
        (assets_dir / filename).write_bytes((source_dir / filename).read_bytes())  # 原样按字节复制


def main() -> None:
    """主流程：求标准答案 -> 训练对比 -> 出图出表，并用断言做可复现性自检。"""

    # 接收命令参数
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/value-experiment"))  # 产物目录
    parser.add_argument("--assets-dir", type=Path)                                           # 可选配图目录
    args = parser.parse_args()  # 解析参数
    args.output_dir.mkdir(parents=True, exist_ok=True)  # 安全创建目录

    # 任何破坏最优策略的改动都会被assert立刻捕获。运行代码后看到结果0.728537，需要人工看文档是不是对的，断言把复现标准内嵌到了代码本身，不需要看文档。
    values, history = value_iteration()              # 价值迭代求“标准答案”
    assert abs(values[START] - 0.728537125) < 1e-9   # 自检：起点最优价值应为理论真值
    assert len(history) - 1 == 7                     # 自检：恰好 7 轮扫描收敛

    # linear_epsilon直接传入自己，因为它自己就是Callable[[int], float]类型；constant_epsilon需要运行，返回一个Callable[[int], float]类型的函数。
    schedules = [                                    # 三种 ε 探索调度并列对比
        ("ε: 1.00 → 0.05", linear_epsilon),
        ("固定 ε = 0.05", constant_epsilon(0.05)),
        ("固定 ε = 0.30", constant_epsilon(0.30)),
    ]

    # 3种epsilon，1种epsilon对应30个随机数，1个随机数对应500局。
    # schedule_results是真正的所有结果
    schedule_results = [run_schedule(name, schedule) for name, schedule in schedules]  # 列表推导式
    assert all(result["success_rate"] == 1.0 for result in schedule_results)      # 自检：三种探索率都能学到最优策略
    assert all(result["evaluation_steps"] == 6.0 for result in schedule_results)   # 自检：贪心最短路径均为 6 步

    render_environment_svg(args.output_dir / "gridworld-environment.svg")         # 出图
    render_value_svg(history, values, args.output_dir / "gridworld-value-iteration.svg")
    render_learning_svg(schedule_results, args.output_dir / "gridworld-q-learning.svg")

    baseline = schedule_results[0]                   # 以线性衰减调度作为学习曲线 CSV 的基准（就是第一种epsilon：linear_epsilon）
    with (args.output_dir / "learning_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "reward_mean", "reward_std", "steps_mean"])  # 表头
        aggregate = baseline["aggregate"]
        for episode in range(EPISODES):
            writer.writerow([
                episode + 1,
                f"{aggregate['reward_mean'][episode]:.6f}",  # 逐局奖励均值
                f"{aggregate['reward_std'][episode]:.6f}",   # 逐局奖励标准差
                f"{aggregate['step_mean'][episode]:.6f}",    # 逐局步数均值
            ])

    results = {                                      # 汇总全部实验结果写入 JSON
        "environment": {                             # 环境超参
            "grid_size": GRID_SIZE,
            "start": START,
            "trap": TRAP,
            "goal": GOAL,
            "step_reward": STEP_REWARD,
            "trap_reward": TRAP_REWARD,
            "goal_reward": GOAL_REWARD,
            "gamma": GAMMA,
        },
        "value_iteration": {                         # 价值迭代结果
            "converged_sweeps": len(history) - 1,
            "values": serializable_values(values),   # 收敛价值表 V*
            "snapshots": {                           # 代表性轮次的价值快照
                str(sweep): serializable_values(history[sweep])
                for sweep in [0, 1, 3, min(6, len(history) - 1)]
            },
            "optimal_policy": {                      # 最优策略 π*（用箭头符号表示）
                f"{state[0]},{state[1]}": [ARROWS[action] for action in optimal_actions(values, state)]
                for state in all_states() if state not in TERMINALS
            },
        },
        "q_learning": {                              # Q-Learning 训练与评估结果
            "episodes": EPISODES,
            "seeds": N_SEEDS,
            "alpha": ALPHA,
            "schedules": [
                {
                    "name": result["name"],
                    "last_100_reward": result["last_100_reward"],
                    "success_rate": result["success_rate"],
                    "evaluation_steps": result["evaluation_steps"],
                    "evaluation_reward": result["evaluation_reward"],
                }
                for result in schedule_results
            ],
        },
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    copy_assets(args.output_dir, args.assets_dir)    # 可选：复制配图到 assets-dir

    print(f"Value iteration converged after {len(history) - 1} sweeps")  # 控制台打印收敛信息
    print(f"V*(0,0) = {values[START]:.6f}")
    for result in schedule_results:
        print(
            f"{result['name']}: last-100-episode reward={result['last_100_reward']:.3f}, "
            f"greedy success rate={result['success_rate'] * 100:.0f}%, "
            f"greedy steps={result['evaluation_steps']:.1f}"
        )
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":        # 仅在直接运行本文件时执行主流程（被 import 时不执行）
    main()