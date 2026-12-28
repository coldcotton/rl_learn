
"""
在常见的「离散动作」Gymnasium 强化学习环境中训练一个 DQN（深度 Q 网络）智能体。
本脚本是「第 4 章 DQN 实验」的配套实操代码，覆盖 DQN 通常作为首选算法的任务：
经典控制（Classic Control）与离散化的 Box2D 环境，例如 CartPole（倒立摆）、
MountainCar（登山车）、Acrobot（双连杆）和 LunarLander（月球着陆器）。

调用示例：
    python code/chapter04_dqn/dqn_gym_sb3.py --env-id CartPole-v1 --total-timesteps 100000
    python code/chapter04_dqn/dqn_gym_sb3.py --env-id MountainCar-v0 --total-timesteps 300000
    python code/chapter04_dqn/dqn_gym_sb3.py --env-id LunarLander-v3 --total-timesteps 500000
"""

from __future__ import annotations  # 3.10后应该默认有了

# 标准库
import argparse      # 解析命令行参数
import csv           # 读写 CSV 表格文件，这里用于把每次评估的指标落盘成训练曲线数据
import json          # 序列化/反序列化 JSON，用于输出本次训练结果的 summary.json
import sys           # 访问解释器底层对象，这里把 sys.stdout 传给日志器（输出到终端）
from pathlib import Path  # 跨平台的「文件路径」面向对象封装，比 os.path 更好用
from typing import Any    # 提供类型注解用的特殊标记 Any（任意类型），配合注解可读性

# 第三方库导入：强化学习训练栈
import gymnasium as gym   # Gymnasium：RL 标准环境接口库（gym 的官方后继）
import numpy as np        # 数值计算库，用于求均值/标准差、构造数组
from stable_baselines3 import DQN  # SB3：主流 RL 算法库，这里取 DQN 算法实现
# SB3 的回调系统：BaseCallback 是所有自定义回调的基类；CallbackList 把多个回调打包；
# CheckpointCallback 定期保存模型；EvalCallback 定期在独立环境上评估智能体。
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env   # 便捷函数：一次性创建向量化训练环境
from stable_baselines3.common.evaluation import evaluate_policy  # 训练结束后做最终评估的函数
from stable_baselines3.common.logger import HumanOutputFormat  # 把日志以人类可读表格打到终端
from stable_baselines3.common.monitor import Monitor           # 包装环境、自动统计 episode 回报/长度


def patch_swanlab_cpu_count() -> None:
    """规避在受限沙箱中 psutil.cpu_count() 可能返回 None 导致的崩溃。

    SwanLab（一个实验追踪/可视化平台）在初始化时会调用 psutil.cpu_count() 读取
    CPU 核数；某些隔离容器 / 沙箱环境里该调用返回 None（拿不到核数），后续算术
    运算就会抛 TypeError。本函数用「猴子补丁」把 cpu_count 替换成安全版本，
    当返回 None 时强制兜底为 1。
    """
    # 语法（6）：try/except。psutil 可能没安装，导入失败就静默跳过、不做任何修补。
    # except Exception 捕获「所有非系统退出类异常」，比裸 except 更规范。
    try:
        import psutil
    except Exception:
        return  # 提前返回（guard clause 卫语句），后面逻辑仅在导入成功时执行

    # 语法（7）：函数是一等公民。先把「原始方法」保存到局部变量，保留对它的引用，
    # 稍后在替换版本里仍可调用原逻辑，避免无限递归。
    original_cpu_count = psutil.cpu_count

    # 在函数内部再定义一个函数（闭包）：safe_cpu_count 捕获了外层的 original_cpu_count。
    # 参数 logical: bool = True 带类型注解与默认值，保持与原 API 签名一致。
    def safe_cpu_count(logical: bool = True):
        count = original_cpu_count(logical=logical)        # 调用原实现
        # 语法（8）：条件表达式（三元）：count 为 None 时返回 1，否则返回原值。
        return 1 if count is None else count

    # 把模块属性 psutil.cpu_count「替换」为安全版本——这就是「猴子补丁(monkey patch)」，
    # 即运行时动态修改已导入模块的行为。
    psutil.cpu_count = safe_cpu_count


def maybe_make_swanlab_callback(args: argparse.Namespace):
    """按需创建 SwanLab 实验追踪回调；若用户禁用或库不可用则返回 None。

    语法：返回类型未显式注解（可为 SwanLabCallback 或 None）。前缀 maybe_ 是命名约定，
    表示「可能创建、也可能返回空」，调用方需自行判空。
    """
    # args.no_swanlab 是命令行 --no-swanlab 开关（store_true：带则 True，不带则 False）。
    if args.no_swanlab:
        return None

    # 先打补丁，保证 SwanLab 初始化时读 CPU 数不会崩。
    patch_swanlab_cpu_count()
    # 语法（6）：except Exception as exc —— 把异常对象绑定到变量 exc，便于打印诊断信息。
    try:
        from swanlab.integration.sb3 import SwanLabCallback
    except Exception as exc:
        # 语法（8）：f-string，把 exc 文本嵌入；缺库时优雅降级，不影响主训练流程。
        print(f"SwanLab unavailable, continuing without it: {exc}")
        return None

    # 创建回调。语法（8）：experiment_name 这里用了 or 短路——
    # 若 --swanlab-run-name 为 None（未指定），or 右侧的 f-string 默认名生效。
    return SwanLabCallback(
        project=args.swanlab_project,
        experiment_name=args.swanlab_run_name or f"DQN-{args.env_id}-seed{args.seed}",
        mode=args.swanlab_mode,
    )


class EvaluationCsvCallback(EvalCallback):
    """继承 SB3 的 EvalCallback，在「定期评估」的基础上，额外把每次评估结果写入 CSV。

    语法：class 子类名(父类名) 表示继承。重写 _on_step 即可在父类评估逻辑后追加自定义动作。
    方法名以单下划线 _ 开头是「受保护/内部方法」的命名约定（非强制私有，仅提示外部勿直接调用）。
    """

    def __init__(self, *args: Any, csv_path: Path, **kwargs: Any):
        # 语法（2）：*args / **kwargs 透传参数。
        #   *args 收集所有「位置参数」成元组，**kwargs 收集所有「关键字参数」成字典，
        #   这样无需逐个声明 EvalCallback 的全部构造参数即可「原样转发」给父类，
        #   同时我们自己额外要求一个必填关键字参数 csv_path（放在 *args 之后，
        #   因此它只能以关键字形式传入，调用处写 csv_path=...）。
        # 语法（9）：super().__init__(...) 调用父类构造，完成 EvalCallback 自身的初始化。
        super().__init__(*args, **kwargs)
        self.csv_path = csv_path
        # 语法（4）：Path 对象的链式调用。csv_path.parent 取所在目录，
        # mkdir(parents=True, exist_ok=True) 递归建目录且目录已存在时不报错。
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        # 语法（4）：with 上下文管理器，文件用完自动关闭。
        #   open("w", ...) 写模式（覆盖创建）；newline="" 是 csv 模块官方推荐写法，
        #   防止在 Windows 上写出多余空行；encoding="utf-8" 显式指定编码。
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)  # 创建 CSV 行写入器
            # writerow 接收一个可迭代对象，把各元素作为一行的各列。这里写表头。
            writer.writerow(["timesteps", "mean_reward", "std_reward", "mean_ep_length", "std_ep_length"])

    def _on_step(self) -> bool:
        # 语法：-> bool 返回类型注解。SB3 回调约定：_on_step 返回 True 继续训练，False 提前终止。
        # 先调用父类的 _on_step 完成真正的「评估」动作（它会填充 evaluations_results 等属性）。
        continue_training = super()._on_step()
        # 判断是否「刚刚触发了一次评估」：
        #   eval_freq>0 启用定期评估；n_calls % eval_freq == 0 表示当前调用次数正好是评估周期整数倍；
        #   evaluations_results 非空说明已有结果。  语法：and 短路链式条件。
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0 and self.evaluations_results:
            # 语法（5）：[-1] 取列表最后一个元素（最近一次评估的所有 episode 回报），
            # np.array(..., dtype=float) 转成浮点 ndarray 以便向量化统计。
            rewards = np.array(self.evaluations_results[-1], dtype=float)
            lengths = np.array(self.evaluations_length[-1], dtype=float)
            # 语法（4）："a" 追加模式，把这一行评估指标续写到同一个 CSV。
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.num_timesteps,        # 当前已进行的总环境步数（作横轴）
                    float(rewards.mean()),     # 本轮评估的「平均回报」
                    float(rewards.std()),      # 回报的标准差（衡量波动）
                    float(lengths.mean()),     # 平均 episode 长度
                    float(lengths.std()),      # episode 长度标准差
                ])
        return continue_training  # 把父类「是否继续训练」的决定透传回去


class SwanLabEvalCallback(BaseCallback):
    """独立回调：读取评估 CSV 的最新一行，把评估指标补登到 SwanLab。

    存在理由：SB3 的 SwanLab 集成主要追踪「训练过程」指标，对「定期评估」的
    曲线覆盖不一定完整。本回调以磁盘上的 CSV 为单一事实源，保证评估曲线也被记录。
    """

    def __init__(self, eval_csv_path: Path):
        super().__init__()  # 语法（9）：调用 BaseCallback 构造完成初始化
        self.eval_csv_path = eval_csv_path
        self.last_logged_step = -1  # 记录「上次已上报的步数」，防止同一行重复上报；-1 是「尚无」哨兵值
        self.swanlab = None         # 先占位，稍后在训练开始时再尝试导入真实模块

    def _on_training_start(self) -> None:
        # SB3 生命周期钩子：训练开始时自动调用一次。语法（6）：导入失败则置 None，后续跳过。
        try:
            import swanlab
            self.swanlab = swanlab
        except Exception:
            self.swanlab = None

    def _on_step(self) -> bool:
        # 若 SwanLab 不可用或 CSV 还没生成，直接返回 True 继续训练（不做任何事）。
        if self.swanlab is None or not self.eval_csv_path.exists():
            return True
        # 语法（6）：OSError 是文件读写错误的基类；读取失败时安全跳过本步。
        try:
            # 语法（5）：csv.DictReader 把每行读成「列名->值」的字典；
            # list(...) 把可迭代的 reader 立即物化为列表，便于取 [-1] 最后一行。
            rows = list(csv.DictReader(self.eval_csv_path.open("r", encoding="utf-8")))
        except OSError:
            return True
        if not rows:  # 空 CSV（还没写入数据行）则跳过
            return True
        row = rows[-1]  # 取最新一次评估结果
        # 先把 timesteps 当浮点解析再转 int：兼容 CSV 里可能写成 "10000.0" 的情况。
        step = int(float(row["timesteps"]))
        if step <= self.last_logged_step:  # 去重：这一行已上报过就不再报
            return True
        self.last_logged_step = step       # 更新「已上报步数」游标
        # 把评估指标以 eval/ 命名空间记入 SwanLab，并用 step 对齐横轴。
        self.swanlab.log(
            {
                "eval/mean_reward": float(row["mean_reward"]),
                "eval/std_reward": float(row["std_reward"]),
                "eval/mean_ep_length": float(row["mean_ep_length"]),
            },
            step=step,
        )
        return True


class RestoreStdoutLog(BaseCallback):
    """恢复 SB3 默认输出到终端的「滚动进度表格」，因为 SwanLabCallback 会把它移除。

    背景：SwanLabCallback._init_callback() 调用 self.model.set_logger(...)，用仅含
    SwanLab 的日志器替换掉 SB3 默认 logger，从而丢弃了把 verbose=1 进度表打到终端的
    HumanOutputFormat。本回调在替换之后「再补回」一个 stdout 输出格式，使终端表格重现，
    且不影响 SwanLab 自身的记录。注意：必须把本回调放在 SwanLabCallback 之后。
    """

    def _init_callback(self) -> None:
        # 语法（4）：链式取属性 + append 修改列表。
        # self.model.logger.output_formats 是「输出格式」列表，这里追加一个把日志写向
        # sys.stdout（标准输出/终端）的 HumanOutputFormat 实例。
        self.model.logger.output_formats.append(HumanOutputFormat(sys.stdout))

    def _on_step(self) -> bool:
        return True  # 本回调只在初始化时做事，每步返回 True 表示不干预训练


def save_eval_plot(csv_path: Path, output_path: Path, title: str) -> None:
    """把评估 CSV 读取出来，绘制「评估平均回报随训练步数变化」的曲线图并保存为 PNG。"""
    if not csv_path.exists():   # 没有评估数据文件就直接返回，避免报错
        return
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    if not rows:                # 文件为空也直接返回
        return

    # matplotlib 后端：Agg 是「无窗口」后端，适合服务器/无显示环境，只把图存文件。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 语法（5）：列表推导式 + 生成器，把 CSV 各行某列转成 float，再汇总为 numpy 数组。
    timesteps = np.array([float(r["timesteps"]) for r in rows])
    mean_rewards = np.array([float(r["mean_reward"]) for r in rows])
    std_rewards = np.array([float(r["std_reward"]) for r in rows])

    output_path.parent.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在
    plt.style.use("seaborn-v0_8-whitegrid")  # 套用一种带白底网格的成熟配色风格
    fig, ax = plt.subplots(figsize=(8.5, 4.8))  # 创建画布 fig 与坐标轴 ax，指定英寸尺寸
    # 画主曲线：颜色用十六进制 #2563EB，线宽 2.4，每个点画圆点标记、大小 4。
    ax.plot(timesteps, mean_rewards, color="#2563EB", linewidth=2.4, marker="o", markersize=4)
    # fill_between：在「均值-标准差」与「均值+标准差」之间填充半透明色带，直观展示波动区间。
    ax.fill_between(timesteps, mean_rewards - std_rewards, mean_rewards + std_rewards,
                    color="#93C5FD", alpha=0.28)  # alpha 透明度（0 全透明, 1 不透明）
    ax.set_title(title)
    ax.set_xlabel("Environment steps")          # 横轴标签
    ax.set_ylabel("Evaluation mean reward")     # 纵轴标签
    ax.grid(True, alpha=0.3)                    # 显示淡网格线
    fig.tight_layout()                          # 自动收紧布局，防止标签被裁切
    fig.savefig(output_path, dpi=160)           # 按 160 DPI 分辨率保存为 PNG
    plt.close(fig)                              # 关闭图形释放内存（批量绘图时的良好习惯）


def write_summary(path: Path, data: dict[str, Any]) -> None:
    """把本次训练的关键结果序列化为格式化的 JSON 文件。

    语法（2）：dict[str, Any] 是「键为 str、值为任意类型」的字典类型注解。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # 语法：Path.write_text 一行写文件。json.dumps 负责把 dict 转字符串：
    #   ensure_ascii=False 让中文按原样写（不转义成 \uXXXX）；indent=2 缩进两格便于阅读。
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """定义并解析所有命令行参数，返回一个把参数存成属性的 Namespace 对象。

    语法：返回类型 argparse.Namespace —— argparse 解析后得到一个对象，参数名变成属性，
    例如 --env-id 会变成 args.env_id（连字符自动转为下划线）。
    """
    parser = argparse.ArgumentParser(description="Train SB3 DQN on a discrete Gymnasium task.")
    # 每个 add_argument 声明一个参数：type 指定解析后的类型，default 给默认值。
    parser.add_argument("--env-id", type=str, default="CartPole-v1")            # 环境 ID
    parser.add_argument("--total-timesteps", type=int, default=100_000)         # 训练总步数；语法（9）下划线仅作千分位分隔，100_000==100000
    parser.add_argument("--learning-starts", type=int, default=1_000)           # 攒够多少条经验后才开始学习
    parser.add_argument("--buffer-size", type=int, default=100_000)             # 经验回放缓冲区容量
    parser.add_argument("--batch-size", type=int, default=64)                   # 每次学习的 minibatch 大小
    parser.add_argument("--train-freq", type=int, default=4)                    # 每交互多少步做一次梯度更新
    parser.add_argument("--gradient-steps", type=int, default=1)                # 每次训练时执行多少步梯度下降
    parser.add_argument("--target-update-interval", type=int, default=1_000)    # 目标网络多少步同步一次
    parser.add_argument("--learning-rate", type=float, default=1e-3)            # 学习率（1e-3 即 0.001，科学计数法 float）
    parser.add_argument("--gamma", type=float, default=0.99)                    # 折扣因子（未来奖励的权重衰减）
    parser.add_argument("--exploration-fraction", type=float, default=0.2)      # 前多少比例的时间用于 ε 衰减探索
    parser.add_argument("--exploration-final-eps", type=float, default=0.05)    # 探索率最终下界
    parser.add_argument("--eval-freq", type=int, default=10_000)                # 每隔多少步评估一次
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)          # 每隔多少步保存一次检查点
    parser.add_argument("--eval-episodes", type=int, default=10)                # 每次评估跑多少个 episode
    parser.add_argument("--seed", type=int, default=0)                          # 随机种子，保证实验可复现
    # action="store_true"：这是一个「开关型」参数，命令行带它即为 True，不带默认 False。
    parser.add_argument("--progress-bar", action="store_true")                  # 是否显示 tqdm 进度条
    # type=Path：argparse 会把字符串直接构造成 pathlib.Path 对象。
    parser.add_argument("--log-dir", type=Path, default=Path("output/dqn_gym")) # 输出根目录
    parser.add_argument("--no-swanlab", action="store_true")                    # 关闭 SwanLab 追踪
    parser.add_argument("--swanlab-project", type=str, default="hands-on-modern-rl-dqn")  # SwanLab 项目名
    parser.add_argument("--swanlab-run-name", type=str, default=None)           # 本次实验名（默认 None，稍后用 or 生成默认名）
    parser.add_argument("--swanlab-mode", type=str, default="local")            # SwanLab 运行模式（local/cloud/offline 等）
    return parser.parse_args()  # 读取并解析 sys.argv，返回 Namespace


def ensure_discrete_action_space(env_id: str) -> None:
    """前置校验：确认目标环境的动作空间是离散的，否则直接退出程序。

    语法（2）：-> None 表示「本函数无返回值」，仅用于做检查/触发副作用。
    """
    env = gym.make(env_id)  # 创建环境实例以查看其属性
    # 语法（6）：try/finally —— 无论校验是否通过、是否抛异常，finally 里的 env.close()
    # 都会执行，确保资源被释放（这是「清理保证」的标准写法）。
    try:
        # isinstance(obj, Class) 判断对象类型。SB3 的 DQN 只支持 Discrete 动作空间。
        if not isinstance(env.action_space, gym.spaces.Discrete):
            # SystemExit 是「终止解释器」的专用异常；raise SystemExit(消息) 会打印消息并以非零码退出。
            raise SystemExit(
                f"{env_id} has action space {env.action_space}. "
                "DQN in Stable-Baselines3 requires gymnasium.spaces.Discrete."
            )
    finally:
        env.close()


def main() -> None:
    """程序主流程：解析参数 -> 建环境 -> 建模型 -> 配回调 -> 训练 -> 保存与评估 -> 出图出摘要。"""
    args = parse_args()
    ensure_discrete_action_space(args.env_id)  # 先做动作空间合法性校验

    # 语法（4）：Path 用 / 运算符拼接路径（Path("a")/"b" -> a/b），等价于 os.path.join 但更简洁。
    run_dir = args.log_dir / args.env_id          # 每个环境一个独立子目录
    run_dir.mkdir(parents=True, exist_ok=True)

    # 创建「训练环境」。make_vec_env 会包装成 VecEnv（向量化环境接口，即便 n_envs=1 也统一形式）。
    #   monitor_dir：让 SB3 自动用 Monitor 记录每个 episode 的回报/长度并落盘。
    env = make_vec_env(args.env_id, n_envs=1, seed=args.seed, monitor_dir=str(run_dir / "monitor"))
    # 创建「评估环境」：单独一个用 Monitor 包装的环境，避免评估数据混入训练统计。
    eval_env = Monitor(gym.make(args.env_id))

    # 实例化 DQN 模型。"MlpPolicy" 表示用多层感知机（全连接网络）作为策略/价值网络。
    # 其余关键字参数把命令行里调好的超参逐个传入，便于做超参实验。
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        gamma=args.gamma,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        target_update_interval=args.target_update_interval,
        exploration_fraction=args.exploration_fraction,
        exploration_final_eps=args.exploration_final_eps,
        tensorboard_log=str(run_dir / "tb"),  # 同时输出 TensorBoard 日志目录
        seed=args.seed,
        verbose=1,  # 1=在终端打印进度表格（正是后面 RestoreStdoutLog 想恢复的东西）
    )

    # 检查点回调：每隔 checkpoint_freq 步保存模型权重（含优化器/经验回放缓冲）。
    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(run_dir / "checkpoints"),
        name_prefix=f"dqn_{args.env_id}",   # 语法（8）：f-string 生成文件名前缀
        save_replay_buffer=True,            # 连经验回放一起存，便于断点续训
    )
    eval_csv_path = run_dir / "eval" / "eval_metrics.csv"  # 评估指标 CSV 的目标路径
    # 我们自定义的评估回调：继承 EvalCallback，会写 CSV，并在 best 目录保存「历史最佳模型」。
    eval_callback = EvaluationCsvCallback(
        eval_env,                                   # 第一个位置参数是评估环境（父类要求）
        best_model_save_path=str(run_dir / "best"), # 保存评估表现最好的模型
        log_path=str(run_dir / "eval"),
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,                         # 评估时按最优动作（不再随机探索）
        csv_path=eval_csv_path,                     # 我们额外定义的关键字参数
    )
    # 基础回调列表（顺序即执行顺序）。
    callbacks = [checkpoint_callback, eval_callback]
    # 尝试构建 SwanLab 回调；若可用则连同「恢复终端日志」「补登评估曲线」一起加入。
    swanlab_callback = maybe_make_swanlab_callback(args)
    if swanlab_callback is not None:
        callbacks.append(swanlab_callback)          # SwanLab 训练指标追踪
        callbacks.append(RestoreStdoutLog())        # 放在 SwanLab 之后，把终端表格补回来
        callbacks.append(SwanLabEvalCallback(eval_csv_path))  # 把评估 CSV 同步到 SwanLab

    # 开始训练。callback=CallbackList(callbacks) 把多个回调聚合成一个统一调度。
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=args.progress_bar,
    )

    # 训练结束：保存最终模型权重。
    model.save(run_dir / "final_model")
    # 语法（9）：元组解包（multiple assignment）。evaluate_policy 返回 (均值, 标准差) 两个值，
    # 一次性赋给 mean_reward, std_reward。
    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
    )
    # 语法（8）：f-string + 浮点格式化 :.2f（保留两位小数）+ 打印最终评估结论。
    print(f"Evaluation over {args.eval_episodes} episodes: {mean_reward:.2f} +/- {std_reward:.2f}")

    # 绘制并保存评估曲线图。
    plot_path = run_dir / "eval" / "eval_curve.png"
    save_eval_plot(eval_csv_path, plot_path, f"{args.env_id} DQN evaluation")
    # 写出本次训练汇总 JSON。
    write_summary(
        run_dir / "summary.json",
        {
            "env_id": args.env_id,
            "total_timesteps": args.total_timesteps,
            "seed": args.seed,
            "mean_reward": float(mean_reward),   # 转成原生 float，确保 JSON 可序列化
            "std_reward": float(std_reward),
            "eval_csv": str(eval_csv_path),      # Path 对象转字符串写入 JSON
            "eval_curve": str(plot_path),
            # 语法（8）：三元 + 判空——若关闭 SwanLab 则记 None，否则记配置值。
            "swanlab_project": None if args.no_swanlab else args.swanlab_project,
            "swanlab_mode": None if args.no_swanlab else args.swanlab_mode,
        },
    )
    # 提示关键产物的位置，便于用户后续查看。
    print(f"Evaluation CSV: {eval_csv_path}")
    print(f"Evaluation curve: {plot_path}")

    # 训练/评估结束后，关闭两个环境实例释放底层资源。
    env.close()
    eval_env.close()


# 语法（10）：__name__ 是每个模块的内置变量。直接运行本文件时 __name__ == "__main__" 为真，
# 于是执行 main()；而当它被其它文件 import 时 __name__ 是模块名、不会自动跑训练。
# 这是 Python 区分「作为脚本运行」与「作为库导入」的标准入口守卫写法。
if __name__ == "__main__":
    main()