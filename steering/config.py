"""路径和复核参数集中在这里；换电脑时先改 PROJECT。"""
from pathlib import Path

PROJECT = Path("/Users/chan/Desktop/大学科研/线性模型的本基子课题")
WORK = Path(__file__).resolve().parent
DOCUMENT = PROJECT / "第二批/线性操控_正式汇报逻辑与证据.md"
EXPERIMENTS = {24: PROJECT / "第二批/pb_gradient_exp",
               8: PROJECT / "第二批/pb_exp_str8"}
META = PROJECT / "原始数据/meta.csv"
HIDDEN = PROJECT / "原始数据/outputs_hidden/Lora_seed42"
OLD_ANALYSIS = PROJECT / "第二批/第8与24层对照分析/证据与图"
OUTPUT = WORK / "outputs"
FIGURES = WORK / "figure"
REPEATS = 10000  # 与原报告一致；核对原区间时不要改小。
SEED = 20261201
PROBE_SEED = 20261202
GROUPS = ["H", "T", "e", "n"]
CONDITION_NAMES = {
    "baseline": "原LoRA", "selected_add": "探针方向加法",
    "reverse_add": "反向探针加法", "selected_erase": "探针方向擦除",
    "alternative_mean_difference": "均值差方向加法",
    "baseline_threshold_only": "仅调整分类阈值",
}
for i in range(3):
    CONDITION_NAMES[f"random_{i}_add"] = f"随机方向{i}加法"
    CONDITION_NAMES[f"random_{i}_erase"] = f"随机方向{i}擦除"
