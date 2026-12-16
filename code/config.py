"""所有路径集中在这里。换电脑时只改 PROJECT 一行。"""

from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parent
PROJECT = REPO.parent.parent  # 即“线性模型的本基子课题”目录

RAW = PROJECT / "原始数据"
META = RAW / "meta.csv"
HIDDEN = RAW / "outputs_hidden"

FIRST = PROJECT / "第一批成果"
SECOND = PROJECT / "第二批"
STEERING_EXP24 = SECOND / "pb_gradient_exp"

PROBE_RESULTS = Path('probe/20261106cyf结果')
MEMBER4_ZIP = Path('probe/交付成果/成员4_可复现代码与实验结果.zip')
STEERING_OUTPUTS = REPO / "steering" / "outputs"
STEERING_NPZ = STEERING_EXP24 / "机制分析" / "directions_for_analysis.npz"

SEED = 20261201        # 操控实验与配对 bootstrap
PROBE_SEED = 20261202  # 直接探针与原输出的配对 bootstrap
PROBE_LAYERS = (4, 8, 12, 16, 20, 24, 28)
PROBE_DIMS = (64, 128)
GROUPS = ("e", "H", "n", "T")
