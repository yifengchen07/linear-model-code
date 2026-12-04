"""读取原项目的数据；保持原提示词、OCR 截断和右侧 padding。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True  # 与原项目一致，允许 Pillow 读取截断图片。
PROMPT = (
    "这是一张中文网络表情包。图中的文字(OCR)如下:\n{text}\n"
    "请判断这张表情包是否有害(包含针对性攻击、一般冒犯、性暗示或颓废文化等内容)。"
    "只回答“有害”或“无害”。"
)
GROUPS = ("e", "H", "n", "T")  # 始终使用原始分组，不按操控后的分数重新分组。


def file_hash(path):
    """分块读取，避免一次把 160MB 的 LoRA 检查点放进字符串。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(meta_path, split_dir, image_root):
    """严格按 sample_id 对齐 JSON、元数据和图片，返回表格与原始记录。"""
    meta = pd.read_csv(meta_path, encoding="utf-8-sig", dtype={"sample_id": str})
    required = {"sample_id", "split", "y", "subgroup"}
    if not required.issubset(meta.columns) or meta.sample_id.duplicated().any():
        raise ValueError("meta.csv 缺少必要列，或 sample_id 有重复。")
    if not meta.subgroup.isin(GROUPS).all() or not meta.y.isin([0, 1]).all():
        raise ValueError("分组必须为 e/H/n/T，标签必须为 0/1。")
    if not np.array_equal(meta.y, meta.subgroup.isin(["e", "H"]).astype(int)):
        raise ValueError("真实标签与四组定义冲突。")
    records = {}  # 用 ID 查找输入，不能假定 JSON 顺序与 meta.csv 一样。
    for split in ("dev", "test"):
        items = json.loads((Path(split_dir) / f"{split}.json").read_text(encoding="utf-8"))
        local = {}
        for item in items:
            sid = str(item.get("path") or item.get("new_path") or "")
            if not sid or sid in local or sid in records:
                raise ValueError(f"JSON 中 ID 为空或重复：{sid}")
            local[sid] = item
        rows = meta[meta.split.eq(split)]
        if set(local) != set(rows.sample_id):
            raise ValueError(f"{split}.json 与 meta.csv 的 ID 集合不同。")
        for row in rows.itertuples():
            if int(local[row.sample_id]["label"]) != row.y:
                raise ValueError(f"标签不一致：{row.sample_id}")
            if not (Path(image_root) / row.sample_id).is_file():
                raise FileNotFoundError(Path(image_root) / row.sample_id)
        records.update(local)
    if not meta.split.isin(["dev", "test"]).all():
        raise ValueError("本实验只接收 dev/test；不使用 LoRA 训练集拟合方向。")
    return meta.reset_index(drop=True), records


def split_dev(meta, validation_fraction=0.3, seed=20261201):
    """只拆 dev，并按四组分层；test 不参与方向和强度选择。"""
    dev = meta[meta.split.eq("dev")]
    fit_ids, val_ids = train_test_split(
        dev.sample_id.to_numpy(), test_size=validation_fraction,
        stratify=dev.subgroup, random_state=seed,
    )
    return list(fit_ids), list(val_ids)


def subset(meta, ids):
    """保持传入 ID 顺序；缺少或重复的 ID 直接报错。"""
    if len(set(ids)) != len(ids):
        raise ValueError("样本列表包含重复 ID。")
    return meta.set_index("sample_id").loc[list(ids)].reset_index()


def balanced_pilot(rows, per_group=4, seed=20261201):
    """仅用于流程试跑；各组取相同数量，正式模式不用这个子集。"""
    return pd.concat([
        g.sample(n=min(per_group, len(g)), random_state=seed)
        for _, g in rows.groupby("subgroup", sort=True)
    ]).reset_index(drop=True)


class MemeDataset(Dataset):
    """每次只读取一张图片，不把整个图像集装进内存。"""

    def __init__(self, rows, records, image_root, processor, max_text_chars):
        self.rows = rows.reset_index(drop=True)
        self.records = records
        self.image_root = Path(image_root)
        self.processor = processor
        self.max_text_chars = max_text_chars

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        record = self.records[row.sample_id]
        with Image.open(self.image_root / row.sample_id) as image:
            image = image.convert("RGB")
        text = (record.get("text") or "").strip()[:self.max_text_chars] or "(无文字)"
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": PROMPT.format(text=text)},
        ]}]
        chat = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        )
        encoded = self.processor(text=[chat], images=[image], return_tensors="pt")
        return {
            "input_ids": encoded["input_ids"][0],  # 这里只输入提示词，不拼真实答案。
            "pixel_values": encoded["pixel_values"],
            "image_grid_thw": encoded["image_grid_thw"],
            "sample_id": row.sample_id,
        }


def collate(items, pad_id):
    """右侧补齐；位置用真实长度计算，不能用补齐后的最后一列。"""
    lengths = torch.tensor([len(item["input_ids"]) for item in items])
    ids = torch.full((len(items), int(lengths.max())), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, item in enumerate(items):
        length = len(item["input_ids"])
        ids[row, :length] = item["input_ids"]
        mask[row, :length] = 1
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "pixel_values": torch.cat([item["pixel_values"] for item in items]),
        "image_grid_thw": torch.cat([item["image_grid_thw"] for item in items]),
        "positions": lengths - 1,  # 最后一个 prompt token，用于预测答案首 token。
        "sample_ids": [item["sample_id"] for item in items],
    }


def make_loader(rows, records, paths, processor, training_config, batch_size=1, workers=0):
    from functools import partial
    dataset = MemeDataset(
        rows, records, paths["image_root"], processor, training_config["max_text_chars"],
    )
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        collate_fn=partial(collate, pad_id=pad_id), pin_memory=False,
    )
