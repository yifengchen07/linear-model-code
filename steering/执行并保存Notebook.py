"""按顺序执行Notebook，保存实际输出；只用于本次交付核验。"""
from pathlib import Path
import sys
import time
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
names = sys.argv[1:] or ["01_证据重算与数字核验.ipynb", "02_逐图绘制.ipynb"]
for name in names:
    path = root / name
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(root)}})
    def starting(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            first = cell.source.splitlines()[0][:70]
            print(f"{time.strftime('%H:%M:%S')} {name} 单元{cell_index}: {first}", flush=True)
    client.on_cell_start = starting
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)
    print(f"完成：{name}", flush=True)
