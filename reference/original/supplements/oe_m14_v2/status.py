"""Read-only progress display; no training imports, no process mutation."""
import json
from pathlib import Path

project = Path(__file__).resolve().parents[2]
pointer = project / 'results/oe_m14_v2/LATEST_RUN.json'
if not pointer.is_file():
    print('尚未创建实验目录：未启动，或仍在启动单测/输入自检阶段。')
else:
    value = json.loads(pointer.read_text())
    root = Path(value['root'])
    print('结果目录：', root)
    state = root / 'progress.json'
    if state.exists():
        print(json.dumps(json.loads(state.read_text()), ensure_ascii=False, indent=2))
    print('全局模型/阈值已冻结：', (root / 'FROZEN_BEFORE_TEST.json').exists())
    print('完整实验已完成：', (root / 'COMPLETE.json').exists())
