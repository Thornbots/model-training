#!/usr/bin/env python3
"""Write one gate-summary JSON per model from eval_gate.py outputs.

Fields: model, split, conf, recall, precision, class_accuracy (at --conf),
plus the full per-conf results. Read by the Mac mini dashboard.
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, help='name, e.g. v4')
    p.add_argument('--eval', required=True, type=Path, help='eval_gate.py --out JSON')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    raw = json.loads(a.eval.read_text())
    row = next(r for r in raw['results'] if abs(r['conf'] - a.conf) < 1e-9)
    summary = {
        'model': a.model,
        'split': Path(raw['list']).stem,
        'conf': a.conf,
        'recall': row['box_recall'],
        'precision': row['box_precision'],
        'class_accuracy': row['cls_acc_matched'],
        'onnx': raw['model'],
        'input_hw': raw['input_hw'],
        'results': raw['results'],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(summary, indent=2) + '\n')
    tmp.replace(a.out)
    print(a.out)


if __name__ == '__main__':
    main()
