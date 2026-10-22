#!/usr/bin/env python3
"""Mean metrics of a run (rows.jsonl of scripts/run_dcbd.py) per dataset and noise level, and over all levels.

    python scripts/summarize.py results/demo
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

METRICS = ('lpips', 'ssim', 'psnr', 'kernel_mnc', 'image_nfe', 'seconds')


def main():
    run = Path(sys.argv[1])
    rows = [json.loads(line) for line in (run / 'rows.jsonl').read_text().splitlines() if line.strip()]
    groups = defaultdict(list)
    for r in rows:
        groups[(r['dataset'], r['noise'], r['level'])].append(r)
    for (dataset, noise), n in Counter((d, m) for d, m, _ in list(groups)).items():
        if n > 1:   # mean over levels, as in the paper's tables
            groups[(dataset, noise, 'all')] = [r for r in rows if (r['dataset'], r['noise']) == (dataset, noise)]
    print('| dataset | noise | level | images | LPIPS | SSIM | PSNR | kernel MNC | image NFE | s / batch |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')

    def order(key):   # dataset, noise model, numeric level, overall row last
        dataset, noise, level = key
        return dataset, noise, level == 'all', 0 if level == 'all' else level

    for (dataset, noise, level), items in sorted(groups.items(), key=lambda kv: order(kv[0])):
        mean = {m: sum(r[m] for r in items) / len(items) for m in METRICS}
        print(f"| {dataset} | {noise} | {level} | {len(items)} | {mean['lpips']:.4f} | {mean['ssim']:.3f} | "
              f"{mean['psnr']:.2f} | {mean['kernel_mnc']:.3f} | {mean['image_nfe']:.0f} | {mean['seconds']:.1f} |")


if __name__ == '__main__':
    main()
