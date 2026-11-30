#!/usr/bin/env python3
"""Aggregate Loop-Gate LIBERO-Plus official-steps eval across run dirs (read-only)."""
import argparse, csv, gzip, json, sys
from collections import Counter, defaultdict
from pathlib import Path

def load(dirs):
    cases = {}
    dup = []
    for d in dirs:
        d = Path(d)
        for p in sorted(d.glob('cases/*/task-*')):
            f = p / 'certified_result.json'
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            cid = r['case_id']
            r.setdefault('task_id', int(cid.rsplit('-', 1)[-1]))
            if cid in cases:
                dup.append(cid)
                continue
            r['_run_dir'] = d.name
            cases[cid] = r
    return cases, dup

def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dirs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--expected', type=int, default=10030)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cases, dup = load(a.run_dirs)
    bad = [c for c, r in cases.items()
           if r.get('loops') != 4 or r.get('nfe') != 10 or r.get('settle_steps') != 10
           or r.get('action_backend') != 'gate']

    rows = []
    depot = defaultdict(Counter)
    depth_all = Counter()
    depth_by_step = defaultdict(Counter)
    fw_lat, fw_flops = [], []
    for cid, r in sorted(cases.items()):
        hist = r.get('gate_depth_hist') or {}
        for k, v in hist.items():
            depth_all[int(k)] += v
            depot[r['suite']][int(k)] += v
        for fr in r.get('forwards', []):
            fw_lat.append(fr['latency_s'])
            if fr.get('flops_backbone'):
                fw_flops.append(fr['flops_backbone'])
            for i, d in enumerate(fr.get('depths', [])):
                depth_by_step[i][d] += 1
        rows.append(r)

    def rate(rs):
        n = len(rs)
        return (sum(1 for r in rs if r['success']) / n if n else None, sum(1 for r in rs if r['success']), n)

    def ew_task_rate(rs):
        by = defaultdict(list)
        for r in rs:
            by[(r['suite'], r['task_id'])].append(1 if r['success'] else 0)
        vals = [sum(v) / len(v) for v in by.values()]
        return mean(vals)

    overall = rate(rows)
    suites = {s: rate([r for r in rows if r['suite'] == s]) for s in sorted({r['suite'] for r in rows})}
    cats = sorted({r.get('category') or 'NA' for r in rows})
    percat = {c: {'micro': rate([r for r in rows if (r.get('category') or 'NA') == c]),
                  'task_equal_weight': ew_task_rate([r for r in rows if (r.get('category') or 'NA') == c])}
              for c in cats}

    steps = [r['steps'] for r in rows]
    steps_sorted = sorted(steps)
    med = steps_sorted[len(steps_sorted) // 2] if steps_sorted else None
    lat_vals = [r['forward_latency_mean_s'] for r in rows if r.get('forward_latency_mean_s')]
    all_depths = [d for k, v in depth_all.items() for d in [k] * v]
    summary = {
        'n_cases': len(rows), 'expected': a.expected, 'missing': a.expected - len(rows),
        'duplicates': dup, 'bad_protocol': bad[:20], 'n_bad_protocol': len(bad),
        'overall': {'rate': overall[0], 'successes': overall[1], 'cases': overall[2]},
        'per_suite': {s: {'rate': v[0], 'successes': v[1], 'cases': v[2]} for s, v in suites.items()},
        'per_category': percat,
        'steps': {'mean': mean(steps), 'median': med, 'max': max(steps) if steps else None},
        'depth': {'mean': mean(all_depths), 'hist': dict(sorted(depth_all.items())),
                  'per_suite_mean': {s: mean([d for k, v in h.items() for d in [k] * v]) for s, h in depot.items()},
                  'by_nfe_step': {i: {'mean': mean([d for k, v in h.items() for d in [k] * v]),
                                      'hist': dict(sorted(h.items()))} for i, h in sorted(depth_by_step.items())}},
        'latency_s': {'per_forward_mean': mean(fw_lat), 'per_case_mean': mean(lat_vals)},
        'flops': {'per_forward_mean': mean(fw_flops),
                  'total': sum(r.get('forward_flops_backbone_sum') or 0.0 for r in rows),
                  'modes': dict(Counter(r.get('flops_mode') for r in rows))},
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))

    with open(out / 'per_case.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case_id', 'suite', 'task_id', 'category', 'difficulty', 'success', 'steps',
                    'max_steps', 'replans', 'depth_mean', 'lat_mean_s', 'lat_sum_s',
                    'flops_mean', 'flops_sum', 'flops_mode', 'finished_at'])
        for r in rows:
            w.writerow([r['case_id'], r['suite'], r['task_id'], r.get('category'), r.get('difficulty'),
                        int(r['success']), r['steps'], r['max_steps'], r['replans'],
                        r.get('gate_depth_mean'), r.get('forward_latency_mean_s'),
                        r.get('forward_latency_sum_s'), r.get('forward_flops_backbone_mean'),
                        r.get('forward_flops_backbone_sum'), r.get('flops_mode'), r.get('finished_at')])

    with open(out / 'per_task.csv', 'w', newline='') as f:
        by = defaultdict(list)
        for r in rows:
            by[(r['suite'], r['task_id'])].append(r)
        w = csv.writer(f)
        w.writerow(['suite', 'task_id', 'cases', 'successes', 'rate', 'steps_mean', 'depth_mean',
                    'lat_mean_s', 'flops_mean'])
        for (s, t), rs in sorted(by.items()):
            w.writerow([s, t, len(rs), sum(1 for r in rs if r['success']), rate(rs)[0],
                        mean(r['steps'] for r in rs), mean(r.get('gate_depth_mean') for r in rs if r.get('gate_depth_mean')),
                        mean(r.get('forward_latency_mean_s') for r in rs if r.get('forward_latency_mean_s')),
                        mean(r.get('forward_flops_backbone_mean') for r in rs if r.get('forward_flops_backbone_mean'))])

    with open(out / 'depth_by_nfe_step.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['nfe_step', 'forwards', 'mean_depth', 'hist'])
        for i, h in sorted(depth_by_step.items()):
            w.writerow([i, sum(h.values()), mean([d for k, v in h.items() for d in [k] * v]),
                        json.dumps(dict(sorted(h.items())))])
    with gzip.open(out / 'forward_records.jsonl.gz', 'wt') as f:
        for r in rows:
            for fr in r.get('forwards', []):
                f.write(json.dumps({'case_id': r['case_id'], 'suite': r['suite'],
                                    **{k: fr[k] for k in ('i', 'latency_s', 'flops_backbone',
                                                          'flops_source', 'D_total', 'depths', 'replans')}}) + '\n')
    print(json.dumps({k: summary[k] for k in ('n_cases', 'missing', 'n_bad_protocol')}, indent=2))
    print('overall', summary['overall'])

if __name__ == '__main__':
    sys.exit(main())
