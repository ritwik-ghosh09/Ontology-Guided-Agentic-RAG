"""Append AVERAGE and MEDIAN rows of the 20 retrieval metric columns to a
finished v7_ext result CSV (run_v7_ext_retrieval.py output). Idempotent:
existing stats rows are dropped and recomputed. Refuses a CSV with fewer
item rows than --expected or with failed items, so an unfinished run is
left untouched."""
import argparse, csv, os, statistics, sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
METRICS = [a+'_'+b for a in ['seeds','children','files','chunks'] for b in ['precision','recall','f1','hit_at_10','mrr']]
LABELS = ('AVERAGE', 'MEDIAN')

def append_stats(path, expected=50):
    with open(path, newline='') as f:
        rd = csv.DictReader(f); cols = rd.fieldnames; rows = [r for r in rd if r['id'] not in LABELS]
    if len(rows) != expected or any(r.get('error') for r in rows):
        return f'{path}: skipped ({len(rows)}/{expected} items, {sum(bool(r.get("error")) for r in rows)} failed)'
    stats = [{c: '' for c in cols} | {'id': label} for label in LABELS]
    for m in METRICS:
        v = [float(r[m]) for r in rows if r.get(m) not in (None, '')]
        if v: stats[0][m], stats[1][m] = f'{statistics.mean(v):.4f}', f'{statistics.median(v):.4f}'
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL); w.writeheader()
        w.writerows(rows + stats)
    os.replace(tmp, path)
    return f'{path}: {len(rows)} items, files R {stats[0]["files_recall"]} P {stats[0]["files_precision"]}, chunks R {stats[0]["chunks_recall"]} P {stats[0]["chunks_precision"]} (mean)'

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', nargs='+'); p.add_argument('--expected', type=int, default=50)
    a = p.parse_args()
    out = [append_stats(c, a.expected) for c in a.csv]
    print('\n'.join(out))
    sys.exit(any('skipped' in o for o in out))
