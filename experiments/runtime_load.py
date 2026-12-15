"""Item 38: how long the live loop's steps take, measured from its own job logs.

Read-only. Needs the job logs of the live workflow in one folder, for example:
  for R in $(gh api 'repos/OWNER/REPO/actions/workflows/live.yml/runs?per_page=30&status=completed' --jq '.workflow_runs[].id'); do
    J=$(gh api repos/OWNER/REPO/actions/runs/$R/jobs --jq '.jobs[0].id'); gh api repos/OWNER/REPO/actions/jobs/$J/logs > logs/$R.log; done
  python3 experiments/runtime_load.py logs/

Reports: scan duration (log time minus the scan's own start time), the longest
silences inside the US session, how runs ended (completed, cancelled mid-session),
and the gap between one run's end and the next run's first loop line.
"""
import datetime as dt, glob, os, re, statistics as st, sys

LINE = re.compile(r'^(\S+)Z (\d\d:\d\d:\d\d) (.*)$')
SCAN = re.compile(r'(day|swing) scan.*?"time": "([^"]+)"')


def t(s):
    return dt.datetime.fromisoformat(s[:19] + '+00:00')


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main(folder):
    scans = {'day': [], 'swing': []}
    runs, silences, byday, bar_ids = [], [], {}, {}
    for f in sorted(glob.glob(os.path.join(folder, '*.log'))):
        raw = open(f, errors='ignore').read().splitlines()
        body = [(t(m.group(1)), m.group(3)) for m in map(LINE.match, raw) if m]
        if not body:
            continue
        cancelled = any('The operation was canceled' in l for l in raw)
        runs.append((body[0][0], body[-1][0], cancelled, os.path.basename(f)))
        for (a, la), (b, lb) in zip(body, body[1:]):
            gap = (b - a).total_seconds()
            if gap > 120 and (14, 30) <= (a.hour, a.minute) and a.hour < 21 and a.weekday() < 5:
                silences.append((int(gap), a.strftime('%d.%m %H:%M'), la[:60]))
        for when, l in body:
            m = SCAN.search(l)
            if m:
                sec = (when - t(m.group(2))).total_seconds()
                scans[m.group(1)].append(sec)
                byday.setdefault((m.group(1), when.strftime('%d.%m')), []).append(sec)
                if m.group(1) == 'day':
                    st0 = t(m.group(2))
                    bar_ids.setdefault(st0.strftime('%d.%m'), set()).add((st0.hour * 60 + st0.minute) // 5)
    for k, v in scans.items():
        if v:
            print(f'{k} scan seconds: n={len(v)} median={st.median(v):.0f} p90={pct(v, .9):.0f} max={max(v):.0f}')
    for (k, day), v in sorted(byday.items(), key=lambda x: (x[0][0], x[0][1][3:], x[0][1])):
        print(f'  {k} {day}: n={len(v)} median={st.median(v):.0f} max={max(v):.0f}')
    print('5-minute bars of the US session (14:30-20:55 UTC) with no scan started in them:')
    for day, ids in sorted(bar_ids.items()):
        exp = set(range((14 * 60 + 30) // 5, (21 * 60) // 5))
        miss = sorted(exp - ids)
        print(f'  {day}: expected {len(exp)}, scanned {len(exp & ids)}, missed {len(miss)} '
              + ' '.join(f'{i * 5 // 60:02d}:{i * 5 % 60:02d}' for i in miss))
    runs.sort()
    print(f'runs read: {len(runs)}, cancelled while running: {sum(r[2] for r in runs)}')
    for a, b, c, name in runs:
        if c and a.hour < 21 and b.hour >= 14:
            print(f'  cancelled in US session: {name} {a:%d.%m %H:%M}-{b:%H:%M}')
    hand = [((n[0] - p[1]).total_seconds(), f'{p[1]:%d.%m %H:%M}') for p, n in zip(runs, runs[1:])]
    if hand:
        print('handoff gap seconds (prev last line -> next first line): median %.0f max %.0f at %s'
              % (st.median(h for h, _ in hand), max(hand)[0], max(hand)[1]))
    for s in sorted(silences, reverse=True)[:5]:
        print('  silence in US session:', s)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'logs')
