#!/usr/bin/env python3
import argparse, json, sys, time, pathlib, statistics
import requests, time
from collections import Counter, defaultdict

try:
    import requests
except ImportError:
    print("This script requires 'requests'. Install with: pip install requests", file=sys.stderr)
    sys.exit(1)

def post_query(session, base, query, force=False, timeout=15):
    url = f"{base.rstrip('/')}/api/query"
    resp = session.post(url, json={"query": query, "forceRefresh": force}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()

def wait_ready(base, timeout=90):
    url = f"{base.rstrip('/')}/ready"
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(url, timeout=2)
            if r.ok and r.json().get("ready"):
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:3000", help="API base URL")
    p.add_argument("--inp", required=True, help="Path to JSONL with fields: id, tag, query")
    p.add_argument("--out", default="batch_results.jsonl", help="Output JSONL with results")
    p.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between queries")
    p.add_argument("--force-refresh", action="store_true", help="Bypass cache for all requests")
    args = p.parse_args()

    inp = pathlib.Path(args.inp)
    out = pathlib.Path(args.out)

    rows = [json.loads(line) for line in inp.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = Counter()
    tag_stats = defaultdict(Counter)
    latencies = []
    out_records = []

    with requests.Session() as s:
        for i, r in enumerate(rows, 1):
            t0 = time.perf_counter()
            try:
                res = post_query(s, args.base, r["query"], force=args.force_refresh)
            except Exception as e:
                print(f"[{i}/{len(rows)}] ERROR for id={r.get('id')} tag={r.get('tag')}: {e}", file=sys.stderr)
                continue
            dt = (time.perf_counter() - t0) * 1000.0

            meta = res.get("metadata", {})
            intent = meta.get("intent_class")
            source = meta.get("source", "unknown")
            cache_type = meta.get("cache_type")
            similarity = meta.get("similarity")

            stats[source] += 1
            tag_stats[r.get("tag")][source] += 1
            latencies.append(dt)

            out_rec = {
                **r,
                "response": res.get("response"),
                "source": source,
                "cache_type": cache_type,
                "intent_class": intent,   # <—
                "similarity": similarity,
                "latency_ms": round(dt, 2),
            }
            out_records.append(out_rec)

            print(f"[{i}/{len(rows)}] {r.get('id')} [{r.get('tag')}] -> "
                f"source={source} cache_type={cache_type} intent={intent} "
                f"sim={similarity} t={dt:.1f}ms")
            if args.sleep > 0:
                time.sleep(args.sleep)

    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_records), encoding="utf-8")

    total = sum(stats.values())
    hit_rate = 100.0 * (stats.get("cache", 0) / total) if total else 0.0
    print("\n=== Summary ===")
    print(f"Total: {total} | cache hits: {stats.get('cache',0)} | llm: {stats.get('llm',0)} | unknown: {stats.get('unknown',0)}")
    if latencies:
        print(f"Latency ms: mean={statistics.mean(latencies):.1f} "
              f"p50={statistics.median(latencies):.1f} min={min(latencies):.1f} max={max(latencies):.1f}")
    print("\nBy tag:")
    for tag, c in sorted(tag_stats.items()):
        tot = sum(c.values())
        hr = 100.0 * (c.get("cache",0)/tot) if tot else 0.0
        print(f"  - {tag:20s} | total={tot:3d} | cache={c.get('cache',0):3d} | llm={c.get('llm',0):3d} | hit_rate={hr:4.1f}%")

    print(f"\nResults saved to: {out.resolve()}")

if __name__ == "__main__":
    main()