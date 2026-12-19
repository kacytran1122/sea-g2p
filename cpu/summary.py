import json,statistics as st
a,b=[[json.load(open(f"{v}-{i}.json")) for i in range(1,6)] for v in ("python","rust")]
print("Medians across five runs. Latencies in microseconds.")
print("workload      Python/s    Rust/s   ratio    Python p50/p95/p99         Rust p50/p95/p99")
for k in a[0]:
 if k=='rss':
  print('Median peak RSS in MiB:',*(round(st.median(d[k] for d in group),2) for group in (a,b)))
  break
 assert all(d[k][-1]==a[0][k][-1] for d in a+b)
 p,r=[[st.median(d[k][j] for d in g) for j in range(4)] for g in (a,b)]
 print(f"{k:11} {p[0]:10,.0f} {r[0]:10,.0f} {r[0]/p[0]:6.3f}x",*(f"{x:8.2f}" for x in p[1:]+r[1:]))
print("All shared fixture outputs matched.")
