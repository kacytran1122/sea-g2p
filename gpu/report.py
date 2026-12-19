import numpy as np,json,os
print('Mode     Input    Calls    p50 ms   p95 ms   TTFA ms     RTF    calls/s')
for m in ['single','batch','stream','long','repeat']:
 if not os.path.isfile(m+'.json'): continue
 for k,a in zip(['text','math'],json.load(open(m+'.json'))):
  if not a:continue
  t,d,f=np.array(a).T
  print(f'{m:8} {k:8} {len(t):5} {np.median(t)*1000:9.2f} {np.percentile(t,95)*1000:8.2f} {np.median(f)*1000:9.2f} {sum(t)/sum(d):7.4f} {len(t)/sum(t):9.3f}')
