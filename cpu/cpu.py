import time,sys,hashlib,resource,json,platform
import sea_g2p as sea
new=sys.argv[1]=='rust'
if new: reader=sea
else: import old as reader
simple=['x+y','x^2',r'A \cap B','a-b','a=b']
nested=[r'\frac{a+b}{c} \ge \sqrt{x}',r'\frac{1}{\frac{a}{b}}',r'\sqrt{a^{b+c}}']
lines=[f'Trong bài toán này, ta có <math>{x}</math>.' for x in simple+nested]
def reject(t):
    try: reader.normalize_math_text(t)
    except reader.MathTextError: return 'rejected'
    raise ValueError(t)
def bench(label,fn,items,n):
    v=[fn(t) for t in items]
    for i in range(150): fn(items[i%len(items)])
    times=[]
    for i in range(n):
        s=items[i%len(items)]
        a=time.perf_counter_ns()
        out=fn(s)
        times.append(time.perf_counter_ns()-a)
        assert out==v[i%len(items)]
    rate=n*1e9/sum(times)
    times.sort()
    q=[times[int(n*p)-1]/1000 for p in (.5,.95,.99)]
    print(f'{label:11} {n:7d} {rate:10,.0f}',*(f'{x:8.2f}' for x in q),hashlib.sha256(json.dumps(v).encode()).hexdigest()[:10],flush=True)
    return [rate,*q,v]
print(sys.argv[1],platform.python_version(), 'us/call')
print('workload      calls    calls/s   median      p95      p99 output')
data={}
for name,fn,items,n in [('simple',reader.verbalize_math,simple,10000),('nested',reader.verbalize_math,nested,10000),('sentences',reader.normalize_math_text,lines,10000),('documents',reader.normalize_math_text,[' '.join(lines*8)],1000),('invalid',reject,[r'$\foo{x}$','$x+$','<math>x'],10000)]:
    data[name]=bench(name,fn,items,n)
norm=sea.Normalizer('vi')
data['ordinary']=bench('ordinary',norm.normalize,['Hôm nay trời đẹp.','Tôi có 12 cuốn sách.','Chúng ta cùng học toán.'],100000)
data['rss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576
print('Process peak RSS %.2f MiB'%data['rss'])
json.dump(data,open(sys.argv[1]+'.json','w'))
