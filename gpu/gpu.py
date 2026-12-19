"""Companion Rust reader: deterministic speech integration, no mocked models."""
from pathlib import Path
import sys, json, time, hashlib, gc, importlib.metadata
import numpy as np
import torch
import soundfile as sf
from huggingface_hub import snapshot_download

import shutil,os,subprocess,statistics
assert torch.cuda.device_count()==1 and "A6000" in torch.cuda.get_device_name()
torch.cuda.set_per_process_memory_fraction(0.08)
torch.set_num_threads(2)
def guard():
    mb=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])//1024
    free,temp=map(float,subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],"--query-gpu=memory.free,temperature.gpu","--format=csv,noheader,nounits"],text=True,timeout=5).strip().split(","))
    if min(shutil.disk_usage(".").free/2**30,mb/1024,free/1024)<12 or temp>=79: raise RuntimeError("resource stop")
guard()
root = Path(__file__).resolve().parent
sdk = root / 'VieNeu-TTS'
sys.path[:0] = [str(sdk/'src'), str(sdk)]
from vieneu import Vieneu
from sea_g2p import verbalize_math, normalize_math_text, MathTextError
cases = [
    (r'A \cap B', 'a giao bê'), (r'B \cup C', 'bê hợp xê'),
    ('[0,2]', 'đoạn từ không đến hai'),
    (r'\frac{a+b}{c} \ge \sqrt{x}', 'phân số, tử là a cộng bê, mẫu là xê, hết phân số lớn hơn hoặc bằng căn bậc hai của ích, hết căn'),
    (r'x^2 + y_1 = \frac{1}{2}', 'ích bình phương cộng i dài chỉ số một bằng phân số, tử là một, mẫu là hai, hết phân số'),
    (r'\sum_{i=1}^{n} a_i', 'tổng từ i bằng một đến en nờ của a chỉ số i, hết tổng'),
    (r'\sqrt[3]{ABC}', 'căn bậc ba của a bê xê, hết căn'),
    ('∛ABC', 'căn bậc ba của a bê xê, hết căn'),
    (r'\int_a^b f(x)\,dx', 'tích phân từ a đến bê của ép của mở ngoặc ích đóng ngoặc theo ích, hết tích phân'),
    (r'\frac{1}{\frac{a}{b}}', 'phân số, tử là một, mẫu là phân số, tử là a, mẫu là bê, hết phân số, hết phân số'),
    ('x∈[0,2)', 'ích thuộc nửa khoảng từ không đến hai, đóng bên trái'),
    (r'x^{a+b}', 'ích mũ mở ngoặc a cộng bê đóng ngoặc'),
    ('12x', 'mười hai ích'), ('2x', 'hai ích'), ('ab', 'a bê'),
    (r'\sin x', 'sin của ích'), (r'\cos x', 'cô sin của ích'),
    (r'\tan x', 'tang của ích'), (r'\log x', 'lô ga rít của ích'),
    (r'\ln x', 'lô ga rít tự nhiên của ích'),
    (r'\log_{12} x', 'lô ga rít cơ số mười hai của ích'),
    (r'\sin{x+y}', 'sin của mở ngoặc ích cộng i dài đóng ngoặc'),
]
for formula, spoken in cases: assert verbalize_math(formula) == spoken, formula
texts = [f'Trong bài toán này, ta có <math>{f}</math>.' for f,_ in cases]
controls = [f'Trong bài toán này, ta có {s}.' for _,s in cases]
out=root/'audio'
summary={'python':sys.version, 'torch':torch.__version__, 'gpu':torch.cuda.get_device_name(),
         'sea_g2p':'0.11.0 source build', 'rows':[]}
revision='61b85e3d937fbbacb387714180e8182823512523'
snapshot=snapshot_download('pnnbao-ump/VieNeu-TTS-v3-Turbo', revision=revision,
    max_workers=1,allow_patterns=['update/*','config.json','speaker_encoder.onnx','denoiser.onnx'])
summary['turbo_revision']=revision

def seed():
    torch.manual_seed(1782026);torch.cuda.manual_seed_all(1782026)

torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision('highest')
torch.cuda.reset_peak_memory_stats()
tts=Vieneu(mode='v3turbo',backbone_repo=snapshot,model_subfolder='update',backend='pytorch',
           device='cuda',dtype='float32',max_batch_size=2,max_streams=1,babble_retries=0)
recorded=[]
decode=tts.engine._decode_codes

def capture(codes,*a,**kw):
    recorded.append(codes.detach().cpu().numpy().copy());return decode(codes,*a,**kw)


engine=tts._get_batch_engine();engine.use_fused=False;engine.babble_retries=0
sampling=dict(apply_watermark=False,batch_size=2,temperature=.8,top_k=25,top_p=.95,
              repetition_penalty=1.2,max_new_frames=300)
def run(i,mode,marked):
    t=texts if marked else controls
    x=t[i%len(t)]
    if mode=='batch': x=[x,t[(i+1)%len(t)]]
    if mode=='long': x=' '.join(t[(i+j)%len(t)] for j in range(5))
    seed()
    torch.cuda.synchronize()
    start=time.perf_counter()
    first=None
    if mode=='stream':
        chunks=[]
        for w in tts.infer_stream(x,math_mode=marked,apply_watermark=False):
            if first is None:
                torch.cuda.synchronize()
                first=time.perf_counter()-start
            chunks.append(w)
        waves=[np.concatenate(chunks)]
    elif mode=='batch':
        waves=tts.infer_batch(x,math_mode=marked,**sampling)
    else:
        waves=[tts.infer(x,math_mode=marked,apply_watermark=False)]
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    assert all(w.size and np.isfinite(w).all() and np.max(np.abs(w))>1e-5 for w in waves)
    return waves,[elapsed,sum(w.size for w in waves)/48000,first or 0]
try:
    run(0,'single',False)
    for mode,n in [('single',500),('batch',100),('stream',100),('long',50),('repeat',1000)]:
        data=[[],[]]
        for i in range(n):
            if i%5==0:guard()
            if mode=='repeat':
                data[1].append(run(12,'single',True)[1])
            else:
                a=i%2
                x,xt=run(i,mode,bool(a))
                y,yt=run(i,mode,not a)
                assert len(x)==len(y) and all(np.array_equal(u,v) for u,v in zip(x,y)),(mode,i)
                data[a].append(xt);data[1-a].append(yt)
                del x,y
            if (i+1)%25==0:print(mode,i+1,'allocated MiB',round(torch.cuda.memory_allocated()/2**20,2),flush=True)
        for name,rows in zip(['spoken','math'],data):
            if rows:
                sec,dur,tt=map(np.array,zip(*rows))
                print('RESULT',mode,name,len(rows),'median/p95 ms',np.percentile(sec,[50,95])*1000,'RTF',sec.sum()/dur.sum(),'TTFA ms',np.median(tt)*1000,'calls/s',len(rows)/sec.sum(),'peak MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
        Path(mode+'.json').write_text(json.dumps(data))
finally:
    tts.close()
