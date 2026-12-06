"""生成声学-发音配对库：19 维 VTL 声道参数 -> 40 带 mel(dB)

用法: python gen_lib.py <N> <out_dir> [speaker]
输出: params.npy (N,20)  [19 tract + F0]
      mels.npy   (N,40)
      meta.json  吞吐/失败数/F0 范围/说话人
"""
import ctypes, json, os, sys, time
import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = sys.argv[2] if len(sys.argv) > 2 else 'lib_out'
SPK = sys.argv[3] if len(sys.argv) > 3 else os.environ.get('VTL_SPEAKER', 'W02.speaker')
os.makedirs(OUT, exist_ok=True)

FD = np.ctypeslib.ndpointer(np.float64, flags='C')

lib = ctypes.CDLL(os.environ.get('VTL_LIB', './libVTL24.so'))
lib.vtlInitialize.argtypes = [ctypes.c_char_p]
lib.vtlInitialize.restype = ctypes.c_int
lib.vtlGetTractParams.argtypes = [ctypes.c_char_p, FD]
lib.vtlSynthesisAddTract.argtypes = [ctypes.c_int, FD, FD, FD]
if hasattr(lib, 'vtlResetTractSynthesis'):
    reset = lib.vtlResetTractSynthesis
elif hasattr(lib, 'vtlSynthesisReset'):
    reset = lib.vtlSynthesisReset
else:
    raise SystemExit('no reset symbol')
reset.argtypes = []

rc = lib.vtlInitialize(SPK.encode())
print('[init]', SPK, rc, flush=True)
if rc != 0:
    raise SystemExit('speaker load failed: ' + SPK)

if os.environ.get('FEM') == '1':
    try:
        lib.vtlGetTractParams.argtypes = [ctypes.c_char_p, FD]
        _t = np.zeros(19); lib.vtlGetTractParams(b'a', _t)      # 先读，避免改解剖后被重置
        lib.vtlSetAnatomyFromAge.argtypes = [ctypes.c_int, ctypes.c_bool]
        r = lib.vtlSetAnatomyFromAge(300, False)
        print('[anat] female calcFromAge(300) rc', r, flush=True)
    except Exception as e:
        print('[anat] skipped:', e, flush=True)

SR, SP, NT, NG = 44100, 110, 19, 11
GL = np.array([260.0, 8000.0, 0.0102, 0.0204, 0.05, 1.222, 1.0, 0.05, 0.0, 25.0, -10.0])[:NG]

# 参数范围（与项目里的 ranges.json 一致）
ORDER = ["HX","HY","JX","JA","LP","LD","VS","VO","TCX","TCY",
         "TTX","TTY","TBX","TBY","TRX","TRY","TS1","TS2","TS3"]
RNG = {"HX":(0.0,1.0),"HY":(-6.0,-3.5),"JX":(-0.5,0.0),"JA":(-7.0,0.0),
       "LP":(-1.0,1.0),"LD":(-2.0,4.0),"VS":(0.0,1.0),"VO":(-0.1,1.0),
       "TCX":(-3.0,4.0),"TCY":(-3.0,1.0),"TTX":(1.5,5.5),"TTY":(-3.0,2.5),
       "TBX":(-3.0,4.0),"TBY":(-3.0,5.0),"TRX":(-4.0,2.0),"TRY":(-6.0,0.0),
       "TS1":(0.0,1.0),"TS2":(0.0,1.0),"TS3":(-1.0,1.0)}
LO = np.array([RNG[k][0] for k in ORDER])
HI = np.array([RNG[k][1] for k in ORDER])

# mel 滤波器组 40 带，0-5000 Hz
NFFT = 2048
FR = np.fft.rfftfreq(NFFT, 1/SR)
def hz2mel(f): return 2595*np.log10(1+f/700)
def mel2hz(m): return 700*(10**(m/2595)-1)
EDGES = mel2hz(np.linspace(hz2mel(80), hz2mel(5000), 42))
FB = np.zeros((40, len(FR)))
for i in range(40):
    a, b, c = EDGES[i], EDGES[i+1], EDGES[i+2]
    up = (FR - a)/(b - a + 1e-9); dn = (c - FR)/(c - b + 1e-9)
    FB[i] = np.clip(np.minimum(up, dn), 0, None)

def features(y):
    # 取中段 0.12 s
    a = int(0.12*SR); b = a + int(0.12*SR)
    seg = y[a:b]
    if len(seg) < 256: return None
    S = np.abs(np.fft.rfft(seg*np.hanning(len(seg)), NFFT))**2
    m = np.log10(FB @ S + 1e-12)*10
    return m

WORKERS = int(os.environ.get('WORKERS', '1'))

def gen_range(seed, n):
    rng = np.random.RandomState(seed)
    P = rng.rand(n, 19)*(HI-LO)+LO
    F0 = rng.uniform(240, 310, n)
    params = np.zeros((n, 20)); mels = np.zeros((n, 40))
    ok = 0; buf = np.zeros(4096)
    for i in range(n):
        tr = P[i].copy(); g = GL.copy(); g[0] = F0[i]
        reset(); out = []
        for k in range(int(0.36*SR/SP)):
            buf[:] = 0
            lib.vtlSynthesisAddTract(SP, buf, tr, g)
            out.append(buf[:SP].copy())
        y = np.concatenate(out)
        if float(np.sqrt((y**2).mean())) < 0.01: continue
        f = features(y)
        if f is None: continue
        params[ok, :19] = tr; params[ok, 19] = F0[i]; mels[ok] = f; ok += 1
    return params[:ok], mels[:ok]

rng = np.random.RandomState(2026)
P = rng.rand(N, 19)*(HI-LO)+LO
F0 = rng.uniform(240, 310, N)

t0 = time.time()
if WORKERS > 1:
    from multiprocessing import Pool
    per = [N//WORKERS + (1 if i < N % WORKERS else 0) for i in range(WORKERS)]
    with Pool(WORKERS) as pool:
        res = pool.starmap(gen_range, [(2026+i, per[i]) for i in range(WORKERS)])
    params = np.concatenate([r[0] for r in res]); mels = np.concatenate([r[1] for r in res])
    ok = len(params)
    print('[par] workers', WORKERS, 'ok', ok, 'sec/sample %.3f'%((time.time()-t0)/N), flush=True)
    peak_rms = 0.0
    buf = np.zeros(4096)
    i = N - 1
else:
  params = np.zeros((N, 20)); mels = np.zeros((N, 40))
  ok = 0; t0 = time.time(); peak_rms = 0.0
  buf = np.zeros(4096)
  for i in range(N):
    tr = P[i].copy()
    g = GL.copy(); g[0] = F0[i]
    reset()
    out = []
    for k in range(int(0.36*SR/SP)):
        buf[:] = 0
        lib.vtlSynthesisAddTract(SP, buf, tr, g)
        out.append(buf[:SP].copy())
    y = np.concatenate(out)
    rms = float(np.sqrt((y**2).mean()))
    if rms < 0.01:
        continue
    f = features(y)
    if f is None:
        continue
    params[ok, :19] = tr; params[ok, 19] = F0[i]
    mels[ok] = f
    ok += 1
    peak_rms = max(peak_rms, rms)
    if (i+1) % 100 == 0:
        el = time.time()-t0
        print('[%d/%d] ok=%d  %.2f s/条  %.2f 条/s' % (i+1, N, ok, el/(i+1), (i+1)/el), flush=True)

el = time.time()-t0
np.save(os.path.join(OUT, 'params.npy'), params[:ok])
np.save(os.path.join(OUT, 'mels.npy'), mels[:ok])
json.dump({'n_requested': N, 'n_ok': ok, 'seconds': round(el, 1),
           'sec_per_sample': round(el/N, 3), 'per_sec': round(N/el, 2),
           'speaker': SPK, 'sr': SR, 'f0_range': [240, 310],
           'max_rms': round(peak_rms, 4)}, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
print(json.dumps({'ok': ok, 'sec_per_sample': round(el/N, 3), 'per_sec': round(N/el, 2)}))
