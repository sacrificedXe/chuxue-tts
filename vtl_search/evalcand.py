import ctypes,sys,json,numpy as np,parselmouth
f=np.ctypeslib.ndpointer(np.float64,flags='C')
import os
lib=ctypes.CDLL(os.environ.get('VTL_LIB','./libVTL24.so'))
lib.vtlInitialize.argtypes=[ctypes.c_char_p]
lib.vtlGetConstants.argtypes=[ctypes.POINTER(ctypes.c_int)]*5+[ctypes.POINTER(ctypes.c_double)]
lib.vtlGetGlottisParams.argtypes=[ctypes.c_char_p,f]
lib.vtlSynthesisReset.argtypes=[]
lib.vtlSynthesisAddTract.argtypes=[ctypes.c_int,f,f,f]
lib.vtlInitialize(os.environ.get('VTL_SPEAKER','./JD3_v24.speaker').encode())
ints=[ctypes.c_int() for _ in range(5)];isr=ctypes.c_double()
lib.vtlGetConstants(*[ctypes.byref(v) for v in ints],ctypes.byref(isr))
sr,NS,NT,NG,SP=[v.value for v in ints]
def synth(tr,f0=200.0,dur=0.35,verb=False):
    gl=np.zeros(NG); lib.vtlGetGlottisParams(b'modal',gl); gl[0]=f0
    lib.vtlSynthesisReset(); out=[]
    for i in range(int(dur*sr/SP)):
        b=np.zeros(4096); lib.vtlSynthesisAddTract(SP,b,tr,gl); out.append(b[:SP].copy())
    y=np.concatenate(out); return y
def fmt(y):
    snd=parselmouth.Sound(y,sr); mid=snd.xmax/2
    part=snd.extract_part(from_time=max(0,mid-0.05),to_time=min(snd.xmax,mid+0.05),preserve_times=False)
    fm=part.to_formant_burg(max_number_of_formants=5,maximum_formant=5000,time_step=0.0025,window_length=0.025)
    ts=np.linspace(0.005,part.get_total_duration()-0.005,15); v=[]
    for k in range(1,4):
        xs=[fm.get_value_at_time(k,t) for t in ts]; xs=[x for x in xs if x==x]
        v.append(float(np.median(xs)) if xs else float('nan'))
    return v
if __name__=='__main__':
    tr=np.array([float(x) for x in sys.argv[1].split(',')])
    for i in range(3):
        y=synth(tr); v=fmt(y)
        print(i,'rms',round(float(np.sqrt((y**2).mean())),4),'F',[round(x) for x in v],flush=True)
