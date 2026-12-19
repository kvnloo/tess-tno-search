"""Vectorized batched shift-and-stack kernel for fastsearch.Cube (Exp 1A).

C kernel (clang -O3, strict IEEE: no -ffast-math, no FMA contraction, same ascending-time summation order as
fastsearch.Cube.sn => bit-identical float32 results) called through ctypes from a thread pool (ctypes drops the GIL).
It fuses (i) the T-loop of shifted slice adds for a batch of velocities, (ii) the S/N map, coverage cut and (iii) the
5x5 non-maximum-suppression top-k peak finder, so the per-trial python/numpy overhead disappears.
Also provides a bilinear (sub-pixel) shifting mode used by arm3.
usage: import vec_stack as V; F.search_grid = V.search_grid   # drop-in replacement"""
import os, sys, subprocess, ctypes, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); SCR = os.path.join(os.path.dirname(HERE), 'scratch')
SRC = r'''
#include <math.h>
#include <string.h>
#include <stdlib.h>
void stack_maps(const float*num,const float*den,const float*cov,int T,int Hp,int Wp,int H,int W,int pad,
                const int*ix,const int*iy,const float*fx,const float*fy,int bil,int nt,float*N,float*D,float*C){
  size_t HW=(size_t)H*W, plane=(size_t)Hp*Wp;
  for(int j=0;j<nt;j++){
    float*n=N+j*HW,*d=D+j*HW,*c=C+j*HW; memset(n,0,HW*4); memset(d,0,HW*4); memset(c,0,HW*4);
    for(int k=0;k<T;k++){
      int dx=ix[(size_t)j*T+k],dy=iy[(size_t)j*T+k];
      const float*pn=num+k*plane,*pd=den+k*plane,*pc=cov+k*plane;
      if(!bil){
        for(int y=0;y<H;y++){ size_t o=(size_t)(pad+dy+y)*Wp+pad+dx;
          for(int x=0;x<W;x++){ n[y*W+x]+=pn[o+x]; d[y*W+x]+=pd[o+x]; c[y*W+x]+=pc[o+x]; } }
      } else {
        float ax=fx[(size_t)j*T+k],ay=fy[(size_t)j*T+k];
        float w00=(1-ax)*(1-ay),w10=ax*(1-ay),w01=(1-ax)*ay,w11=ax*ay;
        for(int y=0;y<H;y++){ size_t o=(size_t)(pad+dy+y)*Wp+pad+dx, o2=o+Wp;
          for(int x=0;x<W;x++){
            n[y*W+x]+=w00*pn[o+x]+w10*pn[o+x+1]+w01*pn[o2+x]+w11*pn[o2+x+1];
            d[y*W+x]+=w00*pd[o+x]+w10*pd[o+x+1]+w01*pd[o2+x]+w11*pd[o2+x+1];
            c[y*W+x]+=w00*pc[o+x]+w10*pc[o+x+1]+w01*pc[o2+x]+w11*pc[o2+x+1]; } }
      }
    }
  }
}
/* S/N map + coverage cut + 5x5 local maxima top-k.  keep[j]>=0 copies the S/N map into maps[keep[j]]. */
void peaks(const float*N,const float*D,const float*C,int H,int W,float covthr,int topk,int nt,
           float*Sout,int*Iout,int*cnt,const int*keep,float*maps){
  size_t HW=(size_t)H*W; float*s=(float*)malloc(HW*4);
  for(int j=0;j<nt;j++){
    const float*n=N+j*HW,*d=D+j*HW,*c=C+j*HW;
    for(size_t i=0;i<HW;i++){ float v=d[i]>0? n[i]/sqrtf(fmaxf(d[i],1e-30f)) : 0.0f; if(c[i]<covthr) v=0.0f; s[i]=v; }
    if(keep && keep[j]>=0) memcpy(maps+(size_t)keep[j]*HW,s,HW*4);
    int m=0; float*bs=Sout+j*topk; int*bi=Iout+j*topk;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++){
      float v=s[y*W+x]; if(!(v>0)) continue;
      int ismax=1;
      for(int yy=(y>2?y-2:0);yy<=(y+2<H-1?y+2:H-1)&&ismax;yy++) for(int xx=(x>2?x-2:0);xx<=(x+2<W-1?x+2:W-1);xx++) if(s[yy*W+xx]>v){ismax=0;break;}
      if(!ismax) continue;
      int idx=y*W+x, q;
      if(m<topk){ q=m; m++; } else if(v>bs[topk-1]){ q=topk-1; } else continue;
      while(q>0 && bs[q-1]<v){ bs[q]=bs[q-1]; bi[q]=bi[q-1]; q--; }
      bs[q]=v; bi[q]=idx;
    }
    cnt[j]=m;
  }
  free(s);
}
'''
_lib = None
import threading
_lk = threading.Lock()
def lib():
    global _lib
    with _lk:
        if _lib is None:
            os.makedirs(SCR, exist_ok=True)
            dar = sys.platform == 'darwin'
            c, so = os.path.join(SCR, 'vec_stack.c'), os.path.join(SCR, 'libvec_stack.dylib' if dar else 'libvec_stack.so')
            tmp = so + '.%d.tmp' % os.getpid()
            open(c, 'w').write(SRC)
            # strict IEEE on both hosts: no -ffast-math, no FMA contraction (Linux/boat: gcc -shared -fPIC)
            cmd = (['clang', '-O3', '-ffp-contract=off', '-dynamiclib'] if dar else
                   [os.environ.get('VEC_CC', 'gcc'), '-O3', '-ffp-contract=off', '-fno-fast-math', '-shared', '-fPIC'])
            subprocess.check_call(cmd + ['-o', tmp, c, '-lm'])
            os.replace(tmp, so)
            _lib = ctypes.CDLL(so)
    return _lib
f32p, i32p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
P_ = lambda a, t: a.ctypes.data_as(t)
NTHREADS = int(os.environ.get('VEC_THREADS', 0)) or max(1, (os.cpu_count() or 8) - 4)

def _offsets(cube, vels, bil):
    dt = (cube.t - cube.tref)[None, :]
    ox, oy = vels[:, 0:1] * dt, vels[:, 1:2] * dt
    if not bil:
        return (np.ascontiguousarray(np.rint(ox).astype(np.int32)), np.ascontiguousarray(np.rint(oy).astype(np.int32)),
                np.zeros(ox.shape, np.float32), np.zeros(oy.shape, np.float32))
    fx, fy = np.floor(ox), np.floor(oy)
    return (np.ascontiguousarray(fx.astype(np.int32)), np.ascontiguousarray(fy.astype(np.int32)),
            np.ascontiguousarray((ox - fx).astype(np.float32)), np.ascontiguousarray((oy - fy).astype(np.float32)))

def maps_chunk(cube, ix, iy, fx, fy, bil):
    L = lib(); nt = ix.shape[0]; H, W = cube.H, cube.W
    N, D, C = (np.empty((nt, H, W), np.float32) for _ in range(3))
    L.stack_maps(P_(cube.num, f32p), P_(cube.den, f32p), P_(cube.cov, f32p), cube.T, cube.num.shape[1], cube.num.shape[2], H, W,
                 cube.pad, P_(ix, i32p), P_(iy, i32p), P_(fx, f32p), P_(fy, f32p), int(bil), nt, P_(N, f32p), P_(D, f32p), P_(C, f32p))
    return N, D, C

def _peaks_chunk(cube, N, D, C, topk, keep=None, maps=None):
    L = lib(); nt = N.shape[0]
    S = np.zeros((nt, topk), np.float32); I = np.full((nt, topk), -1, np.int32); cnt = np.zeros(nt, np.int32)
    L.peaks(P_(N, f32p), P_(D, f32p), P_(C, f32p), cube.H, cube.W, ctypes.c_float(np.float32(0.6 * cube.T)), topk, nt,
            P_(S, f32p), P_(I, i32p), P_(cnt, i32p), P_(keep, i32p) if keep is not None else None, P_(maps, f32p) if maps is not None else None)
    return S, I

def _post_filter(cube, N, D, C):
    """bilinear arm: matched filter applied AFTER stacking (sum of w*x filtered by g, variance sum of w*g^2)."""
    from scipy import ndimage
    s = cube.psf_sigma
    Nf = ndimage.gaussian_filter(N, (0, s, s)); Df = ndimage.gaussian_filter(D, (0, s / np.sqrt(2), s / np.sqrt(2)))
    return Nf.astype(np.float32), Df.astype(np.float32), C

def _post(cube, bil):
    """EXP02: post-stack filter decoupled from bilinear shifting. Default (exp01 behaviour) = bilinear implies post-filter."""
    return bool(getattr(cube, 'post_filter', bil)) and getattr(cube, 'psf_sigma', 0) > 0

def sn_maps(cube, vels):
    """Full S/N maps (n,H,W) for the given velocities (used for parity tests / feature extraction)."""
    bil = getattr(cube, 'bilinear', False)
    ix, iy, fx, fy = _offsets(cube, np.asarray(vels, float).reshape(-1, 2), bil)
    N, D, C = maps_chunk(cube, ix, iy, fx, fy, bil)
    if _post(cube, bil): N, D, C = _post_filter(cube, N, D, C)
    s = np.where(D > 0, N / np.sqrt(np.maximum(D, np.float32(1e-30))), np.float32(0)).astype(np.float32)
    s[C < np.float32(0.6 * cube.T)] = 0
    return s

def search_grid(cube, vels, topk=6, norm=None, sample_every=25, nthreads=None):
    """Drop-in for fastsearch.search_grid. Same return (best (n,topk) raw S/N, bxy (n,topk,2), norm)."""
    vels = np.asarray(vels, float).reshape(-1, 2); n = len(vels); W = cube.W
    bil = getattr(cube, 'bilinear', False)
    ix, iy, fx, fy = _offsets(cube, vels, bil)
    keep = np.full(n, -1, np.int32); sj = np.arange(0, n, sample_every); keep[sj] = np.arange(len(sj))
    maps = np.zeros((len(sj), cube.H, cube.W), np.float32)
    CH = 16; starts = list(range(0, n, CH)); out = [None] * len(starts)
    def work(ci):
        a = starts[ci]; b = min(n, a + CH)
        N, D, C = maps_chunk(cube, ix[a:b], iy[a:b], fx[a:b], fy[a:b], bil)
        if _post(cube, bil): N, D, C = _post_filter(cube, N, D, C)
        k = np.ascontiguousarray(keep[a:b]); out[ci] = _peaks_chunk(cube, N, D, C, topk, k, maps)
    with ThreadPoolExecutor(nthreads or NTHREADS) as ex: list(ex.map(work, range(len(starts))))
    Sv = np.concatenate([o[0] for o in out]) if out else np.zeros((0, topk), np.float32)
    Iv = np.concatenate([o[1] for o in out]) if out else np.zeros((0, topk), np.int32)
    best = Sv; bxy = np.full((n, topk, 2), -1, np.int32); ok = Iv >= 0
    bxy[..., 0][ok] = (Iv % W)[ok]; bxy[..., 1][ok] = (Iv // W)[ok]
    if norm is None:
        sc = np.concatenate([m[m != 0][::7] for m in maps]); norm = 1.4826 * np.median(np.abs(sc - np.median(sc)))
    return best, bxy, norm
