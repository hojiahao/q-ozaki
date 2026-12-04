"""Complete symmetric-definite eigensystem and outward certificate, fixed data."""
import argparse, csv, ctypes as C, hashlib, json, os, time
from pathlib import Path
import numpy as np
from scipy.io import mmread
from scipy.linalg import eigh
from threadpoolctl import threadpool_info
import scipy
D=Path(__file__).resolve().parent
I=C.c_int
DP=C.POINTER(C.c_double)
IP=C.POINTER(I)
def dp(x):
    assert x.dtype==np.float64 and x.flags.c_contiguous
    return x.ctypes.data_as(DP)
def ip(x):
    assert x.dtype==np.int32 and x.flags.c_contiguous
    return x.ctypes.data_as(IP)
def sha(x): return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def clock():return time.perf_counter_ns()/1e6
out=C.CDLL(str(D/'outward.so'))
out.sparse_enclosure.argtypes=[I,IP,IP,DP,DP,DP,DP]
out.residual_enclosure.argtypes=[I]+[DP]*9
out.bound_rows.argtypes=[I,DP,DP,DP,I,DP]
out.endpoints.argtypes=[I]+[DP]*6
lib=None
def gemm(a,b,policy):
    global lib
    if lib is None:
        lib=C.CDLL(os.environ.get('OZAKI_LIB', str(D/'libcertified.so')))
        lib.run_certified.restype=C.c_char_p
        lib.run_certified.argtypes=[DP,DP,I,I,I,I,DP,C.POINTER(C.c_uint64)]
    bt=np.ascontiguousarray(b.T)
    dest=np.empty_like(a); stats=(C.c_uint64*4)()
    n=len(a)
    code=lib.run_certified(dp(a),dp(bt),n,n,n,policy,dp(dest),stats)
    if code: raise RuntimeError(code.decode())
    return dest, stats[0]
def enclose(mat,x):
    lo=np.empty_like(x); hi=np.empty_like(x)
    rc=out.sparse_enclosure(len(x),ip(mat.indptr),ip(mat.indices),dp(mat.data),dp(x),dp(lo),dp(hi))
    assert rc==0
    return lo,hi
def solve_verify(a,b,policy,case,save=False):
    tic=clock()
    af=a.toarray(order='F'); bf=b.toarray(order='F')
    val,x=eigh(af,bf,driver='gvd',overwrite_a=True,overwrite_b=True,check_finite=False)
    x=np.ascontiguousarray(x)
    tv=clock()
    n=len(val)
    blo,bhi=enclose(b,x)
    alo,ahi=enclose(a,x)
    rlo,rhi=np.empty_like(x),np.empty_like(x)
    berr,rerr=np.empty(n),np.empty(n)
    rc=out.residual_enclosure(n,*[dp(z) for z in (val,alo,ahi,blo,bhi,rlo,rhi,berr,rerr)])
    assert rc==0
    xt=np.ascontiguousarray(x.T)
    t0=clock(); gproduct,pg=gemm(xt,blo,policy); t1=clock()
    rproduct,pr=gemm(xt,rlo,policy); t2=clock()
    g,r=np.empty(n),np.empty(n)
    assert out.bound_rows(n,dp(xt),dp(gproduct),dp(berr),1,dp(g))==0
    assert out.bound_rows(n,dp(xt),dp(rproduct),dp(rerr),0,dp(r))==0
    lo,hi,radii=np.empty(n),np.empty(n),np.empty(n)
    assert out.endpoints(n,dp(val),dp(g),dp(r),dp(lo),dp(hi),dp(radii))==0
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo<=val) and np.all(val<=hi)
    gaps=lo[1:]-hi[:-1]
    disjoint=int(np.count_nonzero(lo[1:]>hi[:-1]))
    end=clock()
    row=dict(total_ms=end-tic,solve_ms=tv-tic,verify_ms=end-tv,sparse_ms=t0-tv,
             product1_ms=t1-t0,product2_ms=t2-t1,bound_ms=end-t2,
             chosen1=pg,chosen2=pr,disjoint_gaps=disjoint,nearest_gap_lower_value=float(np.min(gaps)),
             max_radius=float(np.max(radii)),g_norm_bound=float(np.max(g)),lower_sha=sha(lo),upper_sha=sha(hi),
             product1_sha=sha(gproduct),product2_sha=sha(rproduct))
    if save:
        # For the large case scientific inputs and vectors fully determine all
        # matrix operands; store them plus endpoint arrays and selected raw entries.
        np.savez(D/(case+'-endpoints.npz'),values=val,lower=lo,upper=hi,radii=radii,g=g,r=r,berr=berr,rerr=rerr)
        np.save(D/(case+'-eigenvectors.npy'),x,allow_pickle=False)
        rng=np.random.default_rng(381868)
        coords=list(dict.fromkeys([(i*n//10,j*n//10) for i in range(10) for j in range(10)]+[(int(i),int(j)) for i,j in rng.integers(0,n,(128,2))]))
        with (D/(case+'-witness.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(('i','j','axlo','axhi','bxlo','bxhi','rlo','rhi','gproduct','rproduct'))
            for i,j in coords:
                w.writerow((i,j,*[v[i,j].hex() for v in (alo,ahi,blo,bhi,rlo,rhi,gproduct,rproduct)]))
        (D/(case+'-operands.json')).write_text(json.dumps({k:sha(v) for k,v in (('x',x),('blo',blo),('rlo',rlo),('gproduct',gproduct),('rproduct',rproduct))},indent=2))
    return row
def run(case,rounds):
    a,b=[mmread(D/f'ELSES_MATRIX_{case}_{s}.mtx').tocsr() for s in 'AB']
    for z in (a,b):
        z.sort_indices()
        z.indices=z.indices.astype(np.int32)
        z.indptr=z.indptr.astype(np.int32)
        assert np.isfinite(z.data).all() and (z!=z.T).nnz==0
    rng=np.random.default_rng(81751)
    methods={'uniform':0,'group8':8,'group32':32,'frozen':-1}
    gold=None; writer=None
    with (D/(case+'-timings.csv')).open('w',newline='') as f:
        for rep in range(rounds+1):
            order=list(methods) if not rep else rng.permutation(list(methods))
            for seq,method in enumerate(order):
                row=solve_verify(a,b,methods[method],case,save=gold is None)
                hashes=[row[k] for k in ('lower_sha','upper_sha','product1_sha','product2_sha')]
                if gold is None: gold=hashes
                assert hashes==gold
                obs={'case':case,'round':rep,'position':seq,'method':method,**row}
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=obs.keys());writer.writeheader()
                writer.writerow(obs);f.flush()
                print(case,rep,method,'wall',round(row['total_ms'],1),'verify',round(row['verify_ms'],1),'gaps',row['disjoint_gaps'],flush=True)
    alt=eigh(a.toarray(),b.toarray(),eigvals_only=True,driver='gvx',check_finite=False)
    known=np.load(D/(case+'-endpoints.npz'))
    check=dict(driver='gvx',inside=int(np.count_nonzero((alt>=known['lower'])&(alt<=known['upper']))),count=len(alt),max_difference=float(np.max(abs(alt-known['values']))))
    (D/(case+'-second-eigensolver.json')).write_text(json.dumps(check,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('case',choices=['PPE354','PPE3594']);ap.add_argument('--rounds',type=int,default=7)
    args=ap.parse_args()
    (D/'environment.json').write_text(json.dumps(dict(numpy=np.__version__,scipy=scipy.__version__,blas=threadpool_info()),indent=2))
    run(args.case,args.rounds)
