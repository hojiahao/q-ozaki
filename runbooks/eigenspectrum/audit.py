"""Independent dyadic witnesses and a width audit of saved eigenproblem calls."""
import bisect, csv, itertools, json, math, struct, sys
from collections import Counter,defaultdict
from fractions import Fraction
import numpy as np
from experiment import D, dp, out, enclose, sha
from scipy.io import mmread

P=[p for p in range(251,1,-1) if all(p%i for i in range(2,math.isqrt(p)+1))]
QP=list(itertools.accumulate(P,lambda a,b:a*b))
def widths_by_column(a):
    # Nonzero binary64 values are unsigned significands times powers of two.
    n=a.shape[1]; lo=np.full(n,2000); hi=np.full(n,-2000)
    mask=np.uint64((1<<52)-1)
    for block in np.array_split(a,max(1,(len(a)+31)//32),axis=0):
        u=np.abs(block).view(np.uint64); exp=(u>>np.uint64(52)).astype(np.int32)
        nz=u!=0; m=(u&mask) | ((exp!=0).astype(np.uint64)<<np.uint64(52))
        e=np.maximum(exp,1)-1075
        low_u=m & (~m+np.uint64(1))
        lows=e+(np.frexp(low_u.astype(np.float64))[1]-1)
        # m<=2^53-1, conversion to binary64 is exact.
        highs=e+(np.frexp(m.astype(np.float64))[1]-1)
        lo=np.minimum(lo,np.where(nz,lows,2000).min(axis=0))
        hi=np.maximum(hi,np.where(nz,highs,-2000).max(axis=0))
    return [max(0,int(x)) for x in (hi-lo+1)]
def plan(wa,wb,k,width):
    def parts(w):
        g=defaultdict(list)
        for a in w:g[(a+width-1)//width if width else 0].append(a)
        return [(len(v),max(v)) for v in g.values()]
    logical=padded=fallback=wide_outputs=0
    pset=set()
    rect=0
    for (m,a),(n,b) in itertools.product(parts(wa),parts(wb)):
        rect+=1
        cnt=bisect.bisect_right(QP,2*k*((1<<a)-1)*((1<<b)-1))+1 if min(a,b) else 0
        pset.add(cnt)
        if cnt>len(P) or k*125**2>2**31-1:
            fallback+=1;wide_outputs+=m*n;continue
        logical+=m*n*k*cnt
        padded+=((m+15)//16*16)*((n+15)//16*16)*((k+31)//32*32)*cnt
    return dict(rectangles=rect,fallback_rectangles=fallback,fallback_outputs=wide_outputs,
                modular_work=logical,padded_modular_work=padded,max_required_channels=max(pset))
def exact_dot(a,b):
    # Accumulate unrounded integer products, aligning binary exponents.
    s=0; shift=0
    for x,y in zip(a,b):
        v,d=float(x).as_integer_ratio(); w,e=float(y).as_integer_ratio()
        if v==0 or w==0: continue
        q=(d.bit_length()-1)+(e.bit_length()-1)
        if q>shift:
            s=(s<<(q-shift))+v*w; shift=q
        else:
            s+=(v*w)<<(shift-q)
    return Fraction(s,1<<shift)
def main(case):
    matrices=[mmread(D/f'ELSES_MATRIX_{case}_{s}.mtx').tocsr() for s in 'AB']
    for m in matrices:
        m.sort_indices();m.indices=m.indices.astype('i4');m.indptr=m.indptr.astype('i4')
    a,b=matrices
    x=np.load(D/(case+'-eigenvectors.npy'));n=len(x)
    e=np.load(D/(case+'-endpoints.npz'));lam=e['values']
    alo,ahi=enclose(a,x);blo,bhi=enclose(b,x)
    rlo,rhi=np.empty_like(x),np.empty_like(x);be,rr=np.empty(n),np.empty(n)
    assert out.residual_enclosure(n,*[dp(z) for z in (lam,alo,ahi,blo,bhi,rlo,rhi,be,rr)])==0
    h=json.loads((D/(case+'-operands.json')).read_text())
    assert h['x']==sha(x) and h['blo']==sha(blo) and h['rlo']==sha(rlo)
    assert np.array_equal(be,e['berr']) and np.array_equal(rr,e['rerr'])
    del ahi,bhi,rhi,alo
    wa=widths_by_column(x)
    plans=[]
    for call,w in [('orthogonality',blo),('residual',rlo)]:
        wb=widths_by_column(w)
        for z in (0,8,32):
            plans.append(dict(call=call,bin=z,min_x=min(wa),max_x=max(wa),min_right=min(wb),max_right=max(wb),**plan(wa,wb,n,z)))
    with (D/(case+'-plans.csv')).open('w',newline='') as f:
        dw=csv.DictWriter(f,fieldnames=plans[0]);dw.writeheader();dw.writerows(plans)
    samples=list(csv.DictReader((D/(case+'-witness.csv')).open()))
    for w in samples:
        i,j=int(w['i']),int(w['j'])
        linear=lambda m:exact_dot(m.data[m.indptr[i]:m.indptr[i+1]],
                                  x[m.indices[m.indptr[i]:m.indptr[i+1]],j])
        aa,bb=linear(a),linear(b)
        residual=aa-bb*Fraction(float(lam[j]))
        for exact,l,u in [(aa,'axlo','axhi'),(bb,'bxlo','bxhi'),(residual,'rlo','rhi')]:
            assert Fraction(float.fromhex(w[l]))<=exact<=Fraction(float.fromhex(w[u]))
        for name,src in [('gproduct',blo),('rproduct',rlo)]:
            value=exact_dot(x[:,i],src[:,j])
            assert float(value).hex()==float.fromhex(w[name]).hex() or value==0==float.fromhex(w[name])
    # Re-evaluate the final scalar bound with rational arithmetic for every
    # row, including the center+/-radius outward steps.
    gmax=Fraction(float(e['g'].max()));rmax=Fraction(float(e['r'].max()))
    for i in range(n):
        z=Fraction(float(e['r'][i]))+Fraction(float(e['g'][i]))*rmax/(1-gmax)
        v=Fraction(float(lam[i]))
        assert Fraction(float(e['radii'][i]))>=z
        assert Fraction(float(e['lower'][i]))<=v-z<=v+z<=Fraction(float(e['upper'][i]))
    report=dict(case=case,witness_positions=len(samples),exact_dense_dots=2*len(samples),exact_sparse_and_residual_checks=3*len(samples),exact_scalar_enclosure_checks=n,operand_digests_verified=True)
    print(report,flush=True)
    (D/(case+'-independent-audit.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main(sys.argv[1])
