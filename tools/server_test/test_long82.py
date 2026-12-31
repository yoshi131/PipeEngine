"""CPU bounds and partition math. Does not load the GPU library."""
import numpy as np
from pathlib import Path
src=Path(__file__).resolve().parents[2]/"src/muse"
s=(src/"engine.cu").read_text("utf8")
assert "exec21[10]" in s and "2*bucket80()" in s
kernel=(src/"merge80.cuh").read_text("utf8")
assert "count>parts" in kernel and "!(den>0.f)||!isfinite(value)" in kernel
assert "hits21[10]" in s and "extra21[10]" in s
for parts in (256,512,1024):
    for n,valid in ((0,False),(parts*64,True),(parts*64+1,False)):
        assert (0 < (n+63)//64 <= parts) == valid
seen={}
for pos in range(2048,65536-16+1):
    b=next(i for i in range(1,5) if pos+16<=4096<<i)
    parts=128<<(b-1)
    for rows in (8,16):
        idx=2*b+int(rows==16)
        assert idx<10 and seen.setdefault(idx,(rows,parts))==(rows,parts)
        assert rows*2*parts*2080<=2*2048*19968
    for level in range(16):
        n=pos+level+1
        count=(n+63)//64
        assert 1<=count<=parts and count-max(0,n-2048)//64<=33
assert len(seen)==8
rng=np.random.default_rng(80)
for count in (128,129,255,256,257,511,512,513,1016,1023,1024):
    # Partial output and denominator for each tile have the same local max.
    peaks=rng.uniform(-35,35,count).astype("f")
    den=rng.uniform(1,64,count).astype("f")
    v=rng.normal(size=(count,128)).astype("f")
    g=rng.uniform(-3,3,128).astype("f")
    f=np.exp(peaks.astype("d")-peaks.max())
    ref=(f@v)/(f@den)/(1+np.exp(-g.astype("d")))
    scale=np.exp(peaks-peaks.max())
    padded=np.zeros((1024,128),"f")
    padded[:count]=scale[:,None]*v
    sums=padded.reshape(-1,8,128).sum(0)
    ds=np.zeros(1024,"f")
    ds[:count]=scale*den
    got=sums.sum(0)/ds.reshape(4,256).sum(0).sum()/(1+np.exp(-g))
    np.testing.assert_allclose(got,ref,rtol=1e-4,atol=2e-6)
print("PASS bucket, live counts, workspace, window, reduction")
