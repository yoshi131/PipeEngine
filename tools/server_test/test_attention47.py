"""CPU arithmetic model of attention47. Does not load a DLL or touch a GPU."""
import numpy as np

def main():
    rng=np.random.default_rng(47)
    # MMA m16n8k16 output ownership: four lanes per row, two rows per lane.
    idx=[(lane//4+8*(r//2),n*8+2*(lane%4)+r%2)
         for lane in range(32) for r in range(4) for n in range(16)]
    assert sorted(idx)==list(np.ndindex(16,128))
    worst=0
    for cap,end in [(4096,1),(4096,31),(4096,2048),(4096,2049),
                    (4096,4097),(4096,8199),(65536,4316),(65536,65536)]:
        lo=max(0,end-2048) if cap==4096 else 0
        q=rng.normal(size=(16,128)).astype(np.float16).astype(np.float32)
        k=rng.normal(size=(128,cap)).astype(np.float16).astype(np.float32)
        v=rng.normal(size=(cap,128)).astype(np.float16).astype(np.float32)
        ids=np.arange(lo,end)%cap
        dots=q@k[:,ids]/np.sqrt(128.)
        w=np.exp(dots-dots.max(1,keepdims=True))
        ref=(w@v[ids])/w.sum(1,keepdims=True)
        for tile in (16,32):
            peak=np.full((16,1),-np.inf,np.float32)
            mass=np.zeros_like(peak)
            acc=np.zeros((16,128),np.float32)
            for t in range(lo,end,tile):
                a=np.arange(t,t+tile)
                slots=np.minimum(a,end-1)&(cap-1)
                z=(q@k[:,slots])*np.float32(128**-.5)
                z[:,a>=end]=-np.inf
                hi=np.maximum(peak,z.max(1,keepdims=True))
                scale=np.exp(peak-hi)
                prob=np.exp(z-hi)
                mass=mass*scale+prob.sum(1,keepdims=True)
                acc=acc*scale+prob.astype(np.float16).astype(np.float32)@v[slots]
                peak=hi
            error=np.max(np.abs(acc/mass-ref))
            worst=max(worst,error)
            assert np.isfinite(error) and error<0.001,(cap,end,tile,error)
    print("16 cases; maximum absolute difference",worst)

if __name__=="__main__":
    main()
