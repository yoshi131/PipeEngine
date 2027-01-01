import ctypes as c
import time
import numpy as np
import gguf.quants as qt
from prefill_policy import retained_prefix

P=c.c_void_p
V,H,EOS=202048,6656,(200001,200008)
def need(ok,msg):
    if not ok:raise ValueError(msg)
def books():
    values=[]
    for name in 'IQ1_S IQ2_S IQ2_XS IQ2_XXS IQ3_S IQ3_XXS'.split():
        q=getattr(qt,name)
        q.init_grid()
        values.append(q.grid.ravel())
    values.append(np.array(qt.IQ4_NL.kvalues))
    v=np.concatenate(values)
    need(v.size==33808 and np.array_equal(v,v.astype('i1')),'book size')
    return v.astype('i1')

def adapter(bundle):
    target,draft,w,d,embed,mask=bundle
    # The order matches the CUDA Kind enum. Do not mutate legacy descriptors.
    kinds=(0,29,19,22,17,16,21,18,23,42,10,11,12,8,30)
    def convert(src):
        dest=type(src)()
        for i,t in enumerate(src):
            dest[i]=type(t)(t.data,t.bytes,kinds.index(t.type))
        return dest
    need(0<=mask<V and embed.data.nbytes==2*V*H,'model')
    return bundle,convert(w),convert(d),embed.data.view('<u2').reshape(V,H),mask

def bind(lib):
    for name,ret,args in [('start112',P,[P,P,P,c.c_int,P]),('run156',c.c_int,[P,P,c.c_int,P,c.c_int,c.c_int,c.c_int,P,P,c.c_int]),
                          ('commit95',c.c_int,[P,c.c_int]),('close95',c.c_int,[P]),('last_error',c.c_char_p,[])]:
        fn=getattr(lib,name)
        fn.argtypes=args
        fn.restype=ret
    return lib

def parse(out,tree,room,parents):
    n=int(out[0])
    need(1<=n<=room,'output count')
    emitted=out[1:1+n].tolist()
    path=out[17:17+n].tolist()
    need(path[0]==0 and all(0<=v<16 for v in path),'path')
    need(all(0<=v<V for v in emitted) and not set(EOS).intersection(emitted[:-1]),'tokens')
    for j in range(1,n):
        need(parents[path[j]]==path[j-1] and emitted[j-1]==tree[path[j]],'noncausal selection')
    return emitted,path

def chunks156(total,flags):
    width=1024
    start=0
    while start<total:
        left=total-start
        take=4096 if left>=4096 else width if left>=width else 128 if left>=128 else min(64,left)
        yield start,start+take
        start+=take

def reuse(old,ids,high):
    keep=0
    for a,b in zip(old,ids[:-1]):  # always recompute final logits
        if a!=b:break
        keep+=1
    if high>4096 and keep<high-4096+2047:return 0
    return keep

def prepare_rows156(table,tokens,mask):
    need(all(0<=i<V for i in tokens),'embedding')
    if len(tokens)==4096 and mask&1:
        unique,index=np.unique(tokens,return_inverse=True)
        if len(unique)<=3584:
            return np.ascontiguousarray(table[unique]),np.ascontiguousarray(index,dtype='<i4')
    return np.ascontiguousarray(table[tokens]),None


def prompt_rows(table, ids, start, stop, flags, blocks):
    """Overlay only positions in this prefill slice. Repeated patch IDs have distinct rows."""
    tokens = ids[start:stop]
    overlap = [(pos, rows) for pos, rows in blocks
               if pos < stop and pos + len(rows) > start]
    if not overlap:
        return prepare_rows156(table, tokens, flags)
    # Advanced indexing gathers a private copy, without coalescing equal tokens.
    x, _ = prepare_rows156(table, tokens, 0)
    for pos, rows in overlap:
        lo, hi = max(start, pos), min(stop, pos + len(rows))
        x[lo-start:hi-start] = rows[lo-pos:hi-pos]
    return x, None


class Resident:
    flags156=11
    copied156=()
    # The host assigns a trusted conversation identity. None disables sharing.
    scope=None
    owner=None
    committed=()
    high=0
    cursor=0
    cached=0
    closed=False
    def __init__(self,lib,bundle):
        self.data,ts,df,self.table,self.mask=adapter(bundle)
        lut=books()
        self.lib=bind(lib)
        lib.resume156.argtypes=[P,c.c_int,c.c_int,c.c_int]
        lib.resume156.restype=c.c_int
        lib.select156.argtypes=[P,c.c_int]
        lib.select156.restype=c.c_int
        lib.changed156.argtypes=[P]
        lib.changed156.restype=c.c_int
        stats=np.zeros(2,'i4')

        self.state=lib.start112(ts,lut.ctypes.data,df,0,stats.ctypes.data)
        if not self.state:raise RuntimeError(lib.last_error())
        from concurrent.futures import ThreadPoolExecutor
        self.pool156=ThreadPoolExecutor(max_workers=1)
        self.total=0
        self.initial=int(stats[1])
        need(stats[0]==171 and self.initial>0,'weights')
    traces=()
    def select(self,mask):
        self.flags156=11
        self.owner=None
        need(self.lib.select156(self.state,mask)==mask,'selection')
    def close(self):
        if self.closed:return
        self.closed=True
        self.pool156.shutdown(wait=True)
        need(self.lib.close95(self.state)==self.total,'replays')
    def generate(self,ids,cap,sampler=None,image_rows=()):
        lib=self.lib
        state=self.state
        self.tick()
        scope=self.scope
        keep=reuse(self.committed,ids,self.high) if scope is not None and scope==self.owner else 0
        self.common=keep
        keep=retained_prefix(len(ids),keep,self.high)
        self.owner=None
        self.committed=()
        self.cached=keep
        flags=self.flags156
        self.copied156=[]
        parts=[(a+keep,b+keep) for a,b in chunks156(len(ids)-keep,0)]
        self.parts=[b-a for a,b in parts]
        def submit(i):
            if flags&8 and i<len(parts):
                a,b=parts[i]
                if b-a==4096:return self.pool156.submit(prompt_rows,self.table,ids,a,b,flags,image_rows)
            return None
        future=submit(0)
        self.free=lib.resume156(state,self.cursor,keep,len(ids))
        if not keep:self.high=0
        need(self.free>0,'reset')
        out=np.zeros(33,'i4')
        self.traces=[]
        times=np.zeros(689,'u8')
        position=keep
        def run(tokens,mode,room=0,prepared=None):
            nonlocal position
            x,idx=prepared if prepared is not None else prepare_rows156(self.table,tokens,0)
            if mode<2:self.copied156.append(len(x))
            rc=lib.run156(state,x.ctypes.data,len(tokens),out.ctypes.data,mode,tokens[0],room,times.ctypes.data,
                          idx.ctypes.data if idx is not None else None,len(x) if idx is not None else 0)
            if rc<0:raise RuntimeError(lib.last_error())
            if mode<2:
                position+=len(tokens)
                if len(tokens)==4096:self.traces.append(times.copy())
            need(rc==position,'position')
        for i,(j,stop) in enumerate(parts):
            self.tick()
            tokens=ids[j:stop]
            prepared=future.result() if future is not None else prompt_rows(self.table,ids,j,stop,flags,image_rows)
            future=submit(i+1)
            run(tokens,int(stop==len(ids)),len(ids),prepared)
            del prepared
        if sampler is not None:
            scores = np.empty(V, dtype=np.float32)
            def draw():
                need(lib.logits127(state, scores.ctypes.data) == 1, "target logits")
                return sampler(scores)
            g = [draw()]
        else:
            g = [int(out[0])]
        self.first=time.perf_counter()
        self.rounds=0
        self.cursor=position
        yield g
        while len(g)<cap and g[-1] not in EOS:
            self.tick()
            if sampler is not None:
                # Advance the target by the sampled token, without draft acceptance.
                need(lib.resume156(state, position, position, position + 1) > 0, "resume")
                run([g[-1]], 1, position + 1)
                g.append(draw())
                self.rounds += 1
                self.cursor = position
                yield g
                continue
            run([g[-1]]+[self.mask]*15,2)
            chain,parents=out[:16].tolist(),out[16:32].tolist()
            need(chain[0]==g[-1] and parents[0]==-1 and all(0<=parents[i]<i for i in range(1,16)),'tree')
            room=min(16,cap-len(g))
            run(chain,3,room)
            emitted,path=parse(out,chain,room,parents)
            position+=len(emitted)
            need(lib.commit95(state,len(emitted))==position,'commit')
            g.extend(emitted)
            self.total+=1
            self.rounds+=1
            self.cursor=position
            yield g
        need(position==len(ids)+len(g)-1,'uncommitted tail')
        self.cursor=position
        self.high=max(self.high,position)
        if scope is not None:
            self.committed=tuple(ids)+tuple(g[:-1])
            self.owner=scope

    def stream_infer(self, tokens, cap, tick, scope, settings, progress, image_rows=()):
        if settings.sampling:
            return self.sample(tokens, cap, tick, scope, settings, progress, image_rows=image_rows)
        return self.infer(tokens, cap, tick, scope, progress=progress, image_rows=image_rows)

    def sample(self, tokens, cap, tick, scope, settings, progress=None, image_rows=()):
        from muse_sampling import Sampler
        if not hasattr(self.lib, "logits127"):
            raise ValueError("Missing target logits")
        if isinstance(self.lib, c.CDLL):
            self.lib.logits127.argtypes = [P, P]
            self.lib.logits127.restype = c.c_int
        return self.infer(tokens, cap, tick, scope, Sampler(settings, tokens), progress, image_rows)

    def infer(self,tokens,cap,tick,scope,sampler=None,progress=None,image_rows=()):
        if self.closed:raise RuntimeError('session closed')
        if not tokens or type(cap)!=int or cap<1 or len(tokens)+cap+16>65536:
            raise ValueError('context')
        self.scope=None if image_rows else scope
        self.tick=tick
        start=time.perf_counter()
        try:
            for ids in self.generate(tokens,cap,sampler,image_rows):
                if progress is not None:
                    progress(ids)
            end=time.perf_counter()
            need(all(0<=v<V for v in ids),'output')
            return dict(ids=ids,stop='eos' if ids[-1] in EOS else 'cap',rounds=[],
                        seed_ms=1000*(self.first-start),decode_ms=1000*(end-self.first))
        except BaseException:
            self.close()
            raise
