"""Exhaust panel addressing at alignment, ring and final-block boundaries."""
import itertools

def check():
    cases=0
    for rows in (4,8):
        for cap in (4096,65536):
            for base in [0,1,13,2031,2040,2047,2048,2053,4089,4095,4096,6199,63488,65524]:
                for count in [1,7,16,17,65,139,2047,2048]:
                    if base+count>65536: continue
                    for start in {0, (count-1)//rows*rows, (count//2)//rows*rows}:
                        end=base+min(start+rows,count)
                        first=max(0,base+start+1-2048) if cap==4096 else 0
                        limit=min(end,2048) if cap==4096 else end
                        for step in {0, (limit-1)//16*16, limit//32*16}:
                            panel=(first+step)&~7
                            for warp in range(rows):
                                stop=min(end,base+start+warp+1)
                                begin=max(0,stop-2048) if cap==4096 else 0
                                off=begin+step-panel
                                assert 0<=off<=14 and panel%8==0
                                for i in range(16):
                                    addr=off+i
                                    logical=begin+step+i
                                    if logical>=stop:continue
                                    key=((panel+addr//8*8)&(cap-1))+addr%8
                                    value=(panel+addr)&(cap-1)
                                    assert key==value==logical%cap
                                    assert logical<end
                                    cases+=1
    print("shared key/value checks",cases)

def check_transfers():
    # Enumerate possible aligned panels, including masked key/value lanes.
    # Sizes are bytes. Hardware zero fills the part not copied.
    total=0
    for rows in (4,8):
        writes=[(i//4,(i%4)*8,i//16,(i%16)*8)
                for lane in range(32*rows) for i in range(lane,512,32*rows)]
        assert len({(a,b) for a,b,_,_ in writes})==512
        assert len({(c,d) for _,_,c,d in writes})==512
        assert all((40*a+b)%8==0 and (136*c+d)%8==0 and
                   b+8<=40 and d+8<=136 for a,b,c,d in writes)
        for valid,offset,tail in itertools.product(range(1,33), range(8), range(1,rows+1)):
            key=[i if i<valid else None for i in range(32)]
            staged=[]
            for token in range(0,32,8):
                size=2*min(8,max(0,valid-token))
                assert 0<=size<=16
                staged+=list(range(token,token+size//2))+[None]*(8-size//2)
            assert staged==key
            offsets=[offset+min(warp,tail-1) for warp in range(rows)]
            assert max(offsets)+15<32
            assert all(i==offsets[tail-1] for i in offsets[tail:])
            total+=1
    print("partial-panel cases",total)

if __name__=="__main__":
    check()
    check_transfers()
