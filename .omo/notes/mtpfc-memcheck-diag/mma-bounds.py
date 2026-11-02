# Replays native_mtp_q8_fc_mma (mtpfc.patch mma.rs) address arithmetic on the host
# for every CTA/thread and checks global store/load extents. No GPU.
import numpy as np
def check(T):
    windows=(T+127)//128; th=np.arange(256); lane=th%32; warp=th//32
    out_max=-1; out_min=1<<62; written=np.zeros(T*5120,dtype=np.uint8); oob=0
    for block in range(80):
        row0=block*64
        for window in range(windows):
            token0=window*128
            for mi in range(4):
                for ni in range(2):
                    for idx in range(4):
                        ch=row0+mi*16+lane//4+idx//2*8
                        tok=token0+warp*16+ni*8+lane%4*2+idx%2
                        live=tok<T
                        off=tok[live]*5120+ch[live]
                        oob+=int(((off<0)|(off>=T*5120)).sum())
                        np.add.at(written,off,1)
            # stage(): input reads (masked) and code/scale reads, all 160 iterations
            for item in range(4):
                index=th+item*256; tok=token0+index//8; col=index%8*8
                src=np.where(tok<T, tok*10240+159*64+col, 0)
                assert src.max()+8<=T*10240
            r=th//4; c=th%4*16
            assert ((row0+r)*10240+159*64+c+16).max()<=5120*10240
            assert ((row0+np.arange(64))*320+156*2+8).max()<=5120*320
    return oob, int((written==1).sum()), int((written>1).sum()), T*5120
for T in [49,128,1,2047,2048]:
    oob,once,multi,total=check(T)
    print(f"T={T}: out-of-extent stores={oob} unique-written={once}/{total} multiply-written={multi}")
