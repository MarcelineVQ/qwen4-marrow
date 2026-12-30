"""How much the old and new picture programs fetch from the card's memory: groups run side by side as on an RTX 3060 (28 units, 3 MB of L2), least
recently used out. A model of the card, not a measurement. uv run --no-project --python 3.13 --with numba --with 'numpy<2.5' traffic.py [PATCHES]"""
import sys, numpy as np
from numba import njit
LINE=128; SETS=1536; WAYS=16  # 3 MB
@njit(cache=False)
def run(jobs, per, base, size, step, stride, steps, slots, x, y):
    # jobs: for each (group, reader r): start line and count for step s = base[r] + index*size[r] + s*step[r]; rows of 'stride'
    tag=np.full((SETS,WAYS),-1,np.int64); age=np.zeros((SETS,WAYS),np.int64); clock=0; miss=0; asked=0
    n=x*y; at=np.zeros(slots,np.int64); who=np.full(slots,-1,np.int64); nxt=0; live=0
    for k in range(slots):
        if nxt<n: who[k]=nxt; nxt+=1; live+=1
    while live:
        for k in range(slots):
            g=who[k]
            if g<0: continue
            gx,gy=g%x,g//x; s=at[k]
            for r in range(jobs.shape[0]):
                rows,bytes_,usex=jobs[r,0],jobs[r,1],jobs[r,2]
                i=(gx if usex==1 else gy)
                if usex==1 or usex==0: b=base[r]+i*size[r]+s*step[r]
                else: b=base[r]+gy*size[r]+s*step[r]
                for q in range(rows):
                    a=b+q*stride[r]
                    for l in range(a//LINE,(a+bytes_-1)//LINE+1):
                        asked+=1; h=(l*2654435761>>7)%SETS; clock+=1; hit=-1; old=0
                        for w in range(WAYS):
                            if tag[h,w]==l: hit=w; break
                            if age[h,w]<age[h,old]: old=w
                        if hit<0: miss+=1; hit=old; tag[h,hit]=l
                        age[h,hit]=clock
            at[k]+=1
            if at[k]>=steps:
                at[k]=0
                if nxt<n: who[k]=nxt; nxt+=1
                else: who[k]=-1; live-=1
    return asked*LINE/1e9, miss*LINE/1e9
A=lambda *v: np.array(v,np.int64)
n=int(sys.argv[1]) if len(sys.argv)>1 else 8160
G=1<<33
def mult(new,vec,cols,rows,slots):
    side=128 if new else 64; wide=32 if new else 16; xb=2 if new else 4
    X,Y=(-(-vec//side),-(-rows//side)) if new else (-(-rows//side),-(-vec//side))
    # x reader indexed by vectors, weights by rows
    jobs=np.array([[side,wide*xb,1 if new else 0],[side,wide*2,0 if new else 1]],np.int64)
    return run(jobs,0,A(0,G),A(side*cols*xb,side*cols*2),A(wide*xb,wide*2),A(cols*xb,cols*2),-(-cols//wide),slots,X,Y)
def look(new,slots):
    side=128 if new else 64; X,Y=(-(-n//side),16) if new else (16,-(-n//side))
    steps=-(-n//64); head=n*160
    use=0 if new else 1
    if new: return run(np.array([[64,160,use],[64,144,use]],np.int64),0,A(0,G),A(head,head),A(64*160,64*160),A(160,160),steps,slots,X,Y)
    a=run(np.array([[64,160,use]],np.int64),0,A(0),A(head),A(64*160),A(160),steps,slots,X,Y)
    b=run(np.array([[64,160,use],[64,160,use]],np.int64),0,A(0,G),A(head,head),A(64*160,64*160),A(160,160),steps,slots,X,Y)
    return a[0]+b[0],a[1]+b[1]
tot={}
for new in (0,1):
    slots=56 if new else 112; name="new" if new else "old"; s=[0,0]; L=2048
    def add(what,r,times=1):
        s[0]+=r[0]*times; s[1]+=r[1]*times; print(f"{name} {what:18} asked {r[0]*times:7.2f} GB, from memory {r[1]*times:7.2f} GB a layer")
    add("qkv",mult(new,min(L,n),1152,3456,slots),n/min(L,n)); add("up",mult(new,min(L,n),1152,4304,slots),n/min(L,n)); add("down",mult(new,min(L,n),4304,1152,slots),n/min(L,n)); add("out",mult(new,n,1152,1152,slots)); add("look",look(new,slots))
    print(f"{name}: 27 layers {s[1]*27:.0f} GB from memory = {s[1]*27/340:.2f} s at 340 GB/s; asked {s[0]*27:.0f} GB")
