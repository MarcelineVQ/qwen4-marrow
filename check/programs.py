"""The time each program takes a writing round, in two recordings of `check/record.sh`: programs.py A.sqlite B.sqlite [PATTERN]. A round starts at each program that scores the words; rounds over 60 ms (reading) are left out."""
import sqlite3,sys,collections,re
def read(f):
    c=sqlite3.connect(f"file:{f}?mode=ro",uri=True)
    k=c.execute("select s.value,start,end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by start").fetchall()
    e=[i for i,r in enumerate(k) if r[0].startswith("pick")]; N=0; t=collections.Counter(); n=collections.Counter(); wall=0
    for a,b in zip(e,e[1:]):
        r=k[a+1:b+1]
        if (r[-1][2]-k[a][2])/1e6>=60 or len(r)<=300: continue
        N+=1; wall+=r[-1][2]-k[a][2]
        for x in r: t[x[0]]+=x[2]-x[1]; n[x[0]]+=1
    return N,wall/N/1e3,{a:b/N/1e3 for a,b in t.items()},{a:b/N for a,b in n.items()}
A,B=read(sys.argv[1]),read(sys.argv[2]); p=sys.argv[3] if len(sys.argv)>3 else "."
print(f"rounds {A[0]} and {B[0]}; a round {A[1]:.0f} -> {B[1]:.0f} us; programs {sum(A[2].values()):.0f} -> {sum(B[2].values()):.0f} us")
for a in sorted({*A[2],*B[2]},key=lambda a:-max(A[2].get(a,0),B[2].get(a,0))):
    x,y=A[2].get(a,0),B[2].get(a,0)
    if re.search(p,a) and max(x,y)>20: print(f"{a:16} {A[3].get(a,0):6.1f} -> {B[3].get(a,0):6.1f} times {x:7.0f} -> {y:7.0f} us "+(f"{100*(y/x-1):+6.1f}%" if x else "   new"))
