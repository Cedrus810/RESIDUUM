import sqlite3,collections,re,sys
c=sqlite3.connect(sys.argv[1]); S=dict(c.execute("select id,value from StringIds"))
K=c.execute("select start,end,shortName,demangledName,streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
M=c.execute("select start,end,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
allv=sorted([(a,b) for a,b,*_ in K]+[(a,b) for a,b,*_ in M])
end=max(b for _,b in allv); t0=allv[0][0]
# gaps
e=allv[0][1]; g=[]
for a,b in allv:
    if a-e>60e6: g.append(((e-t0)/1e9,(a-e)/1e9))
    e=max(e,b)
print("GPU idle gaps > 60 ms (at s, length s):",[(round(x,2),round(y,2)) for x,y in g][-25:])
def busy(v,lo,hi):
    t=0;e=lo
    for a,b in v:
        a=max(a,e);b=min(b,hi)
        if b>a: t+=b-a;e=b
    return t/1e9
def cls(n):
    if 'residuum' in n: return 'RESIDUUM'
    if 'cutensor' in n.lower() or 'contraction' in n.lower() : return 'cuTENSOR'
    if 'cublas' in n.lower() or 'gemm' in n.lower(): return 'cuBLAS'
    if 'cusolver' in n.lower() or 'syev' in n.lower(): return 'cuSOLVER'
    return 'other'
mp=float(sys.argv[2]); scf=float(sys.argv[3])
lo2=end-mp*1e9
prev=max(b for _,b in allv if b<lo2)
for name,lo,hi in (("MP2",lo2,end),("SCF",prev-scf*1e9,prev)):
    ks=[k for k in K if k[1]>lo and k[0]<hi]; ms=[m for m in M if m[1]>lo and m[0]<hi]
    print(f"\n== {name}: {(hi-lo)/1e9:.2f} s; a kernel runs {busy([(a,b) for a,b,*_ in ks],lo,hi):.2f} s; kernel or copy {busy(sorted([(a,b) for a,b,*_ in ks]+[(a,b) for a,b,*_ in ms]),lo,hi):.2f} s; {len(ks)} kernels, copies {sum(m[3] for m in ms)/1e9:.1f} GB")
    q=collections.defaultdict(lambda:[0,0]); w=collections.Counter()
    for a,b,s,d,_ in ks:
        n=S[d]; w[cls(n)]+=(b-a)/1e6; r=q[(cls(n),re.sub(r"<.*|\(.*","",re.sub(r"^(void|int) ","",n)).split("::")[-1][:60] if cls(n)!='other' else S[s][:60])]; r[0]+=(b-a)/1e6; r[1]+=1
    print({k:round(v) for k,v in w.most_common()},"ms")
    for k,v in sorted(q.items(),key=lambda x:-x[1][0])[:26]: print(f"  {v[0]:8.1f} ms {v[1]:6d}  {k[0]:9s} {k[1]}")
