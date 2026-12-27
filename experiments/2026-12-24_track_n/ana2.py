import sqlite3,collections,re,sys
c=sqlite3.connect(sys.argv[1]); S=dict(c.execute("select id,value from StringIds"))
K=c.execute("select start,end,shortName,demangledName,gridX,gridY,gridZ,blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
end=max(k[1] for k in K); lo2=end-3.63e9; prev=max(k[1] for k in K if k[1]<lo2)
for name,lo,hi in (("MP2",lo2,end),("SCF",prev-5.46e9,prev)):
    q=collections.defaultdict(list)
    for k in K:
        n=S[k[3]]
        if k[1]>lo and k[0]<hi and S[k[2]]=='Kernel2': q[re.sub(r"\s+"," ",n)[:420]].append((k[1]-k[0])/1e6)
    print("==",name)
    for n,v in sorted(q.items(),key=lambda x:-sum(x[1]))[:6]:
        v.sort(); print(f"{sum(v):.0f} ms, {len(v)} calls, median {v[len(v)//2]:.2f}, max {v[-1]:.2f}\n   {n}")
print("== modules of Kernel2 callers")
try:
    q=collections.Counter()
    for a,b,cc in c.execute("select k.start,k.end,k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k where k.start>? and k.shortName in (select id from StringIds where value='Kernel2')",(prev-5.46e9,)): q[cc]+=1
    print(len(q)); print([r[0] for r in c.execute("select name from sqlite_master where type='table'")])
except Exception as e: print(e)
