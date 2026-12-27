import json,sys,numpy as np
R='/path/to/residuum/src/arithmetic/rns/generated/basis_s%02d.json'
P={s:int(json.load(open(R%s))['P_hex'],16) for s in range(2,25)}
def smin(q,K):
    for s in range(2,25):
        b=P[s].bit_length()-(2*K).bit_length()
        if not 2*K*2**b<P[s]: b-=1
        if b//2>=q: return s
    return '>24(%d位)'%(2*q+(2*K).bit_length())
K,phi=int(sys.argv[1]),float(sys.argv[2]); M=320
r=np.random.default_rng(int(sys.argv[3]))
f=lambda:np.abs((r.random((M,K))*2-1)*.5*np.exp(phi*r.standard_normal((M,K))))
A,B=f(),f()                                  # 都按 向量 x K 存
pe=lambda x:np.exp2(np.floor(np.log2(x)))
S=A@B.T
def need(T): 
    q=int(np.ceil(53+np.log2((T/S).max()))); return f'q={q} s={smin(q,K)}'
o=[]
for nb in (1,4,16,64):
    a,b=A.reshape(M,nb,-1),B.reshape(M,nb,-1)
    T=pe(a.max(2))@b.sum(2).T+a.sum(2)@pe(b.max(2)).T
    q=int(np.ceil(53+np.log2((T/S).max()))); o.append(f'{nb}块 q={q} s={smin(q,K//nb)}')
print(f'K={K} phi={phi:g} Scale2D:',' | '.join(o))
o=[]
As,Bs=-np.sort(-A,1),-np.sort(-B,1)
for t in (0,8,32,128,512):                   # 每行/列剥离最大的 t 个，稠密部分重新定尺度
    ea,eb=pe(As[:,t]),pe(Bs[:,t]); la,lb=As[:,t:].sum(1),Bs[:,t:].sum(1)
    o.append(f't={t} '+need(np.outer(ea,lb)+np.outer(la,eb)))
print('    OutlierSplit:',' | '.join(o))
def lo(X,bits):                              # E5M2：缩放到 [2^14,2^15]，向下取 2 位尾数，含次正规
    x=X/pe(X.max(1))[:,None]*2.**14; p=np.maximum(pe(np.maximum(x,1e-300)),2.**-14)
    return np.floor(x/p*4)/4*p
G=lo(A,0)@lo(B,0).T; T=np.outer(pe(A.max(1)),B.sum(1))+np.outer(A.sum(1),pe(B.max(1)))
Sn=S/np.outer(pe(A.max(1)),pe(B.max(1)))*2.**28
print('    E5M2 下界: 归零',int((G<=0).sum()),'对; 最差 S/G =',round(float((Sn/G).max()),2), need(T*(Sn/G)))
def dig(X,u): return np.minimum(127,np.floor(X/pe(X.max(1))[:,None]*2.**(6+7*u)))*2.**(-6-7*u)
D={(w,u):dig(X,u) for w,X in (('a',A),('b',B)) for u in range(4)}
Sn1=S/np.outer(pe(A.max(1)),pe(B.max(1)))
def planes(name,uv):
    G=np.zeros_like(S)
    for u,v in uv: G=np.maximum(G,D['a',u]@D['b',v].T)
    z=int((G<=0).sum()); 
    print(f'    INT8 饱和窗 {name}: 归零 {z} 对; 最差 S/G = {(Sn1/np.maximum(G,1e-99)).max():.3g}', need(T*(Sn1/G)) if not z else '不可证')
planes('1 面 (0,0)',[(0,0)])
planes('2 面 (0,0)(1,1)',[(0,0),(1,1)])
planes('3 面 (0,0)(1,1)(2,2)',[(0,0),(1,1),(2,2)])
