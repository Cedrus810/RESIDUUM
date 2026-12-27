C="/path/to/gpu4pyscf_df64/chk/"
def swapf(p):
    lib=ctypes.CDLL(p)
    for m,o in list(sys.modules.items()):
        if m.startswith("gpu4pyscf") and o is not None:
            for a in("libvhf_rys","libgvhf_rys"):
                if hasattr(o,a):setattr(o,a,lib)
L=C+"../gpu4pyscf/lib/libgvhf_rys_%s.so"
libs={"base":L%"base","df64":L%"df64"}
libs.update({t:L%("df64_"+t) for t in("five","all")})

sync=cupy.cuda.Device().synchronize
one=np.array([[0.0,0.0,0.1173],[0.0,0.7572,-0.4692],[0.0,-0.7572,-0.4692]])
waters=16;side=int(np.ceil(waters**(1/3)));atoms=[]
for w in range(waters):
    c,s=np.cos(w),np.sin(w);place=3.0*np.array([w%side,w//side%side,w//side**2])
    for name,x in zip("OHH",one@np.array([[c,s,0],[-s,c,0],[0,0,1]])+place):atoms.append((name,x))
mol=pyscf.M(atom=atoms,basis="def2-tzvpp",verbose=0)
log=open(C+"../bench_ab_16_fixed.log","w");ref=None
def out(s):
    print(s,flush=True);log.write(s+"\n");log.flush()
for label in("base_warm","base","five","all","all","base"):
    swapf(libs[label.split("_")[0]])
    mf=dft.RKS(mol,xc="b3lyp");mf.grids.level=3
    sync();t0=time.time();e=float(mf.kernel());sync();t1=time.time();g=np.asarray(mf.nuc_grad_method().kernel());sync();t2=time.time()
    if ref is None:ref=(e,g)
    out(f"{label:9s} E={e:.12f} |g|={abs(g).max():.10f} cycles={mf.cycles} SCF={t1-t0:.2f}s grad={t2-t1:.2f}s dE={abs(e-ref[0]):.1e} dg={abs(g-ref[1]).max():.1e}")
out("A5DONE");log.close()
