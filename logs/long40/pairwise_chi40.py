import itertools, math
def load(p):
    d={}
    for l in open(p):
        if l.startswith("PAULI_NLOC "):
            q=l.split(); d[int(q[1])]=[float(x) for x in q[2:]]
    return d
D="logs/long40/"
runs={"1GPU-first":D+"1gpu_chi40_s40.log","1GPU-repeat":D+"1gpu_chi40_s20_repeat.log","2GPU-first":D+"2gpu_chi40_s40.log","2GPU-repeat":D+"2gpu_chi40_s20_repeat.log"}
R={k:load(v) for k,v in runs.items()}
def mx(a,b,t):
    m=0;w=None
    for i,(x,y) in enumerate(zip(a[t],b[t])):
        if x>1e-3 and y>0:
            v=abs(math.log(y/x))
            if v>m: m=v;w=i
    return m,w
ts=(11,12,13,14,16,18,20)
print("max|L| where n_loc>1e-3"); print("pair".ljust(28)+"  ".join(f"t={t:<6d}" for t in ts))
for a,b in itertools.combinations(runs,2):
    print(f"{a} vs {b}".ljust(28)+"  ".join(f"{mx(R[a],R[b],t)[0]:.1e}" for t in ts))
m,w=mx(R["1GPU-first"],R["1GPU-repeat"],13); print("1GPU first vs repeat, t=13 worst site:", (w//11,w%11) if w is not None else None)
