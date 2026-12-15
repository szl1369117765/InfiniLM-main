"""Strict post-generation ID audit. No imports by the model code."""
import json,sys,hashlib
from pathlib import Path
def read(p):return json.loads(p.read_text())
def digest(x):return hashlib.sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
def compare(d,L,N,it):
    ref=Path("vs1" if L==128 else "longv1")/"vllm-bfloat16"
    name=f"16-{L}-prompt.json"
    p=read(d/name)
    assert p==read(ref/name) and len(set(map(tuple,p)))==16 and all(len(r)==L for r in p)
    full=read(ref/f"16-{L}-tokens-{it}.json")
    assert len(full)==16 and all(len(row)==L for row in full)
    a=[r[:N] for r in full]
    b=read(d/f"16-{L}-{N}-tokens-{it}.json")
    assert len(b)==16 and all(len(row)==N for row in b)
    assert all(type(t)==int and 0<=t<73448 for data in [a,b] for row in data for t in row)
    pos=[next((j+1 for j,(x,y) in enumerate(zip(u,v)) if x!=y),None) for u,v in zip(a,b)]
    return dict(input=L,output=N,iteration=it,equal=pos.count(None),first_mismatch=pos,same_ids=sum(x==y for u,v in zip(a,b) for x,y in zip(u,v)),prompt_sha256=digest(p),reference=digest(a),candidate=digest(b))
if __name__=="__main__":
    for tag in sys.argv[1:]:
        d=Path(tag)
        results=[]
        for f in sorted(d.glob("16-*-*-tokens-*.json")):
            _,l,n,_,r=f.stem.split("-")
            t=compare(d,int(l),int(n),int(r))
            results.append(t)
            print(tag,l,n,r,t["equal"],t["same_ids"],t["first_mismatch"])
        assert results
        (d/"audit.json").write_text(json.dumps(results,indent=2))
        passed=(len(results)==15 and all(x['equal']==16 for x in results) and {(x["input"],x["output"],x["iteration"]) for x in results}=={(l,l,i) for l in (128,1024,4096) for i in range(1,6)})
        print("5x complete",passed)
        if not passed:sys.exit(1)
