import json,sys,csv,os
src,outdir=sys.argv[1],sys.argv[2]
d=json.load(open(src))["data"]["bars"]
for sym,rows in d.items():
    p=os.path.join(outdir,f"{sym.replace('/','-')}.csv")
    old={}
    if os.path.exists(p):
        for r in csv.DictReader(open(p)): old[r["t"]]=r
    for r in rows: old[r["t"]]={k:r.get(k) for k in ("t","o","h","l","c","v","n","vw")}
    with open(p,"w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=["t","o","h","l","c","v","n","vw"]);w.writeheader()
        for k in sorted(old): w.writerow(old[k])
    print(sym,len(rows))
