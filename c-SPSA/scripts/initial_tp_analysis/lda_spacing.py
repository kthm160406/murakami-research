import json,glob,sys,numpy as np
rows=[]
for d in sys.argv[1:]:
    for f in glob.glob(d+"/selection/trial*_lda_greedy_N52/columns.json")+glob.glob(d+"/selection/trial*_random_N52/columns.json"):
        j=json.load(open(f)); c=np.array(j["columns_in_selection_order"])
        r,q=c//128,c%128
        D=np.maximum(abs(r[:,None]-r[None]),abs(q[:,None]-q[None])).astype(float); np.fill_diagonal(D,1e9)
        rows.append((j["method"],j["trial_index"],D.min(),(D.min(1)<=1).sum(),(D.min(1)<10).sum()))
for m in ["lda_greedy","random"]:
    R=[x for x in rows if x[0]==m]
    print(m,len(R),"min距離の中央値",np.median([x[2] for x in R]),"最小",min(x[2] for x in R),
          "隣接(<=1)画素数 平均",np.mean([x[3] for x in R]),"10px未満に相手がいる画素 平均",np.mean([x[4] for x in R]))
