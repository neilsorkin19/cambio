"""Alternate rule-led examples, neural training, and game-level selection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_engine import play_game
from cambio_neural import DIMS, HEADS, TABLES, TEACHER, NeuralPlayer, round_factory, training_examples


def fixtures(seed, count):
    rng = Random(seed)
    rows = []
    for i in range(count):
        enemies = ["baseline","repeat_evolved",rng.choice(["cautious","early_peek","scoreboard","evolved"])]
        rng.shuffle(enemies)
        rows.append((rng.getrandbits(63),i%4,tuple(enemies)))
    return rows


def collect(task):
    seed, index = task
    examples = training_examples()
    bots = [STYLES[name] for name in ("baseline","cautious","scoreboard","repeat_evolved")]
    bots[index%4] = NeuralPlayer(examples=examples)
    play_game(bots,seed,round_factory=round_factory(seed,TABLES["physical"]))
    return examples


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-35,35)))


def imitate(sets, rng, epochs):
    x = np.asarray([p[0] for group in sets for p in group],dtype=np.float32)
    y = np.asarray([p[1] for group in sets for p in group],dtype=np.float32)
    heads = np.repeat(np.arange(3), [len(g) for g in sets])
    order = rng.permutation(len(y))
    hold = order[:len(y)//7]
    train = order[len(hold):]
    weights = []
    for before, after in zip(DIMS,DIMS[1:]):
        weights.extend([rng.normal(0,(2/before)**.5,(before,after)).astype(np.float32),
                        np.zeros(after,dtype=np.float32)])
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    steps=0
    for _ in range(epochs):
        for ids in np.array_split(rng.permutation(train), max(1,len(train)//192)):
            w1,b1,w2,b2,w3,b3=weights
            data=x[ids]
            a=np.maximum(data@w1+b1,0)
            b=np.maximum(a@w2+b2,0)
            heads_batch=heads[ids]
            out=np.zeros((len(ids),3),np.float32)
            out[np.arange(len(ids)),heads_batch]=(sigmoid((b@w3+b3)[np.arange(len(ids)),heads_batch])-y[ids])/len(ids)
            db=(out@w3.T)*(b>0)
            da=(db@w2.T)*(a>0)
            grads=[data.T@da,da.sum(axis=0),a.T@db,db.sum(axis=0),b.T@out,out.sum(axis=0)]
            steps+=1
            for w,m,v,g in zip(weights,first,second,grads):
                m *= .9
                m += .1*g
                v *= .999
                v += .001*g*g
                w -= .002*(m/(1-.9**steps))/(np.sqrt(v/(1-.999**steps))+1e-7)
    pred=(np.maximum(np.maximum(x[hold]@weights[0]+weights[1],0)@weights[2]+weights[3],0)
          @weights[4]+weights[5])[np.arange(len(hold)),heads[hold]]>=0
    metrics={}
    for i,name in enumerate(HEADS):
        use=heads[hold]==i
        positive=y[hold][use].astype(bool)
        picked=pred[use]
        metrics[name]={"n":int(use.sum()),"accuracy":float((picked==positive).mean()),
                       "positive_recall":float(picked[positive].mean()) if positive.any() else None,
                       "positive_rate":float(positive.mean())}
    return tuple(weights), metrics


def game(task):
    seed, seat, opponents, table_name, candidate = task
    players=[STYLES[n] for n in opponents]
    players.insert(seat,STYLES[candidate] if isinstance(candidate,str) else NeuralPlayer(candidate))
    match=play_game(players,seed,round_factory=round_factory(seed,TABLES[table_name]))
    rounds=match["rounds"]
    calls=Counter(c["status"] for r in rounds for c in r["calls"] if c["player"]==seat)
    placement=Counter()
    for r in rounds:
        placement.update(r["placements"])
    return dict(seed=seed,seat=seat,start=int(seat==rounds[0]["starter"]),
                win=int(seat==match["winner"]), score=match["totals"][seat],
                rounds=len(rounds), turns=sum(r["turns"] for r in rounds),
                calls=calls["success"]+calls["fail"], failures=calls["fail"],
                contests=sum(r["counts"].get("timed_contest",0) for r in rounds),
                forgotten_own=placement["own_forgotten"],forgotten_rival=placement["rival_forgotten"])


def evaluate(pool, source, conditions, candidate):
    tasks=[(*f,conditions[i%len(conditions)],candidate) for i,f in enumerate(source)]
    return list(pool.map(game,tasks,chunksize=6))


def mutate(weights, rng, scale):
    return tuple(w + rng.normal(0,scale*(.45 if i<4 else 1),w.shape).astype(np.float32)
                 for i,w in enumerate(weights))


def evolve(pool, clone, rng, seed, generations, population, games):
    history=[]
    parents=[clone]
    conditions=["physical","forgetful","instant"]
    for generation in range(generations):
        trials=list(parents)
        if not any(candidate is clone for candidate in trials):
            trials.append(clone)
        while len(trials)<population:
            scale=rng.choice([.018,.035,.065,.11])
            root=parents[int(rng.integers(len(parents)))]
            trials.append(mutate(root,rng,scale))
        deals=fixtures(seed+generation+101,games)
        evaluated=[]
        jobs=[(*deal,conditions[j%len(conditions)],weights)
              for weights in trials for j,deal in enumerate(deals)]
        output=list(pool.map(game,jobs,chunksize=6))
        for i,weights in enumerate(trials):
            result=output[i*games:(i+1)*games]
            wins=sum(r["win"] for r in result)
            score=np.mean([r["score"] for r in result])
            evaluated.append((wins,-score,i,weights))
        evaluated.sort(key=lambda p:(-p[0],-p[1]))
        parents=[r[3] for r in evaluated[:3]]
        for standing,(wins,negative,i,_) in enumerate(evaluated,1):
            history.append(dict(generation=generation+1,rank=standing,candidate=i,wins=wins,
                                games=games,mean_score=-negative))
        print(f"Generation {generation+1}: {evaluated[0][0]}/{games} wins",flush=True)
    # Selection of finalists is separate from the reported test seeds.
    playoff=fixtures(seed+205000,200)
    runs=[evaluate(pool,playoff,conditions,w) for w in parents]
    selected=max(range(len(runs)),key=lambda i:sum(r["win"] for r in runs[i]))
    return parents[selected],history,[sum(r["win"] for r in results) for results in runs]


def write(path, rows):
    with path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw, seed):
    rows=[]
    for env in TABLES:
        group={k:[r for r in raw if r["table"]==env and r["policy"]==k]
               for k in ("evolved","baseline","imitation","neural")}
        size=len(group["evolved"])
        boot=np.random.default_rng(seed).integers(0,size,size=(3000,size))
        ref=np.array([r["win"] for r in group["evolved"]])
        for k,records in group.items():
            w=np.array([r["win"] for r in records])
            d=w-ref
            lo,hi=np.quantile(d[boot].mean(axis=1),(.025,.975))
            rows.append(dict(table=env,policy=k,n=size,wins=w.sum(),win_rate=w.mean(),
                             delta=d.mean(),lo=lo,hi=hi,
                             mean_score=np.mean([r["score"] for r in records]),
                             failure=sum(r["failures"] for r in records)/max(1,sum(r["calls"] for r in records)),
                             contests=np.mean([r["contests"] for r in records])))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--generations",type=int,default=7)
    p.add_argument("--population",type=int,default=9)
    p.add_argument("--evolution-games",type=int,default=80)
    p.add_argument("--examples",type=int,default=120)
    p.add_argument("--test-games",type=int,default=500)
    p.add_argument("--seed",type=int,default=7184725)
    p.add_argument("--output",type=Path,default=Path("cambio_neural_results"))
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(a.seed)
    rand=Random(a.seed)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        teaching=training_examples()
        jobs=[(rand.getrandbits(63),i) for i in range(a.examples)]
        for dataset in pool.map(collect,jobs,chunksize=3):
            for dst,src in zip(teaching,dataset):
                dst.extend(src)
        clone, metrics=imitate(teaching,rng,26)
        print("Fit",sum(map(len,teaching)),"decisions",metrics,flush=True)
        best,history,playoff=evolve(pool,clone,rng,a.seed,a.generations,a.population,a.evolution_games)
        write(a.output/"evolution.csv",history)
        np.savez(a.output/"models.npz",**{f"{tag}_{i}":w for tag,weights in
                                         (("neural",best),("imitation",clone)) for i,w in enumerate(weights)})
        (a.output/"training.json").write_text(json.dumps({"imitation":metrics,"playoff_wins":playoff,
                                                         "training_examples":list(map(len,teaching)),
                                                         "seed":a.seed},indent=2))
        setup=fixtures(a.seed+900000,a.test_games)
        raw=[]
        for env in TABLES:
            for label,policy in (("evolved","evolved"),("baseline","baseline"),("imitation",clone),("neural",best)):
                games=evaluate(pool,setup,[env],policy)
                raw.extend({"table":env,"policy":label,**game} for game in games)
                print(env,label,sum(r["win"] for r in games),"/",len(games),flush=True)
            write(a.output/"games.csv",raw)
        write(a.output/"summary.csv",summarize(raw,a.seed))


if __name__=="__main__":
    main()
