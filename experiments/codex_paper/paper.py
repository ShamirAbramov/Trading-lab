"""Offline, one frozen model and dataset per ledger. All times UTC epoch seconds."""
import sqlite3, math, hashlib, json, re
from statistics import mean

def require(ok):
    if not ok:
        raise ValueError('invalid experiment or unavailable information')

def number(x):
    return type(x) in (int,float) and math.isfinite(x)

def utc(t):
    return type(t) is int and t > 0

def calibrate(rows, freeze):
    """Rows are out-of-fold development predictions, never paper outcomes."""
    require(utc(freeze) and len(rows)>=3)
    for split,signal,available,p in rows:
        require(split=='development' and utc(signal) and utc(available)
                and signal < available < freeze and number(p) and 0<=p<=1)
    return sorted(x[3] for x in rows)[-(len(rows)//3)]

class Ledger:
    def __init__(self,path,*,sha,model_hash,data_hash,freeze,threshold,cost_pct):
        require(all(isinstance(h,str) and re.fullmatch('[0-9a-f]{%d}'%n,h)
                    for h,n in [(sha,40),(model_hash,64),(data_hash,64)]))
        require(utc(freeze) and number(threshold) and 0<=threshold<=1 and number(cost_pct) and cost_pct>=0)
        config=json.dumps([sha,model_hash,data_hash,freeze,threshold,cost_pct])
        self.run=hashlib.sha256(config.encode()).hexdigest()
        db=self.db=sqlite3.connect(path)
        db.executescript("""
        CREATE TABLE IF NOT EXISTS experiment(id INTEGER PRIMARY KEY CHECK(id=1), config TEXT);
        CREATE TABLE IF NOT EXISTS prediction(key TEXT PRIMARY KEY, features INTEGER, decision INTEGER,
          score REAL,risk_pct REAL,selected INTEGER,signal INTEGER);
        CREATE TABLE IF NOT EXISTS outcome(key TEXT PRIMARY KEY, available INTEGER,gross_r REAL,net_r REAL);
        """)
        with db:
            db.execute('INSERT OR IGNORE INTO experiment VALUES(1,?)',(config,))
        if db.execute('SELECT config FROM experiment').fetchone()[0]!=config:
            db.close()
            raise ValueError('frozen configuration mismatch')
        self.freeze,self.threshold,self.cost=freeze,threshold,cost_pct
        self.model_hash=model_hash

    def predict(self,key,features,decision,score,risk_pct,*,signal=None):
        signal=decision if signal is None else signal
        require(utc(signal) and self.freeze < signal <= decision)
        require(isinstance(key,str) and key.strip() and utc(features) and utc(decision)
                and self.freeze < decision and features<=decision
                and number(score) and 0<=score<=1 and number(risk_pct) and risk_pct>0)
        with self.db:
            self.db.execute('INSERT INTO prediction VALUES(?,?,?,?,?,?,?)',
                            (key,features,decision,score,risk_pct,int(score>=self.threshold),signal))

    def settle(self,key,available,gross_r):
        with self.db:
            row=self.db.execute('SELECT decision,risk_pct FROM prediction WHERE key=?',(key,)).fetchone()
            require(row and utc(available) and available>row[0] and number(gross_r))
            net=gross_r-self.cost/row[1]
            require(number(net))
            self.db.execute('INSERT INTO outcome VALUES(?,?,?,?)',(key,available,gross_r,net))

    def report(self):
        out={}
        for name,flag in [('all',None),('selected',1),('skipped',0)]:
            rows=self.db.execute('SELECT net_r FROM prediction LEFT JOIN outcome USING(key) WHERE ? IS NULL OR selected=?',(flag,flag)).fetchall()
            vals=[v for v, in rows if v is not None]
            out[name]=dict(signals=len(rows),pending=len(rows)-len(vals),mean_net_r=mean(vals) if vals else None)
        return out

def observe(ledger, *, key, signal, features, decision, score, risk_pct, max_age):
    """Accept one timestamped candidate. No future weekly ranks or outcome input."""
    require(utc(signal) and utc(decision) and utc(features) and type(max_age) is int
            and max_age>=0 and 0<=decision-signal<=max_age and features<=decision)
    ledger.predict(key,features,decision,score,risk_pct,signal=signal)
    return score>=ledger.threshold

def model_digest(doc):
    require(isinstance(doc,dict) and doc.get('model'))
    raw=json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def record_event(ledger, doc, provider, symbol, setup, signal_time, *,
                 available_at, max_age, scorer=None, clock=None):
    """Opt-in paper observer for a caller-supplied offline market snapshot."""
    from datetime import datetime
    import time
    if scorer is None:
        from tradinglab.ml_us import score_event as scorer
    clock=time.time if clock is None else clock
    require(model_digest(doc)==ledger.model_hash)
    require(isinstance(symbol,str) and re.fullmatch('[A-Z0-9.-]+',symbol))
    stamp=datetime.fromisoformat(signal_time)
    require(stamp.tzinfo is not None and stamp.microsecond==0)
    signal=int(stamp.timestamp())
    started=int(clock())
    require(utc(available_at) and signal>ledger.freeze and available_at<=started
            and type(max_age) is int and 0<=started-signal<=max_age)
    result=scorer(doc,provider,symbol,setup,signal_time)
    require(isinstance(result,dict) and result.get('kind')==doc.get('kind','logit'))
    require(model_digest(doc)==ledger.model_hash)
    decision=int(clock())
    require(decision>=started)
    key=f'{symbol}:{signal}'
    selected=observe(ledger,key=key,signal=signal,features=available_at,
                     decision=decision,score=result.get('prob'),
                     risk_pct=setup.get('risk_pct'),max_age=max_age)
    return dict(key=key,run=ledger.run,selected=selected,prob=result['prob'])
