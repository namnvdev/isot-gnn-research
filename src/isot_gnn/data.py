"""Data lineage, deterministic preprocessing and selection (no label as feature)."""
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import re
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

REFS = [("True",332),("True",344),("True",417),("Fake",33),("Fake",9257),("Fake",9261)]
REFERENCE_TITLES = [
    "EU warns Trump against recognizing Jerusalem as Israeli capital",
    "Trump delays announcement on whether U.S. embassy to be moved to Jerusalem",
    "Trump weighs recognizing Jerusalem as Israel's capital: officials",
    "Trump Only Cares About Trump; Why He Is Recognizing Jerusalem Today",
    "WATCH: 3 PRESIDENTS Before Trump Promised To Move U.S. Embassy To Jerusalem",
    "WHY TRUMP IS RIGHT To Recognize Jerusalem As Israel’s Capital",
]
TOKEN = re.compile(r"[a-z]{2,}")
DATELINE = re.compile(r"^.{0,80}?\(Reuters\)\s*[-–—]\s*", re.I)

@dataclass(frozen=True)
class Article:
    id: str
    file: str
    row: int
    title: str
    date: str
    subject: str
    label: int
    text: str
    tokens: tuple[str, ...]

def tokenize(text):
    return tuple(w for w in TOKEN.findall(text.lower()) if w not in ENGLISH_STOP_WORDS and w != "reuters")

def clean_text(title, body):
    return title.strip()+" "+DATELINE.sub("",body.strip())

def input_path(data_dir, name):
    for suffix in (".csv.zip", ".csv"):
        p=Path(data_dir)/(name+suffix)
        if p.is_file(): return p
    raise FileNotFoundError(f"Missing {name}.csv.zip or {name}.csv in {data_dir}")

def fingerprint(path):
    h=sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def load_articles(data_dir,cfg):
    files={}; audit={}
    for name in ("True","Fake"):
        path=input_path(data_dir,name)
        f=pd.read_csv(path)
        required=["title","text","subject","date"]
        if not set(required)<=set(f.columns): raise ValueError(f"{path}: missing required columns")
        f=f[required]; files[name]=f
        audit[name]={"file":path.name,"sha256":fingerprint(path),"rows":len(f),
                     "duplicate_rows":int(f.duplicated().sum()),"duplicate_text":int(f.text.duplicated().sum()),
                     "blank_text":int(f.text.fillna("").str.strip().eq("").sum()),"null_cells":int(f.isna().sum().sum()),
                     "subjects":{str(k):int(v) for k,v in f.subject.value_counts().items()}}
    profile=cfg["profile"]
    if profile=="jerusalem":
        chosen=[(name,i,f"D{j}") for j,(name,i) in enumerate(REFS,1)]
    else:
        # Exact normalized BODY duplicate groups across files; conflicting labels dropped.
        positions={}; conflicts=set(); blank=0; duplicates=0
        for name,f in files.items():
            for i,body in enumerate(f.text.fillna("")):
                norm=" ".join(DATELINE.sub("",str(body).strip()).casefold().split())
                if not norm: blank+=1;continue
                key=sha256(norm.encode()).digest()
                if key in positions:
                    duplicates+=1
                    if positions[key][0]!=name: conflicts.add(key)
                else: positions[key]=(name,i)
        eligible=[(name,i) for k,(name,i) in positions.items() if k not in conflicts]
        audit["cleaning"]={"blank_excluded":blank,"duplicate_occurrences_beyond_first":duplicates,
                           "conflicting_groups_excluded":len(conflicts),"eligible_after_cleaning":len(eligible)}
        if profile in ("jerusalem_all", "jerusalem_balanced"):
            # Topic filtering AFTER global body deduplication: retain canonical rows.
            # Search raw title and body separately, case-insensitive whole word.
            keyword=cfg.get("topic_keyword", "Jerusalem")
            if not isinstance(keyword,str) or not keyword.strip():
                raise ValueError("topic_keyword must be a nonempty string")
            pattern=re.compile(r"(?<!\w)"+re.escape(keyword)+r"(?!\w)", re.I)
            raw_counts={}
            for name,f in files.items():
                t=f.title.fillna("").str.count(pattern)
                b=f.text.fillna("").str.count(pattern)
                raw_counts[name]={"title_documents":int((t>0).sum()),"body_documents":int((b>0).sum()),
                                  "either_documents":int(((t+b)>0).sum()),"title_occurrences":int(t.sum()),
                                  "body_occurrences":int(b.sum()),"total_occurrences":int((t+b).sum())}
            filtered=[]
            for name,i in eligible:
                r=files[name].iloc[i].fillna("")
                if (pattern.search(str(r.title)) or pattern.search(str(r.text))) and tokenize(clean_text(str(r.title),str(r.text))):
                    filtered.append((name,i))
            pools={name:[pair for pair in filtered if pair[0]==name] for name in ("True","Fake")}
            audit["topic"]={"keyword":keyword,"match":"case-insensitive whole-word title OR text",
                            "selection_order":"global normalized-body deduplication, then topic filter on retained rows, then nonempty tokens",
                            "raw":raw_counts,"available_after_cleaning":{name:len(pool) for name,pool in pools.items()}}
            if profile=="jerusalem_balanced":
                import random
                n=min(map(len,pools.values()))
                if n==0: raise ValueError("Balanced topic sample requires both labels")
                rng=random.Random(cfg["seed"])
                eligible=sorted(pair for name,pool in pools.items() for pair in rng.sample(pool,n))
                audit["topic"]["balance"]={"method":"undersampling without replacement","per_class":n,"seed":cfg["seed"]}
            else:
                eligible=filtered
        elif profile=="pilot":
            import random
            rng=random.Random(cfg["seed"]); picked=[]
            for label in ("True","Fake"):
                pool=[pair for pair in eligible if pair[0]==label]
                picked.extend(rng.sample(pool,min(cfg["limit_per_class"],len(pool))))
            eligible=sorted(picked)
        elif profile!="full": raise ValueError(f"Unknown profile {profile}")
        chosen=[(name,i,("T" if name=="True" else "F")+str(i).zfill(6)) for name,i in eligible]
    articles=[]
    for name,i,ident in chosen:
        row=files[name].iloc[i].fillna("")
        title,body=str(row.title),str(row.text)
        if profile=="jerusalem" and title.strip()!=REFERENCE_TITLES[int(ident[1:])-1]:
            raise ValueError(f"Jerusalem source row mismatch: {name}[{i}]")
        raw=clean_text(title,body)
        tokens=tokenize(raw)
        if not tokens: continue
        articles.append(Article(ident,name,int(i),title.strip(),str(row.date),str(row.subject),int(name=="True"),raw,tokens))
    audit["selected"]={"profile":profile,"rows":len(articles),"true":sum(a.label for a in articles),
                       "fake":sum(1-a.label for a in articles)}
    if not articles: raise ValueError("No articles selected")
    return articles,audit
