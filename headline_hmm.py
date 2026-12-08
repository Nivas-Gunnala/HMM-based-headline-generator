from __future__ import annotations
import argparse, csv, gzip, json, math, re
from collections import Counter, defaultdict
from pathlib import Path

STOP = set('a an and are as at by for from in into is it of on or the to was were will with after across amid over'.split())
ACTION_WORDS = set('''
announce announces announced approve approves approved arrest arrests arrested
attack attacks attacked begin begins began break breaks broke bring brings brought
build builds built call calls called cancel cancels cancelled capture captures
change changes changed claim claims claimed close closes closed condemn condemned
confirm confirms confirmed continue continues continued cut cuts deal dealt
declare declares declared defeat defeats defeated die dies died discover discovers
discoveries develop develops developed decline declines declined demand demands
deny denies denied deploy deploys deployed destroy destroys destroyed detect detects
detected discuss discusses discussed drop drops dropped elect elects elected
end ends ended expand expands expanded fall falls fell find finds found flood
floods flooded force forces forced launch launches launched leave leaves left
lose loses lost make makes made meet meets met offer offers offered open opens
opened order orders ordered pass passes passed pay pays paid plan plans planned
plant plants planted postpone postpones postponed prevent prevents prevented
produce produces produced promise promises promised propose proposes proposed
raise raises raised reach reaches reached rebuild rebuilds rebuilt recover recovers
reduce reduces reduced reject rejects rejected release releases released remain
remains remained remove removes removed report reports reported rescue rescues
rescued return returns returned rise rises rose save saves saved lash lashes lashed
secure secures secured seek seeks sought sell sells sold send sends sent set sets
settle settles settled show shows showed sign signs signed start starts started
stop stops stopped suffer suffers suffered support supports supported take takes
took target targets threaten threatens threaten unveil unveils unveiled urge urges
urged use uses used vote votes voted warn warns warned win wins won withdraw
withdraws withdrew
'''.split())
VERBS = ACTION_WORDS
WHO_WORDS = set('''
administration authorities board central-bank chairman chief city council court
department officials government governor leader minister ministry police president
presidents researchers scientists spokesman spokesperson team union workers
company firm group agency commission committee military judge lawmakers
investigators health-department education-board firefighters volunteers
'''.split())
WHAT_WORDS = set('''
accident attack ban battery bill blast bridge budget business campaign case cases
champion championships children company companies crash crisis deal deaths decision
dengue disease election exam exams figure fire flood funding home homes hospital
immigration inflation investigation law legislation people plan policy price project
rates rain road roads ruling schools sensor service skating storm study tax team
technology test water weapon weather workers world olympics
'''.split())
CONTEXT_WORDS = set('''
amid after before during following global local national new latest first second
third today yesterday monday tuesday wednesday thursday friday saturday sunday
morning evening overnight annual record sharply slightly amid despite
'''.split())
ROLE_ORDER = ['WHO','ACTION','WHAT','CONTEXT']

# Optional spaCy support adds linguistic tokenization, lemmatization and NER.
# The program remains usable with the built-in lightweight rules if unavailable.
try:
    import spacy
    try:
        NLP = spacy.load('en_core_web_sm')
    except OSError:
        NLP = None
except ImportError:
    NLP = None

def words(s):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:,\d+)*", s)
def norm(w): return w.lower().strip("'")
def iter_pairs(path):
    """Read one CSV row at a time so large training files do not fill memory."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def iter_excel_pairs(paths, limit=None):
    """Stream article/summary rows from Gigaword Excel workbooks."""
    if limit == 0: return
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError('Excel training needs openpyxl. Install it with: python -m pip install openpyxl') from exc
    yielded=0
    for path in paths:
        workbook=load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            sheet=workbook[workbook.sheetnames[0]]
            rows=sheet.iter_rows(values_only=True)
            header=next(rows, None)
            if not header: continue
            columns=[str(value or '').strip().lower() for value in header]
            if 'article' not in columns:
                raise ValueError(f"No 'article' column in {path.name}: {header}")
            target='summary' if 'summary' in columns else 'headline' if 'headline' in columns else None
            if target is None:
                raise ValueError(f"No 'summary' or 'headline' column in {path.name}: {header}")
            ai,ti=columns.index('article'),columns.index(target)
            usable=0
            for row in rows:
                if not row or len(row)<=max(ai,ti): continue
                article,headline=row[ai],row[ti]
                if not isinstance(article,str) or not isinstance(headline,str): continue
                article,headline=article.strip(),headline.strip()
                if not article or not headline: continue
                usable+=1; yielded+=1
                if usable%200_000==0:
                    print(f'  {path.name}: {usable:,} usable pairs', flush=True)
                yield article,headline
                if limit is not None and yielded>=limit: return
            print(f'  {path.name}: {usable:,} usable pairs', flush=True)
        finally:
            workbook.close()

MODEL_CACHE_VERSION=1

def _dataset_signature(paths):
    return {'directory':str(paths[0].parent.resolve()),'files':[{'name':p.name,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths]}

def _save_model_cache(hmm, path, signature, pair_count):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    payload={
        'version':MODEL_CACHE_VERSION,'signature':signature,'pair_count':pair_count,
        'initial':dict(hmm.initial),
        'trans':{state:dict(counts) for state,counts in hmm.trans.items()},
        'emit':{state:dict(counts) for state,counts in hmm.emit.items()},
        'vocab':sorted(hmm.vocab),
    }
    with gzip.open(temp,'wt',encoding='utf-8',newline='') as f:
        json.dump(payload,f,separators=(',',':'))
    temp.replace(path)

def _load_model_cache(path, signature):
    if not path.is_file(): return None
    try:
        with gzip.open(path,'rt',encoding='utf-8') as f: payload=json.load(f)
        if payload.get('version')!=MODEL_CACHE_VERSION or payload.get('signature')!=signature: return None
        hmm=RoleHMM()
        hmm.initial=Counter(payload['initial'])
        hmm.trans=defaultdict(Counter,{state:Counter(counts) for state,counts in payload['trans'].items()})
        hmm.emit=defaultdict(Counter,{state:Counter(counts) for state,counts in payload['emit'].items()})
        hmm.vocab=set(payload['vocab']); hmm._finish_fit()
        return hmm,int(payload['pair_count'])
    except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError):
        return None

def train_from_gigaword_excel(excel_dir):
    train_files=sorted(excel_dir.glob('train_part_*.xlsx'))
    if not train_files:
        raise FileNotFoundError(f'No train_part_*.xlsx files found in {excel_dir}')
    signature=_dataset_signature(train_files)
    cache=Path(__file__).resolve().parent/'data'/'cache'/'gigaword_hmm_model.json.gz'
    cached=_load_model_cache(cache,signature)
    if cached:
        hmm,pair_count=cached
        print(f'Loaded cached Gigaword HMM trained on {pair_count:,} pairs.',flush=True)
        return hmm
    print(f'Training on {len(train_files)} Gigaword Excel workbooks...',flush=True)
    pair_count=0
    def counted_pairs():
        nonlocal pair_count
        for pair in iter_excel_pairs(train_files):
            pair_count+=1
            yield pair
    hmm=RoleHMM().fit_pairs(counted_pairs())
    try:
        _save_model_cache(hmm,cache,signature,pair_count)
        print(f'Trained on {pair_count:,} pairs; cached model at {cache}.',flush=True)
    except OSError as exc:
        print(f'Trained on {pair_count:,} pairs; model cache could not be saved: {exc}',flush=True)
    return hmm

def role_for(w, i, toks):
    x=norm(w)
    if x in VERBS: return 'ACTION'
    if x in WHO_WORDS: return 'WHO'
    if x in WHAT_WORDS or x.isdigit(): return 'WHAT'
    if x in CONTEXT_WORDS: return 'CONTEXT'
    if w[:1].isupper() and i>0: return 'WHO'
    return 'CONTEXT'

class RoleHMM:
    def __init__(self): self.trans=defaultdict(Counter); self.emit=defaultdict(Counter); self.initial=Counter(); self.vocab=set()
    def _record(self, sequence):
        if not sequence: return
        self.initial[sequence[0][1]]+=1
        for i,(word,role) in enumerate(sequence):
            self.emit[role][norm(word)]+=1
            self.vocab.add(norm(word))
            if i: self.trans[sequence[i-1][1]][role]+=1
    def fit_pairs(self, pairs):
        """Learn which article words appear in each reference headline role."""
        for article, headline in pairs:
            headline_tokens=words(headline)
            role_by_word={}
            for i,word in enumerate(headline_tokens):
                role_by_word.setdefault(norm(word), role_for(word,i,headline_tokens))
            sequence=[]
            used=set()
            for word in words(article):
                key=norm(word)
                if key in role_by_word and key not in used:
                    sequence.append((word,role_by_word[key]))
                    used.add(key)
            self._record(sequence)
        self._finish_fit()
        return self
    def fit(self, headlines):
        """Headline-only fallback; fit_pairs is preferred when article pairs exist."""
        # Accept any iterable, including a generator backed by a large CSV.
        for h in headlines:
            toks=words(h); seq=[role_for(w,i,toks) for i,w in enumerate(toks)]
            self._record(list(zip(toks,seq)))
        self._finish_fit()
        return self
    def _finish_fit(self):
        self.states=ROLE_ORDER
        # Cache denominators once; Viterbi reuses them for every candidate word.
        self.transition_totals={state:sum(self.trans[state].values()) for state in self.states}
        self.emission_totals={state:sum(self.emit[state].values()) for state in self.states}
        self.initial_total=sum(self.initial.values())
    def decode(self, candidates):
        # Candidate emissions favor article words while learned headline role patterns guide order.
        if not candidates: return []
        states=self.states; n=len(candidates); V=len(self.vocab)+max(1,len(candidates))+1
        dp=[]; back=[]
        for i,w in enumerate(candidates):
            x=norm(w); scores={}; prevs={}
            for s in states:
                e=(self.emit[s][x]+0.2)/(self.emission_totals[s]+0.2*V)
                if i==0: scores[s]=math.log((self.initial[s]+1)/(self.initial_total+len(states)))+math.log(e)
                else:
                    opts=[(dp[i-1][p]+math.log((self.trans[p][s]+0.3)/(self.transition_totals[p]+0.3*len(states))),p) for p in states]
                    best,p=max(opts); scores[s]=best+math.log(e); prevs[s]=p
            dp.append(scores); back.append(prevs)
        s=max(dp[-1],key=dp[-1].get); path=[s]
        for i in range(n-1,0,-1): s=back[i][s]; path.append(s)
        return list(reversed(path))

def extract_tagged_elements(article):
    if NLP is not None:
        doc = NLP(article)
        out=[]; labels=[]; seen=set()
        for token in doc:
            x=norm(token.text)
            if token.is_space or token.is_punct or token.is_stop or len(x)<3: continue
            if token.pos_ in {'NOUN','PROPN','VERB','NUM','ADJ'} or token.ent_type_:
                if x not in seen:
                    seen.add(x); out.append(token.text)
                    if token.ent_type_ in {'PERSON','ORG','GPE','LOC','FAC','NORP'}: labels.append('WHO')
                    elif token.pos_=='VERB' and token.lemma_.lower() not in {'be','have','do'}: labels.append('ACTION')
                    elif token.pos_ in {'NOUN','PROPN','NUM'}: labels.append('WHAT')
                    elif token.pos_ in {'ADJ','ADV'}: labels.append('CONTEXT')
                    else: labels.append(None)
        return out, labels
    toks=words(article); out=[]; labels=[]; seen=set()
    for i,w in enumerate(toks):
        x=norm(w)
        if len(x)<3 or x in STOP: continue
        # Keep proper-name words, numerals, and salient content terms; retain original case.
        if w[:1].isupper() and i>0 or x.isdigit() or x in VERBS or (x not in STOP and x.isalpha() and len(x)>=5):
            if x not in seen:
                seen.add(x); out.append(w)
                if x in VERBS: labels.append('ACTION')
                elif x in WHO_WORDS or (w[:1].isupper() and i>0): labels.append('WHO')
                elif x in WHAT_WORDS or x.isdigit(): labels.append('WHAT')
                elif x in CONTEXT_WORDS: labels.append('CONTEXT')
                else: labels.append(None)
    return out, labels

def extract_elements(article):
    """Compatibility helper returning only candidate words."""
    return extract_tagged_elements(article)[0]

def generate(article, hmm, max_words=10):
    candidates,labels=extract_tagged_elements(article)
    # Prefer words seen aligned with reference headlines. Keep spaCy/lexicon
    # candidates as a fallback for names and novel words absent from training.
    keep=[i for i,w in enumerate(candidates) if norm(w) in hmm.vocab or labels[i] is not None]
    candidates=[candidates[i] for i in keep]
    labels=[labels[i] for i in keep]
    roles=hmm.decode(candidates)
    # Linguistic tags guide reliable entity/action/content roles; the HMM
    # supplies the role sequence for any word spaCy cannot confidently tag.
    roles=[role if norm(word) in hmm.vocab else (label if label is not None else role)
           for word,role,label in zip(candidates,roles,labels)]
    selected=[]
    # Let the HMM choose role-relevant words, then keep the article's original
    # word order so the output does not scramble the event sequence.
    limits={'WHO':2, 'ACTION':2, 'WHAT':3, 'CONTEXT':1}
    for role in ('WHO','ACTION','WHAT','CONTEXT'):
        added=0
        for i,r in enumerate(roles):
            if r==role and i not in selected:
                selected.append(i); added+=1
                if added>=limits[role]: break
    selected=sorted(selected)[:max_words]
    chosen=[candidates[i] for i in selected]
    # Render a source phrase from the sentence selected by HMM role evidence.
    # Keeping the article's original word order and connecting words makes the
    # result faithful and readable, unlike concatenating isolated keywords.
    return render_headline(article, chosen, max_words)

def render_headline(article, role_words, max_words):
    # Protect common abbreviations such as "corp." before splitting sentences.
    protected=re.sub(r'\b(corp|inc|mr|mrs|ms|dr|st|jr|sr)\.', lambda m:m.group(1)+'<PERIOD>', article, flags=re.I)
    sentences=[s.strip().replace('<PERIOD>', '.') for s in re.split(r'(?<=[.!?])\s+', protected) if s.strip()]
    if not sentences: return ''
    selected={norm(w) for w in role_words}
    def score(sentence):
        terms={norm(w) for w in words(sentence)}
        return sum(1 for w in selected if w in terms)
    sentence=max(enumerate(sentences), key=lambda item:(score(item[1]),-item[0]))[1]
    # Drop a short appositive phrase (e.g. "Jack Abramoff, a former lobbyist,")
    # when it separates the subject from the main event.
    clauses=[part.strip() for part in re.split(r'[,;]', sentence) if part.strip()]
    if len(clauses)>=3 and len(words(clauses[0]))<=4:
        clause=clauses[0]+' '+clauses[-1]
    else:
        clause=clauses[0]
    clause=re.sub(r'#{2,}(?:\.#*)?', '', clause)
    clause=' '.join(clause.split()).strip(' ,;:.!?')
    parts=clause.split()
    if len(parts)>max_words:
        parts=parts[:max_words]
        while parts and parts[-1].lower().strip('.,!?') in {'a','an','and','as','at','by','for','from','in','of','on','over','the','to','with'}:
            parts.pop()
    return format_headline(' '.join(parts))

def format_headline(headline):
    """Format a generated headline in readable title case without a final period."""
    headline=' '.join(headline.split()).strip(' .!?')
    headline=re.sub(r"\s+(['’])\s*", r"\1", headline)
    headline=re.sub(r'\s+([,;:!?])', r'\1', headline)
    headline=re.sub(r'\s+-\s+', '-', headline)
    if not headline: return headline
    small_words={'a','an','and','as','at','but','by','for','from','in','into','of','on','or','over','the','to','with'}
    acronyms={'us':'US','uk':'UK','eu':'EU','un':'UN','nato':'NATO'}
    parts=headline.split()
    formatted=[]
    for i,word in enumerate(parts):
        # Preserve acronyms; normalize lowercase Gigaword text into headline case.
        if word.lower() in acronyms:
            formatted.append(acronyms[word.lower()])
        elif word.isupper() and len(word)>1:
            formatted.append(word)
        elif i and word.lower() in small_words:
            formatted.append(word.lower())
        else:
            formatted.append(word[0].upper()+word[1:].lower() if word else word)
    return ' '.join(formatted)

def main():
    project_dir=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',help='Optional quick-demo CSV with article,headline columns. Default: train from Gigaword Excel.')
    parser.add_argument('--excel-dir',type=Path,default=project_dir/'Gigaword_Excel',help='Folder containing train_part_*.xlsx and validation_part_*.xlsx')
    parser.add_argument('--article',help='Generate one headline for this article, then exit.')
    parser.add_argument('--max-words',type=int,default=16)
    parser.add_argument('--preview-count',type=int,default=5,help='Validation examples to show before interactive input.')
    args=parser.parse_args()
    if args.max_words<1 or args.preview_count<0: parser.error('--max-words must be positive and --preview-count cannot be negative')

    if args.data:
        csv_path=Path(args.data)
        if not csv_path.is_file(): parser.error(f'CSV file not found: {csv_path}')
        print(f'Training from CSV: {csv_path}')
        hmm=RoleHMM().fit_pairs((row['article'],row['headline']) for row in iter_pairs(csv_path))
        preview_pairs=((row['article'],row['headline']) for row in iter_pairs(csv_path))
        example_label='SAMPLE EXAMPLE'
    else:
        hmm=train_from_gigaword_excel(args.excel_dir)
        example_label='VALIDATION EXAMPLE'
        validation_files=sorted(args.excel_dir.glob('validation_part_*.xlsx'))
        if not validation_files:
            preview_pairs=iter(())
            print(f'No validation_part_*.xlsx found in {args.excel_dir}; skipping example preview.')
        else:
            preview_pairs=iter_excel_pairs(validation_files,limit=args.preview_count)

    if args.article:
        print(generate(args.article,hmm,args.max_words))
        return
    for i,(article,reference) in enumerate(preview_pairs):
        if i>=args.preview_count: break
        print(f'{example_label} {i+1}')
        print('ARTICLE:',article)
        print('REFERENCE:',reference)
        print('GENERATED:',generate(article,hmm,args.max_words),'\n')
    print('Enter an article and press Enter. Submit a blank line to quit.')
    while True:
        try:
            article=input('Article: ').strip()
        except (EOFError,KeyboardInterrupt):
            print(); break
        if not article:
            print('Exiting.'); break
        print('Generated headline:')
        print('  '+generate(article,hmm,args.max_words))
if __name__=='__main__': main()
