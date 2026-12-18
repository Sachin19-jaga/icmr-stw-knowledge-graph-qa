"""Graph-RAG clinical Q&A over the ICMR STW knowledge graph.
Pipeline: question -> entity linking (graph) + TF-IDF -> guideline selection -> statement
retrieval inside chosen guidelines -> graph expansion -> cited answer (extractive, or LLM if ANTHROPIC_API_KEY set)."""
import pickle, re, os, sys, math, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from tfidf import Tfidf

_envf = os.path.join(os.path.dirname(__file__), '..', '.env')
if os.path.exists(_envf):
    for _l in open(_envf, encoding='utf-8'):
        if '=' in _l and not _l.startswith('#'):
            _k, _v = _l.strip().split('=', 1); os.environ.setdefault(_k, _v)
G = pickle.load(open(os.path.join(os.path.dirname(__file__), '..', 'data', 'kg.pkl'), 'rb'))
SYN = {'sugar':'diabetes mellitus','diabetic':'diabetes','heart attack':'unstable angina nstemi acute coronary syndrome myocardial infarction',
 'mi':'myocardial infarction','bp':'hypertension blood pressure','high blood pressure':'hypertension','cva':'stroke','paralysis':'stroke acute paralysis',
 'fits':'epilepsy seizure','seizures':'epilepsy seizure','tb':'tuberculosis','kidney stone':'renal ureteric stones','stones':'renal ureteric stones',
 'copd':'chronic obstructive pulmonary disease','loose motions':'diarrhea','loose stools':'diarrhea','cold':'acute respiratory infection rhinosinusitis',
 'nosebleed':'epistaxis','piles':'haemorrhoids','uti':'urinary tract infection uti','urinary retention':'acute urinary retention aur catheterisation','heavy menstrual':'heavy menstrual bleeding hmb','gallstone':'gall stone disease','gallstones':'gall stone disease cholecystectomy','unstable angina':'unstable angina nstemi acute coronary syndrome','pneumonia':'severe pneumonia','hypothyroid':'hypothyroidism','thyroid':'hypothyroidism',
 'af':'atrial fibrillation','ckd':'chronic kidney disease','aki':'acute kidney injury','dka':'diabetic ketoacidosis','pph':'postpartum haemorrhage','anc':'ante-natal pregnancy',
 'pregnant':'pregnancy ante-natal','newborn':'neonate neonatal','baby':'neonate neonatal children','child':'children','kid':'children',
 'hernia':'inguinal hernia','gallstones':'gall stone disease','appendix':'appendicitis','ringworm':'dermatophytoses','itch':'scabies eczema urticaria',
 'depressed':'depression','sad':'depression','schizophrenia':'psychosis','alcohol':'alcohol use disorders','dementia':'dementia','heart failure':'heart failure',
 'chest pain':'angina','angina':'stable angina unstable angina','dengue':'dengue fever','malnutrition':'severe acute malnutrition','cataract':'cataract','glaucoma':'glaucoma'}
STOP = set('what is the are for of in a an to how do does should be when which treatment management guideline guidelines icmr stw standard workflow according patient patients'.split())

guides = {k: d for k, d in G.nodes(data=True) if d['kind'] == 'Guideline'}
stmts = {k: d for k, d in G.nodes(data=True) if d['kind'] == 'Statement'}
gkeys = list(guides); skeys = list(stmts)
def profile(gk):
    d = guides[gk]; parts = [d['name'] + ' ' + d['name']]
    for _, t, e in G.out_edges(gk, data=True):
        if e['rel'] in ('ABOUT',):
            for _, t2, e2 in G.out_edges(t, data=True): parts.append(G.nodes[t2]['name'])
        elif e['rel'] == 'HAS_SECTION': parts.append(G.nodes[t].get('title', ''))
    return ' '.join(parts)
GI = Tfidf([profile(k) for k in gkeys])
TI = Tfidf([guides[k]['name'] for k in gkeys])
SI = Tfidf([f"{d['guideline']} {d['section']} {d['text']}" for d in stmts.values()])
sg = [next(t for _, t, e in G.out_edges(k, data=True) if e['rel'] == 'FROM_GUIDELINE') for k in skeys]
g_idx = collections.defaultdict(list)
for i, g in enumerate(sg): g_idx[g].append(i)
ent_by_kind = {k: [(n, d['name']) for n, d in G.nodes(data=True) if d['kind'] == k] for k in ('Drug', 'Symptom', 'Investigation', 'Condition')}

def expand(q):
    ql = q.lower()
    extra = [v for k, v in SYN.items() if re.search(r'\b' + re.escape(k) + r'\b', ql)]
    return q + ' ' + ' '.join(extra)

def link_entities(q):
    ql = ' ' + q.lower() + ' '; hits = []
    for kind in ('Drug', 'Symptom', 'Investigation'):
        for n, name in ent_by_kind[kind]:
            if re.search(r'(?<![a-z0-9])' + re.escape(name.lower()) + r'(?![a-z0-9])', ql): hits.append(n)
    return hits

def select_guidelines(q, k=3):
    qe = expand(q)
    s = GI.sims(qe) + 1.5 * TI.sims(qe)
    ents = link_entities(q)
    for e in ents:  # graph evidence: guidelines whose condition is linked to the entity
        cnt = collections.Counter()
        for u, _, ed in G.in_edges(e, data=True):
            if ed['rel'] in ('TREATED_WITH', 'PRESENTS_WITH', 'DIAGNOSED_BY'):
                cnt[u] += 1
        for cond, c in cnt.items():
            for _, g, ed in G.in_edges(cond, data=True):
                if ed['rel'] == 'ABOUT' and g in guides: s[gkeys.index(g)] += 0.06 * (1 + math.log(1 + len(cnt)) ** -1)
    # prefer specific guidelines over bundles
    for i, g in enumerate(gkeys):
        if guides[g]['bundle']: s[i] *= 0.6
    order = np.argsort(-s)[:k]
    return [(gkeys[i], float(s[i])) for i in order if s[i] > 0], ents

INTENT = {'dose': (r'\b(dose|dosage|how much|mg|dosing)\b', r'(dose|mg|treat|manage|therapy)'),
          'diagnosis': (r'\b(diagnos|investigat|test|criteria|confirm|screen)', r'(diagnos|investigat|criteria|screen)'),
          'referral': (r'\b(refer|admit|hospital|escalat)', r'(refer|admit|danger|emergency)'),
          'treatment': (r'\b(treat|manage|therapy|drug|medicine|first.line|prescrib)', r'(treat|manage|therapy|drug)')}
def answer(q, top_guides=2, top_stmts=8, use_llm=None):
    gl, ents = select_guidelines(q, 3)
    if not gl: return {'question': q, 'guidelines': [], 'answer': 'No relevant ICMR guideline found.', 'evidence': []}
    qe = expand(q); sims = SI.sims(qe)
    intents = [k for k, (rq, _) in INTENT.items() if re.search(rq, q.lower())]
    chosen = [g for g, sc in gl if sc >= 0.5 * gl[0][1]][:top_guides]
    cand = []
    for g in chosen:
        for i in g_idx[g]:
            sc = sims[i] * (1.0 if g == chosen[0] else 0.8)
            sec = stmts[skeys[i]]['section'].lower()
            for it in intents:
                if re.search(INTENT[it][1], sec + ' ' + stmts[skeys[i]]['text'].lower()[:80]): sc *= 1.25
            cand.append((sc, i))
    cand.sort(reverse=True)
    picked = [i for sc, i in cand[:top_stmts] if sc > 0]
    # graph expansion: pull NEXT neighbour for context when the statement is short
    ev = []; seen = set()
    for i in picked:
        k = skeys[i]; d = stmts[k]; txt = d['text']
        if len(txt) < 60:
            for _, t, e in G.out_edges(k, data=True):
                if e['rel'] == 'NEXT': txt += ' ' + stmts[t]['text']
        if txt in seen: continue
        seen.add(txt)
        g = G.nodes[sg[i]]
        ev.append({'guideline': g['name'], 'section': d['section'], 'page': d['page'], 'text': txt, 'url': g['url'], 'score': round(float(sims[i]), 3)})
    # drop near-duplicate evidence (one text contained in another)
    ev.sort(key=lambda e: -len(e['text']))
    ev = [e for j, e in enumerate(ev) if not any(e['text'] in o['text'] for o in ev[:j])]
    ev.sort(key=lambda e: -e['score'])
    res = {'question': q, 'guidelines': [{'name': guides[g]['name'], 'score': round(s, 3), 'url': guides[g]['url']} for g, s in gl],
           'linked_entities': [G.nodes[e]['kind'] + ':' + G.nodes[e]['name'] for e in ents], 'evidence': ev}
    has_llm = os.environ.get('GEMINI_API_KEY') or os.environ.get('ANTHROPIC_API_KEY')
    try:
        res['answer'] = llm_answer(q, ev) if (use_llm or (use_llm is None and has_llm)) else extractive(ev)
    except Exception as ex:  # never fail the request because the LLM failed
        res['answer'] = extractive(ev); res['llm_error'] = str(ex)[:200]
    return res

def extractive(ev):
    out = collections.OrderedDict()
    for e in ev: out.setdefault(f"{e['guideline']} - {e['section']}", []).append(f"{e['text']} [p.{e['page']}]")
    return '\n'.join(f"{h}:\n  - " + '\n  - '.join(v) for h, v in out.items())

def gemini_answer(prompt):
    import json, urllib.request
    model = os.environ.get('GEMINI_MODEL', 'gemini-3.1-flash-lite')
    req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
        data=json.dumps({'contents': [{'parts': [{'text': prompt}]}], 'generationConfig': {'temperature': 0.1, 'thinkingConfig': {'thinkingBudget': 0}}}).encode(),
        headers={'Content-Type': 'application/json', 'x-goog-api-key': os.environ['GEMINI_API_KEY']})
    import time
    for attempt in range(3):
        try: r = json.load(urllib.request.urlopen(req, timeout=25)); break
        except Exception as ex:
            if attempt == 2 or not any(c in str(ex) for c in ('503', '429', '500', 'timed out')): raise
            time.sleep(2 * (attempt + 1))
    return r['candidates'][0]['content']['parts'][0]['text']

def llm_answer(q, ev):
    ctx = '\n'.join(f"[{i+1}] ({e['guideline']}, {e['section']}, p.{e['page']}) {e['text']}" for i, e in enumerate(ev))
    prompt = f"Answer the clinical question ONLY using these ICMR STW excerpts. Cite as [n]. If insufficient, say so.\n\nExcerpts:\n{ctx}\n\nQuestion: {q}"
    if os.environ.get('GEMINI_API_KEY'): return gemini_answer(prompt)
    import anthropic
    r = anthropic.Anthropic().messages.create(model=os.environ.get('CLAUDE_MODEL', 'claude-sonnet-5-5'), max_tokens=700, messages=[{'role': 'user', 'content': prompt}])
    return r.content[0].text

if __name__ == '__main__':
    q = ' '.join(sys.argv[1:]) or 'What is the first line treatment for type 2 diabetes with HbA1c above 10?'
    r = answer(q)
    print('Guidelines:', [(g['name'], g['score']) for g in r['guidelines']]); print('Entities:', r.get('linked_entities')); print(r['answer'])
