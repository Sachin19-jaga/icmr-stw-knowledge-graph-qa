"""Minimal sparse TF-IDF (unigram+bigram, sublinear tf, cosine) - pure python/numpy; no sklearn needed."""
import re, math, collections
import numpy as np
STOP = set('a an the of in on for to and or is are was were be been with by as at from that this it its if then than into per not no may can should will via also'.split())
def stem(x):
    if len(x) > 5 and x.endswith('ies'): return x[:-3] + 'y'
    if len(x) > 4 and x.endswith('es') and x[-3] in 'sxz': return x[:-2]
    if len(x) > 4 and x.endswith('s') and not x.endswith('ss'): return x[:-1]
    return x
def tok(t):
    w = [stem(x) for x in re.findall(r'[a-z0-9]+(?:[-/][a-z0-9]+)*', t.lower()) if x not in STOP]
    return w + [a + '_' + b for a, b in zip(w, w[1:])]
class Tfidf:
    def __init__(self, docs):
        self.df = collections.Counter(); toks = [tok(d) for d in docs]
        for t in toks: self.df.update(set(t))
        self.N = len(docs); self.docs = [self._vec(t) for t in toks]
        self.inv = collections.defaultdict(list)
        for i, v in enumerate(self.docs):
            for w, x in v.items(): self.inv[w].append((i, x))
    def _vec(self, toks):
        c = collections.Counter(toks); v = {}
        for w, n in c.items():
            if w in self.df: v[w] = (1 + math.log(n)) * (math.log((1 + self.N) / (1 + self.df[w])) + 1)
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {w: x / nrm for w, x in v.items()}
    def sims(self, q):
        s = np.zeros(self.N); qv = self._vec(tok(q))
        for w, qx in qv.items():
            for i, x in self.inv.get(w, ()): s[i] += qx * x
        return s
