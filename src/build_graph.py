"""Build a clinical knowledge graph from ICMR STW PDFs text (data/text.json)."""
import json, re, hashlib, os, pickle
import networkx as nx

raw = json.load(open('data/text.json', encoding='utf-8'))
SKIP = ('instructionsforpdf', 'publicnotice', 'sts2024office', 'memo', 'bsnl', 'saransh', 'compendium', 'shortlisting')
def norm(s):
    s = s.replace('\ufb01','fi').replace('\ufb02','fl').replace('\u2019',"'").replace('\u2013','-')
    return re.sub(r'\s+', ' ', s).strip()

SPECIALTIES = ['ent','urology','pulmonology','psychiatry','paediatric','neurology','dermatology','nephrology','obg','cardiology',
 'tuberculosis','tb','endocrin','diabetes','ophthalmology','orthopaedic','surgery','gastro','emergency','medicine','oncology',
 'hematology','haematology','anaesthesia','critical','infect','dental','geriatric','rheumat']
DRUG_SUFFIX = r'(?:cillin|mycin|micin|floxacin|oxacin|azole|vir|statin|pril|sartan|olol|dipine|thiazide|semide|lone|olone|sone|formin|gliptin|glitazone|gliflozin|glutide|zepam|azepam|barbital|triptyline|oxetine|pram|done|apine|idone|ine|ide|ate|ol|an|in|um)'
# curated clinical lexicons (seeded; extended by pattern mining below)
DRUGS = '''paracetamol ibuprofen diclofenac aspirin clopidogrel ticagrelor prasugrel atorvastatin rosuvastatin simvastatin metformin glimepiride gliclazide glibenclamide pioglitazone sitagliptin vildagliptin teneligliptin linagliptin dapagliflozin empagliflozin canagliflozin insulin liraglutide semaglutide amlodipine telmisartan losartan olmesartan ramipril enalapril lisinopril atenolol metoprolol bisoprolol carvedilol propranolol hydrochlorothiazide chlorthalidone indapamide furosemide torsemide spironolactone eplerenone nifedipine labetalol methyldopa hydralazine nitroglycerin isosorbide heparin enoxaparin warfarin apixaban rivaroxaban dabigatran alteplase tenecteplase streptokinase amoxicillin ampicillin penicillin benzathine cloxacillin cefixime ceftriaxone cefotaxime cefuroxime cefazolin cephalexin cefpodoxime azithromycin clarithromycin erythromycin doxycycline tetracycline gentamicin amikacin ciprofloxacin levofloxacin ofloxacin norfloxacin moxifloxacin metronidazole tinidazole clindamycin vancomycin linezolid meropenem imipenem piperacillin cotrimoxazole nitrofurantoin fosfomycin fluconazole itraconazole terbinafine griseofulvin clotrimazole ketoconazole amphotericin voriconazole acyclovir valacyclovir oseltamivir isoniazid rifampicin pyrazinamide ethambutol streptomycin bedaquiline linezolid pretomanid levofloxacin clofazimine cycloserine artemether artesunate lumefantrine chloroquine primaquine quinine ivermectin albendazole mebendazole permethrin benzyl salbutamol levosalbutamol ipratropium tiotropium budesonide formoterol salmeterol fluticasone beclomethasone montelukast theophylline prednisolone prednisone hydrocortisone dexamethasone methylprednisolone betamethasone cetirizine levocetirizine loratadine fexofenadine chlorpheniramine adrenaline epinephrine atropine ondansetron domperidone metoclopramide pantoprazole omeprazole esomeprazole ranitidine famotidine lactulose bisacodyl ors zinc oxytocin misoprostol magnesium carbetocin methotrexate sulfasalazine hydroxychloroquine leflunomide azathioprine cyclophosphamide tacrolimus mycophenolate cyclosporine levothyroxine carbimazole propylthiouracil calcium cholecalciferol alendronate zoledronic denosumab iron folic ferrous carbamazepine phenytoin valproate levetiracetam phenobarbitone lamotrigine topiramate midazolam lorazepam diazepam clonazepam haloperidol risperidone olanzapine quetiapine clozapine aripiprazole fluoxetine sertraline escitalopram amitriptyline lithium naltrexone acamprosate disulfiram thiamine nicotine varenicline morphine tramadol fentanyl ketamine propofol lignocaine lidocaine bupivacaine mannitol dopamine noradrenaline dobutamine vasopressin tranexamic vitamin ceftazidime cefoperazone ertapenem colistin polymyxin tigecycline teicoplanin acetazolamide timolol latanoprost brimonidine pilocarpine tropicamide tamsulosin finasteride alfuzosin dutasteride oxybutynin mirabegron tolterodine allopurinol febuxostat colchicine'''.split()
INVEST = '''hba1c creatinine ecg ekg echo echocardiography usg ultrasound ultrasonography x-ray xray radiograph ct mri cbc hemoglobin haemoglobin hb esr crp lft kft rft tsh t3 t4 urea electrolytes sodium potassium culture sputum afb cbnaat truenat genexpert mantoux igra biopsy fnac endoscopy colonoscopy bronchoscopy spirometry pef oximetry spo2 abg lipid glucose fpg ppg ogtt urine microscopy dengue ns1 widal malaria rdt peripheral smear platelet hematocrit hct bilirubin troponin ck-mb bnp d-dimer inr pt aptt serology hiv hbsag anti-hcv vdrl pap hpv mammography audiometry tympanometry otoscopy fundoscopy fundus tonometry perimetry cystoscopy uroflowmetry psa eeg nerve conduction lumbar puncture csf angiography doppler dexa bmd'''.split()
SYMPT = '''fever cough dyspnea dyspnoea breathlessness wheezing hemoptysis haemoptysis chest pain palpitation syncope headache vomiting nausea diarrhea diarrhoea constipation abdominal pain jaundice edema oedema polyuria polydipsia polyphagia weight loss fatigue seizure convulsion tremor vertigo tinnitus hearing loss otalgia otorrhoea epistaxis sore throat nasal obstruction rhinorrhea sneezing itching pruritus rash urticaria hematuria haematuria dysuria frequency urgency retention hesitancy nocturia dysphagia hoarseness stridor cyanosis lethargy irritability anxiety insomnia low mood hallucination delusion confusion paralysis weakness numbness paraesthesia blurring of vision photophobia neck stiffness night sweats lymphadenopathy dehydration shock hypotension hypertension bradycardia tachycardia tachypnea tachypnoea bleeding pallor swelling ulcer discharge amenorrhea dysmenorrhea menorrhagia lactation'''.split('\n')[0]
SYMPT = re.split(r'\s(?=[a-z])', SYMPT)  # placeholder, replaced below
SYMPT = ['fever','cough','dyspnea','dyspnoea','breathlessness','wheezing','hemoptysis','haemoptysis','chest pain','palpitation','syncope','headache','vomiting','nausea','diarrhea','diarrhoea','constipation','abdominal pain','jaundice','edema','oedema','polyuria','polydipsia','polyphagia','weight loss','fatigue','seizure','convulsion','tremor','vertigo','tinnitus','hearing loss','otalgia','otorrhoea','epistaxis','sore throat','nasal obstruction','rhinorrhea','sneezing','itching','pruritus','rash','urticaria','hematuria','haematuria','dysuria','urgency','retention','nocturia','dysphagia','hoarseness','stridor','cyanosis','lethargy','irritability','anxiety','insomnia','low mood','hallucination','delusion','confusion','paralysis','weakness','numbness','paraesthesia','blurring of vision','photophobia','neck stiffness','night sweats','lymphadenopathy','dehydration','shock','hypotension','hypertension','bradycardia','tachycardia','tachypnea','tachypnoea','bleeding','pallor','swelling','ulcer','discharge','amenorrhea','dysmenorrhea','menorrhagia','altered sensorium','loss of appetite','joint pain','back pain','dizziness','drowsiness']
ROUTES = ['oral','iv','intravenous','im','intramuscular','sc','subcutaneous','topical','inhaled','nebulized','nebulised','sublingual','per rectal','intranasal','intrathecal']
REFER = [r'refer(?:ral)? to (?:a |an |the )?([A-Za-z \-]{3,40}?)(?=[,.;)\n]|$| if| for| when| with| and)', r'(PHC|CHC|district hospital|tertiary(?: care)?(?: centre| center| hospital)?|medical college|specialist|health and wellness cent(?:re|er)|sub-?centre|higher centre)']
DOSE_RE = re.compile(r'(\d+(?:\.\d+)?(?:\s?[-–/]\s?\d+(?:\.\d+)?)?)\s?(mg/kg/day|mg/kg|mcg/kg|mg/day|mg|mcg|µg|ug|gm|g|ml|mL|IU|units?|U|puffs?|drops?|%|mmol/L|mEq/L|mg/dl|mg/dL)\b')
LAB_RE = re.compile(r'((?:HbA1c|FPG|PPG|BP|SpO2|spO2|PEF|LDL|HDL|eGFR|GFR|creatinine|Hb|haemoglobin|hemoglobin|platelets?|sodium|potassium|RR|HR|temperature|BMI|TSH|ALT|AST|INR)\s*(?:<=|>=|</=|>/=|≥|≤|<|>|=|:)\s*\d+(?:\.\d+)?(?:\s?[-/]\s?\d+)?\s?(?:%|mg/dl|mg/dL|mmHg|/min|mmol/L|mEq/L|°C|kg/m2)?)')
ICD_RE = re.compile(r'ICD[- ]?10[- ]?([A-Z]\d{1,2}(?:\.\d+)?(?:\s?[-–,]\s?[A-Z]?\d{1,2}(?:\.\d+)?)*)')
HEAD_RE = re.compile(r"^[A-Z][A-Z0-9 ,&/()'\-:+.]{3,70}$")

G = nx.MultiDiGraph()
_id = {}
def node(kind, name, **kw):
    key = f'{kind}:{name.lower()}'
    if key not in G:
        G.add_node(key, kind=kind, name=name, **kw)
    return key
def edge(a, b, rel, **kw):
    if not G.has_edge(a, b, key=rel):
        G.add_edge(a, b, key=rel, rel=rel, **kw)

TITLE_OVERRIDE = {'updatedhysterectomy': 'Hysterectomy For Benign Gynaecological Conditions', 'updatedpostpartumhaemorrhage': 'Postpartum Haemorrhage (PPH)', 'scrotalswelling': 'Scrotal Swelling', 'ante': 'Ante-Natal Management Of Normal Pregnancy', 'updatedheavymenstrualbleeding': 'Heavy Menstrual Bleeding (HMB)', 'acuteurinaryretentioninmen': 'Acute Urinary Retention In Men (AUR)', '_uti.pdf': 'Urinary Tract Infection (UTI)', 'pulmonology_acute_respiratory_infections': 'Acute Respiratory Infection In Adults', 'cardiology_1-3': 'Heart Failure (Drug Therapy)', 'cardiology_1-5': 'Unstable Angina/NSTEMI (General Measures)'}
def title_of(pages, fname):
    for k, v in TITLE_OVERRIDE.items():
        if k in fname.lower() and (k != 'ante' or 'ante' in fname.lower() and 'natal' in fname.lower()): return v
    lines = [norm(l) for l in pages[0].split('\n') if l.strip()][:14]
    for i, l in enumerate(lines):
        if re.search(r'Standard Treatment Work', l):
            tl = []
            for l2 in lines[i+1:i+5]:
                if re.match(r'(ICD|KEEP|REFERENCES|ESSENTIAL)', l2, re.I): break
                l2 = re.sub(r'^(for( the)?|Management of)\s+', '', l2, flags=re.I)
                if l2.isupper() and len(l2) <= 90: tl.append(l2)
            tl = [re.sub(r'^(for( the)?|Management of)\s+', '', t, flags=re.I) for t in tl]
            t = ' '.join(tl).strip()
            if len(t) > 3: return t.title()
    n = re.sub(r'^\d+_', '', fname[:-4]); n = re.sub(r'^\d+_', '', n)
    return n.replace('_',' ').replace('-',' ').title()

def specialty_of(fname):
    n = fname.lower()
    for s in SPECIALTIES:
        if s in n: return {'tb':'Tuberculosis','obg':'Obstetrics & Gynaecology','ent':'ENT'}.get(s, s.title())
    return 'General Medicine'

def statements(pages):
    """Yield (page, section, text) statements, merging wrapped bullet lines."""
    section = 'General'
    for pi, txt in enumerate(pages, 1):
        buf = []
        def flush():
            if buf:
                s = norm(' '.join(buf)); buf.clear()
                if len(s) >= 12: yield_list.append((pi, section, s))
        yield_list = []
        for line in txt.split('\n'):
            l = line.strip()
            if not l: continue
            if HEAD_RE.match(l) and not re.search(r'\d{3,}', l) and len(l.split()) <= 9:
                flush(); section = norm(l).title(); continue
            if re.match(r'^(•|›|-|–|\d+[.)]|[a-z][.)]|\*|o )\s*', l) :
                flush(); buf.append(re.sub(r'^(•|›|-|–|\*|o )\s*', '', l)); continue
            buf.append(l)
            if re.search(r'[.;:]$', l) and len(' '.join(buf)) > 60: flush()
        flush()
        for y in yield_list: yield y

seen_stmt = set(); n_stmt = 0
files = [k for k in raw if not any(s in k for s in SKIP)]
# process individual workflows first so "all" bundles only contribute novel statements
BUNDLE_RE = re.compile(r'all\.pdf$|_all\.|-all\.|^\d+_ent\.pdf|vol_|manual|ptb_eptb|all_\d|_all_')
def is_bundle_f(k): return bool(BUNDLE_RE.search(k)) or len(raw[k]) > 12
files.sort(key=lambda k: (is_bundle_f(k), len(raw[k]), k))
for fname in files:
    pages = raw[fname]
    if sum(map(len, pages)) < 800: continue
    title = title_of(pages, fname)
    spec = specialty_of(fname)
    is_bundle = is_bundle_f(fname)
    gk = node('Guideline', title, source=fname, url='https://www.icmr.gov.in/icmrobject/uploads/STWs/' + fname, pages=len(pages), bundle=is_bundle)
    sk = node('Specialty', spec); edge(gk, sk, 'IN_SPECIALTY')
    full = '\n'.join(pages)
    for m in ICD_RE.finditer(full):
        ik = node('ICD10', m.group(1).strip()); edge(gk, ik, 'HAS_ICD10')
    cond = node('Condition', title); edge(gk, cond, 'ABOUT')
    prev = None
    for pi, sec, s in statements(pages):
        h = hashlib.md5(s.lower().encode()).hexdigest()
        if h in seen_stmt: continue
        seen_stmt.add(h)
        n_stmt += 1
        seck = node('Section', f'{title} / {sec}', title=sec); edge(gk, seck, 'HAS_SECTION'); edge(seck, cond, 'DESCRIBES')
        st = node('Statement', f'S{n_stmt}', text=s, page=pi, section=sec, guideline=title)
        edge(seck, st, 'HAS_STATEMENT'); edge(st, gk, 'FROM_GUIDELINE')
        if prev: edge(prev, st, 'NEXT')
        prev = st
        low = s.lower()
        for d in DRUGS:
            if re.search(r'\b' + d + r'\b', low):
                dk = node('Drug', d.title()); edge(st, dk, 'MENTIONS_DRUG'); edge(cond, dk, 'TREATED_WITH') if sec.lower().find('treat')>=0 or 'manage' in sec.lower() or 'therapy' in low or 'mg' in low else None
        for d in INVEST:
            if re.search(r'(?<![a-z0-9])' + re.escape(d) + r'(?![a-z0-9])', low):
                ik = node('Investigation', d.upper() if len(d) <= 5 else d.title()); edge(st, ik, 'MENTIONS_INVESTIGATION'); edge(cond, ik, 'DIAGNOSED_BY')
        for d in SYMPT:
            if re.search(r'\b' + d + r'\b', low):
                ik = node('Symptom', d.title()); edge(st, ik, 'MENTIONS_SYMPTOM'); edge(cond, ik, 'PRESENTS_WITH')
        for m in DOSE_RE.finditer(s):
            dk = node('Dose', f'{m.group(1)} {m.group(2)}'); edge(st, dk, 'HAS_DOSE')
            # attach dose to nearest preceding drug
            pre = low[:m.start()]
            best = None
            for d in DRUGS:
                p = pre.rfind(d)
                if p >= 0 and (best is None or p > best[0]): best = (p, d)
            if best: edge(node('Drug', best[1].title()), dk, 'DOSED_AS', condition=title)
        for m in LAB_RE.finditer(s):
            lk = node('Threshold', norm(m.group(1))); edge(st, lk, 'HAS_THRESHOLD')
        for rg in ROUTES:
            if re.search(r'\b' + rg + r'\b', low): edge(st, node('Route', rg.upper() if len(rg) <= 3 else rg.title()), 'ROUTE')
        for rx in REFER:
            for m in re.finditer(rx, s, re.I):
                if 'refer' in low:
                    rk = node('ReferralLevel', norm(m.group(1)).title()); edge(st, rk, 'REFERS_TO'); edge(cond, rk, 'REFER_TO')
        for m in re.finditer(r'\b([A-Z][A-Z0-9]{1,6}(?:-[A-Z0-9]+)?)\b', s):
            ab = m.group(1)
            if len(ab) >= 2 and not ab.isdigit() and ab not in ('THE','AND','FOR','NOT','ICD','STW','OR','IF','NO','TO','IN','OF','WITH'):
                edge(st, node('Term', ab), 'USES_TERM')
        for m in re.finditer(r'\b(\d+(?:\.\d+)?)\s?(days?|weeks?|months?|hours?|hrs?|years?)\b', low):
            edge(st, node('Duration', f'{m.group(1)} {m.group(2)}'), 'HAS_DURATION')
        for m in re.finditer(r'\b(\d+)\s?(?:-|to)?\s?(\d+)?\s?(?:times?|doses?)\s?(?:a|per|/)\s?(?:day|week)|\b(OD|BD|BID|TDS|TID|QID|QDS|SOS|HS|stat)\b', s):
            edge(st, node('Frequency', norm(m.group(0))), 'HAS_FREQUENCY')
    # references
    for m in re.finditer(r'^\s*\d+\.\s+(.{25,220})$', full, re.M):
        edge(gk, node('Reference', norm(m.group(1))[:200]), 'CITES')

import collections
print('nodes', G.number_of_nodes(), 'edges', G.number_of_edges())
print(collections.Counter(d['kind'] for _, d in G.nodes(data=True)))
os.makedirs('data', exist_ok=True)
pickle.dump(G, open('data/kg.pkl', 'wb'))

# exports: portable CSVs + Neo4j Cypher loader
import csv
with open('data/nodes.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['id','kind','name','text','page','guideline'])
    for k,d in G.nodes(data=True): w.writerow([k,d['kind'],d['name'],d.get('text',''),d.get('page',''),d.get('guideline','')])
with open('data/edges.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['source','target','rel'])
    for a,b,e in G.edges(data=True): w.writerow([a,b,e['rel']])
