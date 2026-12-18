import fitz, glob, os, json
out={}
for f in sorted(glob.glob('data/pdfs/*.pdf')):
    try:
        d=fitz.open(f)
        pages=[p.get_text() for p in d]
        out[os.path.basename(f)]=pages
    except Exception as e:
        print('ERR',f,e)
json.dump(out,open('data/text.json','w'))
tot=sum(len(' '.join(p)) for p in out.values())
print(len(out),'pdfs',sum(len(p) for p in out.values()),'pages',tot,'chars')
for k,v in out.items():
    if sum(len(x) for x in v)<500: print('LOWTEXT',k)
