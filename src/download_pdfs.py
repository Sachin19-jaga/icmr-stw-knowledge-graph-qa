"""Download the ICMR STW PDFs listed in data/urls.txt (re-create the list with the scrape step in README)."""
import os, sys, urllib.request
os.makedirs('data/pdfs', exist_ok=True)
for u in open('data/urls.txt').read().split():
    f = os.path.join('data/pdfs', os.path.basename(u))
    if os.path.exists(f) and os.path.getsize(f): continue
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
    try: open(f, 'wb').write(urllib.request.urlopen(req, timeout=120).read()); print('ok', f)
    except Exception as e: print('fail', u, e, file=sys.stderr)
