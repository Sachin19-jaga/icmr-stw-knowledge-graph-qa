"""Optional: load data/nodes.csv + edges.csv into Neo4j.  usage: python load_neo4j.py bolt://localhost:7687 neo4j <password>"""
import csv, sys
from neo4j import GraphDatabase   # pip install neo4j
uri, user, pw = sys.argv[1:4]
drv = GraphDatabase.driver(uri, auth=(user, pw))
with drv.session() as s:
    s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")
    rows = list(csv.DictReader(open('data/nodes.csv', encoding='utf-8')))
    for i in range(0, len(rows), 1000):
        s.run("UNWIND $r AS r MERGE (n:Entity {id:r.id}) SET n.kind=r.kind,n.name=r.name,n.text=r.text,n.page=r.page,n.guideline=r.guideline", r=rows[i:i+1000])
    rels = list(csv.DictReader(open('data/edges.csv', encoding='utf-8')))
    import collections, re
    by = collections.defaultdict(list)
    for r in rels: by[r['rel']].append(r)
    for rel, rs in by.items():
        assert re.fullmatch(r'[A-Z_0-9]+', rel)
        for i in range(0, len(rs), 1000):
            s.run(f"UNWIND $r AS r MATCH (a:Entity {{id:r.source}}),(b:Entity {{id:r.target}}) MERGE (a)-[:{rel}]->(b)", r=rs[i:i+1000])
print('loaded', len(rows), 'nodes', len(rels), 'edges')
