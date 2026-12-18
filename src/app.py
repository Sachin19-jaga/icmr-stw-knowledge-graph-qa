"""Run: python src/app.py  -> http://localhost:5000   (POST /ask {"question": "..."})"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from flask import Flask, request, jsonify
import qa
app = Flask(__name__)
PAGE = open(os.path.join(os.path.dirname(__file__), 'index.html'), encoding='utf-8').read()
@app.get('/')
def index(): return PAGE
@app.post('/ask')
def ask(): return jsonify(qa.answer((request.get_json() or {}).get('question', '')))
@app.get('/stats')
def stats():
    import collections; return jsonify(nodes=qa.G.number_of_nodes(), edges=qa.G.number_of_edges(), kinds=collections.Counter(d['kind'] for _, d in qa.G.nodes(data=True)))
if __name__ == '__main__': app.run(port=5000)
