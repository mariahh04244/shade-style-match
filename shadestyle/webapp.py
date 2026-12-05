"""Small Flask front end:  /  (search page)  and  /api/search?q=...  (JSON)."""
from __future__ import annotations

from flask import Flask, jsonify, render_template_string, request

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shade &amp; Style Match</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.45}
 h1{margin-bottom:.2rem} .sub{color:#555;margin-top:0}
 form{display:flex;flex-wrap:wrap;gap:.5rem;margin:1rem 0}
 input[type=text]{flex:1 1 320px;padding:.6rem;font-size:1rem;border:1px solid #888;border-radius:6px}
 select,button{padding:.6rem .9rem;font-size:1rem;border-radius:6px;border:1px solid #888;background:#fff}
 button{background:#5b2a86;color:#fff;border-color:#5b2a86;cursor:pointer}
 .chip{display:inline-block;padding:.1rem .55rem;margin:.1rem .15rem .1rem 0;border-radius:999px;font-size:.8rem;background:#eee}
 .chip.hit{background:#d9f2dd;border:1px solid #2e7d32} .chip.q{background:#efe3fa}
 .result{border-top:1px solid #ddd;padding:.8rem 0} .meta{color:#666;font-size:.85rem}
 .note{background:#fff7e0;border:1px solid #e0c060;padding:.5rem .8rem;border-radius:6px;font-size:.9rem}
</style></head><body>
<h1>Shade &amp; Style Match</h1>
<p class="sub">Search hair-care, hairstyle and makeup text by hair type, skin depth and what you need it to do.</p>
<form method="get" action="/">
 <input type="text" name="q" value="{{ q }}" placeholder="e.g. protective style for 4c hair that lasts weeks" aria-label="search query" autofocus>
 <select name="method" aria-label="retrieval method">{% for m in methods %}<option value="{{ m }}" {{ 'selected' if m==method }}>{{ m }}</option>{% endfor %}</select>
 <label><input type="checkbox" name="tags" value="1" {{ 'checked' if use_tags }}> tag-aware rerank</label>
 <button type="submit">Search</button>
</form>
{% if note %}<p class="note">{{ note }}</p>{% endif %}
{% if q %}
 <p>{% if qtags %}Understood from your query:
   {% for cat, labels in qtags.items() %}{% for l in labels %}<span class="chip q">{{ cat }}: {{ l }}</span>{% endfor %}{% endfor %}
   {% else %}No hair-type, skin-tone or need terms recognised in the query.{% endif %}</p>
 <p class="meta">{{ hits|length }} results &middot; method: {{ method }}{{ ' + tags' if use_tags }}</p>
 {% for h in hits %}
  <div class="result">
   <strong>{{ h.rank }}. {{ h.doc.title or h.doc.id }}</strong>
   <span class="meta"> &middot; {{ h.doc.source }} &middot; score {{ '%.3f'|format(h.score) }}{% if h.doc.meta.get('skin_tone') %} &middot; reviewer skin tone: {{ h.doc.meta['skin_tone'] }}{% endif %}</span>
   <div>{{ h.doc.text[:380] }}{{ '...' if h.doc.text|length>380 }}</div>
   <div>{% for cat, labels in h.doc.tags.items() %}{% for l in labels|sort %}<span class="chip {{ 'hit' if l in h.matched.get(cat, []) }}">{{ l }}</span>{% endfor %}{% endfor %}</div>
  </div>
 {% else %}<p>No results.</p>{% endfor %}
{% endif %}
</body></html>"""


def create_app(engine, default_method: str = "hybrid") -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        q = request.args.get("q", "").strip()
        method = request.args.get("method", default_method)
        if method not in engine.methods:
            method = default_method
        use_tags = request.args.get("tags") == "1"
        hits = engine.search(q, method=method, k=10, use_tags=use_tags) if q else []
        return render_template_string(
            PAGE, q=q, method=method, methods=engine.methods, use_tags=use_tags, hits=hits,
            qtags={c: sorted(v) for c, v in engine.query_tags(q).items()} if q else {}, note=engine.dense_note,
        )

    @app.get("/api/search")
    def api_search():
        q = request.args.get("q", "").strip()
        if not q:
            return jsonify(error="missing q"), 400
        method = request.args.get("method", default_method)
        if method not in engine.methods:
            return jsonify(error=f"method must be one of {engine.methods}"), 400
        k = max(1, min(int(request.args.get("k", 10)), 100))
        hits = engine.search(q, method=method, k=k, use_tags=request.args.get("tags") == "1")
        return jsonify(
            query=q,
            query_tags={c: sorted(v) for c, v in engine.query_tags(q).items()},
            results=[
                {"rank": h.rank, "id": h.doc.id, "title": h.doc.title, "text": h.doc.text, "score": h.score,
                 "tag_match": h.tag_match, "tags": {c: sorted(v) for c, v in h.doc.tags.items()}}
                for h in hits
            ],
        )

    @app.get("/health")
    def health():
        return jsonify(status="ok", documents=len(engine.docs), methods=engine.methods)

    return app
