"""Dependency-light browser preview; not a substitute for the official Streamlit submission."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from html import escape
from prediction import GROUPS,LABELS,INTEGER,schema,predict_customer
from preprocessing import NUMERIC

def render(values=None,result=None,error=None):
    s=schema(); values=values or {**s['numeric_defaults'],**s['categorical_defaults']}; fields=[]
    for title, names in GROUPS:
        fields.append(f'<section><h2>{title}</h2><div class="grid">')
        for n in names:
            val=values.get(n,''); label=escape(LABELS[n]); key=escape(n)
            if n=='pdays' or n not in NUMERIC:
                options=([999]+list(range(int(s['numeric_ranges'][n][0]),int(s['numeric_ranges'][n][1])+1))) if n=='pdays' else s['categorical_options'][n]
                opts=''.join(f'<option value="{escape(str(v))}" {"selected" if str(v)==str(val) or (n=="pdays" and str(val)==str(float(v))) else ""}>{escape(str(v))}</option>' for v in options)
                widget=f'<select name="{key}">{opts}</select>'
            else:
                lo,hi=s['numeric_ranges'][n]; widget=f'<input required type="number" step="{"1" if n in INTEGER else "any"}" min="{lo}" max="{hi}" name="{key}" value="{escape(str(val))}">'
            fields.append(f'<label>{label}{widget}</label>')
        fields.append('</div></section>')
    out=''
    if result: out=f'<div class="result" id="result"><h2>Prediction: {result["prediction"]}</h2><p>Uncalibrated score: <b>{result["score"]:.3f}</b> &nbsp; | &nbsp; Threshold: {result["threshold"]:.2f}</p><p>Academic decision support only; not a probability or guarantee.</p></div>'
    if error: out=f'<div class="result">{escape(error)}</div>'
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bank Marketing Decision Support</title><style>body{margin:0;background:#f4f7fa;color:#152b3e;font:16px system-ui,sans-serif}main{max-width:1000px;margin:auto;padding:32px 22px}header{border-bottom:1px solid #b9cbd4;padding-bottom:18px}h1{font-size:30px;margin:0 0 8px}h2{font-size:18px;margin:0 0 18px}.muted{color:#51677a}section,.result{background:white;padding:23px;margin:20px 0;border:1px solid #d6e1e7;border-radius:12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:18px}label{font-size:13px;font-weight:600;display:flex;flex-direction:column;gap:8px}input,select{box-sizing:border-box;width:100%;padding:10px;border:1px solid #bdcbd4;border-radius:6px;background:white;font:inherit}button{background:#154e65;color:white;border:0;border-radius:8px;padding:14px 22px;font-weight:bold;cursor:pointer}.result{border-left:5px solid #154e65}</style><main><header><h1>Bank Marketing Decision Support System</h1><div class="muted">Random Forest · 4,119 historical records · Before the current call</div></header><p>Local academic preview. Use hypothetical data only. The score is uncalibrated and not suitable for real banking decisions.</p>'''+out+'<form method="POST">'+''.join(fields)+'<button type="submit">Predict subscription</button></form><p class="muted">Official submission interface: Streamlit (app.py). This local preview uses the same saved model and prediction logic.</p></main></html>'

class Handler(BaseHTTPRequestHandler):
    def reply(self,body,code=200):
        b=body.encode();self.send_response(code);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self): self.reply(render())
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0 <= n <= 10000:
                raise ValueError('Invalid request size')
            fields = parse_qs(self.rfile.read(n).decode(), keep_blank_values=True)
            if any(len(values) != 1 for values in fields.values()):
                raise ValueError('Submit exactly one value per field.')
            values = {key: items[0] for key, items in fields.items()}
            self.reply(render(values, predict_customer(values)))
        except ValueError as e: self.reply(render(locals().get('values'),error=str(e)),400)

if __name__=='__main__':
    print('Open http://127.0.0.1:8502');ThreadingHTTPServer(('127.0.0.1',8502),Handler).serve_forever()
