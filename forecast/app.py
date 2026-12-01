"""Start the ChakraSense research forecast form on this computer."""
import argparse
import csv
import html
import io
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
import webbrowser

from observations import forecast
from predict import HERE

SAMPLE=(HERE/"data/observations_example.csv").read_text(encoding="utf-8-sig")
PAGE=(HERE/"app.html").read_text(encoding="utf-8")


class ForecastPage(BaseHTTPRequestHandler):
    def page(self,sample=SAMPLE,output="",status=200):
        body=PAGE.replace("{{output}}",output).replace("{{sample}}",html.escape(sample))
        self.respond(body.encode("utf-8"),status)

    def respond(self,body,status):
        self.send_response(status)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path=="/replay":
            self.respond((HERE/"Replay.html").read_bytes(),200)
        elif self.path=="/":
            self.page()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path!="/forecast":
            self.send_error(404)
            return
        sample=""
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=250000:
                raise ValueError("Enter up to 250 KB of observation text.")
            sample=parse_qs(self.rfile.read(size).decode("utf-8")).get("observations",[""])[0]
            r=forecast(io.StringIO(sample.strip().lstrip("\ufeff")))
            flag="Flagged" if r["ri_flag"] else "Below threshold"
            now=datetime.now(timezone.utc)
            observed=datetime.fromisoformat(r["issue_utc"])
            valid=datetime.fromisoformat(r["valid_utc"])
            title="24-hour research forecast"
            if valid<=now:
                title="Historical forecast"
            elif observed>now:
                title="Future-dated scenario"
            result=(f'<section aria-live="polite"><h2>{title}</h2>'
                    f'<p class="number">{r["forecast_wind_kt"]:.1f} kt</p>'
                    f'<p>Latest observation {observed:%Y-%m-%d %H:%M} UTC</p>'
                    f'<p>Valid {r["valid_utc"][:16].replace("T"," ")} UTC</p>'
                    f'<p>Rapid intensification &middot; {flag} &middot; score {r["ri_score"]:.3f} '
                    f'(threshold {r["ri_threshold"]:.4f})</p></section>')
        except (ValueError,csv.Error) as exc:
            self.page(sample,f'<p role="alert">{html.escape(str(exc))}</p>',400)
            return
        self.page(sample,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=0,help="Default: select an available local port.")
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),ForecastPage) as server:
        url=f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {url} on this computer. Press Ctrl+C to stop.",flush=True)
        if not args.no_browser: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
