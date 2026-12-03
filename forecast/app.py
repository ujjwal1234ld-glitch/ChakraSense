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
    def page(self,sample=SAMPLE,output="",status=200,guidance=""):
        body=(PAGE.replace("{{output}}",output).replace("{{guided_open}}"," open" if guidance else "")
              .replace("{{guidance}}",html.escape(guidance)).replace("{{sample}}",html.escape(sample)))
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
        elif self.path=="/guidance-example":
            self.page((HERE/"data/guided_track_example.csv").read_text(),
                      guidance=(HERE/"data/prior_forecast_example.csv").read_text())
        elif self.path=="/":
            self.page()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path!="/forecast":
            self.send_error(404)
            return
        sample=""
        guidance=""
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=250000:
                raise ValueError("Enter up to 250 KB of observation text.")
            form=parse_qs(self.rfile.read(size).decode("utf-8"))
            sample=form.get("observations",[""])[0]
            guidance=form.get("guidance",[""])[0].strip()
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
            if guidance:
                from guided_forecast import compare_stream,read_guidance
                variants=compare_stream(io.StringIO(sample.strip().lstrip("\ufeff")),
                                        read_guidance(io.StringIO(guidance.lstrip("\ufeff"))),("allocated","budget"))
                lower=variants["allocated"]
                higher=variants["budget"]
                source=", ".join(lower["aids"])
                if source:
                    detail=f"Earlier guidance used: {html.escape(source)}."
                else:
                    detail="No earlier forecast matched this storm and observation time. Both alerts used their fallback rules."
                result+=(f'<section><h2>Experimental guidance comparison</h2><p>{detail}</p>'
                         f'<p>24-hour wind estimate: <strong>{lower["forecast_wind_kt"]:.1f} kt</strong>.</p>'
                         f'<p>Lower false-alarm count in the historical test (22 of 50 RI windows caught, 15 false alarms): '
                         f'<strong>{"Flagged" if lower["ri_flag"] else "Below threshold"}</strong>.</p>'
                         f'<p>Higher detection in the historical test (29 of 50 caught, 27 false alarms): '
                         f'<strong>{"Flagged" if higher["ri_flag"] else "Below threshold"}</strong>.</p>'
                         '<p>On the separate 2026 two-storm replay these rules caught 0 of 3 and 1 of 3 definite RI windows, respectively.</p></section>')
        except (ValueError,csv.Error) as exc:
            self.page(sample,f'<p role="alert">{html.escape(str(exc))}</p>',400,guidance)
            return
        self.page(sample,result,guidance=guidance)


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
