"""Check old-cycle joins, publication timestamps, ambiguous records and fallbacks."""
import io
import unittest
from datetime import datetime, timedelta, timezone

from collect_advisories import warnings,match
from collect_guidance import decks,interpolate
from guided_forecast import compare_stream,output,read_guidance
from predict import HERE


class GuidanceTests(unittest.TestCase):
    message = """WTIO31 PGTW 010300 SUBJ/TROPICAL CYCLONE 02B (TEST) WARNING NR 001//
    WARNING POSITION: 010000Z --- NEAR 15N 90E
    PRESENT WIND DISTRIBUTION: MAX SUSTAINED WINDS - 035 KT
    12 HRS, VALID AT: 011200Z --- 15N 91E MAX SUSTAINED WINDS - 055 KT
    24 HRS, VALID AT: 020000Z --- 15N 92E MAX SUSTAINED WINDS - 075 KT
    36 HRS, VALID AT: 021200Z --- 15N 93E MAX SUSTAINED WINDS - 085 KT NNNN"""
    zero = datetime(2026,11,1,tzinfo=timezone.utc)
    header = "storm_id,time,aid,cycle,wind_at_origin_kt,wind_at_target_kt,published_utc\n"

    def test_match(self):
        m = warnings(self.message,"TEST",self.zero-timedelta(days=2))
        self.assertEqual(len(m),1)
        self.assertIsNone(match(m,self.zero+timedelta(hours=2)))
        _,issued,start,end = match(m,self.zero+timedelta(hours=6))
        self.assertEqual(issued,self.zero+timedelta(hours=3))
        self.assertEqual((start,end),(45,80))
        self.assertFalse(warnings(self.message,"OTHER",self.zero))
        self.assertFalse(warnings(self.message+" "+self.message.replace("075 KT","060 KT"),"TEST",self.zero))

    def test_future_report_or_cycle_is_rejected(self):
        line = "S,2026-11-01T06:00Z,JTWC,2026-11-01T00:00Z,45,80,2026-11-01T03:00Z"
        self.assertEqual(len(read_guidance(io.StringIO(self.header+line))),1)
        for bad in (line.replace("T03:00","T07:00"),line.replace("T00:00","T05:00"),
                    line.replace(",80,",",nan,"),line+"\n"+line):
            with self.assertRaises(ValueError):
                read_guidance(io.StringIO(self.header+bad))

    def test_conflicting_lead_and_missing_guidance(self):
        text = "\n".join("IO, 02, 2026110100, 03, JTWC, 012, 150N, 0900E, "+str(w) for w in (45,50,45))
        self.assertIsNone(decks(text,"IO022026")["JTWC"][self.zero][12])
        self.assertIsNone(interpolate({0:30,24:70},12))
        base=(50.,.10,False,.25,True)
        self.assertEqual(output(base,None,{"fallback":"strict"}),base[:3])
        self.assertEqual(output(base,None,{"fallback":"balanced"}),(50.,.25,True))

    def test_published_example_and_guidance_headers(self):
        folder=HERE/"data"
        with (folder/"prior_forecast_example.csv").open() as f:
            aids=read_guidance(f)
        with (folder/"guided_track_example.csv").open() as f:
            result=compare_stream(f,aids,("budget","allocated"))
        self.assertEqual(result["budget"]["aids"],["NVGM"])
        self.assertIsNone(result["allocated"]["fallback_used"])
        self.assertEqual(result["budget"]["forecast_wind_kt"],result["allocated"]["forecast_wind_kt"])
        for csv_text in ("badheader\nraw\n",self.header+"S,2026-11-01T06:00Z,JTWC"):
            with self.assertRaises(ValueError):
                read_guidance(io.StringIO(csv_text))
