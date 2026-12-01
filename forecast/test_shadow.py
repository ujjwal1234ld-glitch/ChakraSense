"""Check prospective timestamps and exact storm/outcome matching using a local test database."""
import csv
import sqlite3
import tempfile
import unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path

from evaluate_bulletins import row_at_publication
from shadow import connect,record,verify,report
from predict import HERE


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db=connect(Path(self.temp.name)/"test.sqlite")
        self.addCleanup(self.db.close)
        self.path=Path(self.temp.name)/"storm.csv"
        self.now=datetime(2020,5,16,12,tzinfo=timezone.utc)
        self.path.write_bytes((HERE/"data/observations_example.csv").read_bytes())

    def log(self):
        return record(self.db,self.path,self.now-timedelta(hours=1),"test observation",self.now)

    def test_matching_and_retry(self):
        r=self.log()
        self.assertEqual(self.db.execute("SELECT observations_csv FROM inputs").fetchone()[0],
                         self.path.read_text(encoding="utf-8-sig"))
        valid=datetime.fromisoformat(r["valid_utc"])
        with self.assertRaises(sqlite3.IntegrityError):self.log()
        with self.assertRaises(ValueError):verify(self.db,r["storm"],valid+timedelta(hours=1),65,"later",valid)
        with self.assertRaises(ValueError):verify(self.db,"other-storm",valid,65,"later",valid)
        with self.assertRaises(ValueError):verify(self.db,r["storm"],valid,65,"later",self.now)
        verify(self.db,r["storm"],valid,65,"later",valid+timedelta(hours=2))
        with self.assertRaises(sqlite3.IntegrityError):verify(self.db,r["storm"],valid,70,"later",valid)
        g=next(iter(report(self.db).values()))
        self.assertEqual((g["logged"],g["verified"],g["pending"]),(1,1,0))
        self.assertEqual(g["strict"]["fn"]+g["strict"]["tp"],1)

    def test_no_backfilling_or_future_inputs(self):
        for pub,clock in [(self.now,self.now+timedelta(days=2)),
                          (self.now+timedelta(hours=1),self.now),
                          (self.now-timedelta(days=1),self.now)]:
            with self.assertRaises(ValueError):record(self.db,self.path,pub,"source",clock)

    def test_late_publication_does_not_enter_older_forecast(self):
        with (HERE/"data/imd_bulletins_2026.csv").open(newline="") as f:records=list(csv.DictReader(f))
        issue=records[4]
        original=row_at_publication(records,issue)
        late={**records[0],"wind_low_kt":"180","wind_high_kt":"180","published_utc":"2026-12-01T12:00:00Z"}
        self.assertEqual(original,row_at_publication(records+[late],issue))


if __name__=="__main__":unittest.main()
