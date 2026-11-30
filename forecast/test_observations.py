"""Regression checks for the raw-observation entry point. Run this file with Python."""
import csv
import io
import unittest
from datetime import datetime,timedelta,timezone
from history_features import history_fields, OPTIONAL

from observations import forecast
from predict import HERE, load_model, predict


class ObservationForecastTest(unittest.TestCase):
    def setUp(self):
        self.sample=(HERE/"data/observations_example.csv").read_text()

    def test_each_issue_time_matches_the_prepared_features(self):
        with (HERE/"data/track_example.csv").open(newline="") as f:
            reference=list(csv.DictReader(f))
        lines=self.sample.splitlines()
        for i,row in enumerate(reference,1):
            raw=forecast(io.StringIO("\n".join(lines[:i+1])))
            w,p,flag=predict(load_model("track"),row)
            self.assertAlmostEqual(raw["forecast_wind_kt"],w,delta=.0051)
            self.assertAlmostEqual(raw["ri_score"],p,delta=.00000051)
            self.assertEqual(raw["ri_flag"],flag)

    def test_no_duplicate_timestamps(self):
        with self.assertRaisesRegex(ValueError,"Duplicate timestamp"):
            forecast(io.StringIO(self.sample+"\n"+self.sample.splitlines()[-1]))

    def test_ignore_row_order(self):
        header,*rows=self.sample.splitlines()
        shuffled="\n".join([header,*reversed(rows)])
        self.assertEqual(forecast(io.StringIO(shuffled)),forecast(io.StringIO(self.sample)))

    def test_future_and_expired_agency_records_do_not_enter_features(self):
        t=datetime(2020,5,16,9,tzinfo=timezone.utc)
        empty={**dict.fromkeys(OPTIONAL),"current_wind":30,"lat":11,"lon":86,"land_km":567}
        history={t:empty,t-timedelta(hours=7):{**empty,"us_wind":45}}
        observed=history_fields(history,t)
        self.assertIsNone(observed["us_wind"])
        history[t+timedelta(hours=3)]={**empty,"us_wind":110,"current_wind":90}
        self.assertEqual(observed,history_fields(history,t))


if __name__=="__main__":
    unittest.main()
