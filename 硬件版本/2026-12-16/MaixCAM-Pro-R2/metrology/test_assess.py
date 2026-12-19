"""Protocol regressions. All captures generated locally inside metrology/."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from assess import evaluate,track,H,R,L,calibrated,classify,digest
from examples import HERE,calibration,demo,create_trial,save
import csv
import io


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        demo(HERE/"examples")
        cls.good=evaluate(HERE/"examples/positive.json",HERE/"examples/pass")
        cls.bad=evaluate(HERE/"examples/negative.json",HERE/"examples/reject")

    def test_fixed_geometry(self):
        for x,y,s in ((0.,0.,0.),(H,0.,H),(H+R,R,H+math.pi*R/2),
                      (0.,2*R,L/2),(-H-R,R,3*L/4),(-.2,0.,L-.2)):
            e,u=track(x,y)
            self.assertAlmostEqual(e,0.)
            self.assertAlmostEqual(u,s)
        self.assertAlmostEqual(track(0.,.005)[0],-5.)
        self.assertAlmostEqual(track(H+R+.005,R)[0],5.)

    def test_positive_is_never_hardware(self):
        self.assertTrue(self.good["criteria_met"])
        self.assertFalse(self.good["hardware_accepted"])
        for row in self.good["trials"]:
            self.assertTrue(row["line_complete"] and row["accepted"])
            self.assertLessEqual(row["line"]["upper_mm"],5.)
            self.assertLessEqual(row["hold"]["upper_mm"],5.)
            self.assertAlmostEqual(row["line"]["guard_mm"],1.77,places=5)

    def test_reject_each_defect(self):
        self.assertFalse(self.bad["criteria_met"])
        self.assertFalse(self.bad["hardware_accepted"])
        for x,code in zip(self.bad["trials"],("line_over_5mm","line_guard_band","lost",
                                              "frame_gap_or_reorder","incomplete_lap","hold_over_5mm")):
            self.assertFalse(x["accepted"],x)
            self.assertIn(code,x["issues"])
        r=self.bad["trials"][1]
        self.assertLess(r["line"]["peak_mm"],5.)
        self.assertGreater(r["line"]["upper_mm"],5.)
        self.assertFalse(self.bad["trials"][4]["line_complete"])

    def test_same_frame_cannot_move_reference(self):
        # Ignoring a 40 mm lever makes the independently tracked marker
        # centroid move >5 mm, while the measured body pose is unchanged.
        d=calibration()
        d["base_origin_in_marker_m"]=[0.,0.,0.]
        folder=HERE/"examples"
        trial=json.loads((folder/"positive.json").read_text())["trials"][0]
        result=classify(trial,calibrated(d),folder,csv.writer(io.StringIO()))
        self.assertGreater(result["line"]["peak_mm"],5.)
        self.assertFalse(result["accepted"])

    def test_repeated_capture_and_fake_evidence(self):
        folder=HERE/"examples"
        data=json.loads((folder/"positive.json").read_text())
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            data["calibration_file"]=str(folder/"calibration.json")
            for trial in data["trials"]:
                trial["csv"]=str(folder/trial["csv"])
            data["trials"][2]=dict(data["trials"][1],id="repeated")
            save(root/"repeat.json",data)
            repeated=evaluate(root/"repeat.json",root/"out")
            self.assertFalse(repeated["criteria_met"])
            self.assertIn("duplicate_capture",repeated["trials"][2]["issues"])
            data["source"]="measurement"
            save(root/"false.json",data)
            rejected=evaluate(root/"false.json",root/"out")
            self.assertFalse(rejected["hardware_accepted"])
            self.assertIn("synthetic calibration",rejected["violations"][0])

    def test_discontinuity_and_isolated_spike(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            for case,flag in [("time","invalid_raw_row"),("nan","invalid_raw_row"),("fall","fallen_or_contact"),
                              ("filled","filled"),("spike","line_over_5mm"),("command","nonzero_command_in_hold")]:
                row=create_trial(root,0,"walk",case)
                result=classify(row,calibrated(calibration()),root,csv.writer(io.StringIO()))
                self.assertFalse(result["accepted"])
                self.assertIn(flag,result["issues"])
                if case=="spike":
                    self.assertEqual(result["line"]["over_5mm"],1)


if __name__=="__main__":
    unittest.main(verbosity=2)

