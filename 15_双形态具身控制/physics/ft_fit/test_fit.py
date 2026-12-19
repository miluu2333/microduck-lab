"""Regression tests for reading, mass bookkeeping and preserving the frozen plant."""
import csv
import unittest
from unittest.mock import patch

import numpy as np

import compare as c
import locomotion as frozen


class Fit(unittest.TestCase):
    def setUp(self):
        self.report = c.data()
        self.weights = c.parse_weights(self.report)

    def test_sources_and_reference(self):
        self.assertLess(self.report['datum_error_mm'], .001)
        self.assertEqual(len(self.report['native']),13)
        self.assertEqual(set(self.report['pairs']), {'MainPCB','ExtensionPCB','FanEnvelope'})
        summary = c.read(c.HERE/'equal.json')
        for name,sha in summary['sha256'].items():
            self.assertEqual(sha,c.fingerprint(c.APP/name))
        for form in ('walk','roll'):
            src = np.loadtxt(c.APP/'checks'/f'physics_{form}.csv',skiprows=1,delimiter=',')
            actual = np.loadtxt(c.HERE/f'reference_{form}.csv',skiprows=1,delimiter=',')
            np.testing.assert_allclose(src,actual,rtol=0,atol=.0000051)
            self.assertEqual(summary['trials'][form]['new']['line']['outcome'],'lap')
        with (c.HERE/'equal_turns.csv').open(encoding='utf8') as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows),16)
        self.assertTrue(all(r['fallen']=='False' for r in rows))

    def test_reject_empty_and_invalid(self):
        with self.assertRaises(ValueError):
            c.parse_weights(self.report,c.HERE/'weights_template.json')
        for value in (-1,False,0,float('nan'),float('inf'),'15'):
            with patch.object(c,'read',return_value=dict(self.weights,MainPCB=value)):
                with self.assertRaises(ValueError):
                    c.parse_weights(self.report,'unused')

    def test_independent_adapter(self):
        factory = frozen._scene
        for form in ('walk','roll'):
            old = c.Locomotion(form)
            new = c.private_adapter(self.report,self.weights)(form)
            base, revised = c.static(old),c.static(new)
            c.compare_com(base,revised,self.report,self.weights)
            self.assertIs(frozen._scene,factory)
            self.assertEqual(base['nactuators'],revised['nactuators'])
            np.testing.assert_allclose(old.m.geom('maix_FanEnvelope').size,[.0035,.0125,.0125])
            np.testing.assert_allclose(new.m.geom('maix_FanEnvelope').size,[.003,.0075,.0075])
            old.close()
            new.close()

    def test_equivalence_and_unit_perturbation(self):
        old = c.Locomotion('walk')
        control = c.private_adapter(self.report,self.weights,use_new=False)('walk')
        base = c.static(old)
        for key in ('total_g','com_mm','trunk_local_mm','principal_kg_m2'):
            np.testing.assert_allclose(base[key],c.static(control)[key],atol=1.e-11,rtol=0.)
        # Analytic +1 g unit perturbation. No sample weights are saved as measurements.
        with patch.object(c,'read',return_value=dict(self.weights,FanEnvelope=self.weights['FanEnvelope']+1)):
            unit = c.parse_weights(self.report,'unused')
        variant = c.private_adapter(self.report,unit)('walk')
        altered = c.static(variant)
        self.assertAlmostEqual(altered['total_g'],base['total_g']+1)
        c.compare_com(base,altered,self.report,unit,False)
        for bot in (old,control,variant):
            bot.close()


if __name__=='__main__':
    unittest.main()
