from rescue import *
import unittest
class Demo(unittest.TestCase):
 def test_modes(self):
    for m in 'base listen sound rgb tof thermal'.split():self.assertIsInstance(observe(m,fixture(m)),dict)
 def test_roles(self):
    n=Node('a',{'rgb','tof'});old=n.assign('rgb',0);new=n.assign('tof',1);self.assertEqual(n.read(old,1,None)['status'],'hold');self.assertEqual(n.read(new,3,None)['status'],'hold');self.assertRaises(ValueError,n.assign,'thermal',4)
 def test_unknown(self):
    self.assertIsNone(observe('tof',[[None],[0],[0]])['candidate_sector']);self.assertIsNone(observe('listen',[.8]*30)['bearing_deg']);self.assertIsNone(observe('sound',{'deg':45,'confidence':.2})['bearing_deg']);self.assertFalse(observe('thermal',[[37]])['person_confirmed'])
if __name__=='__main__':unittest.main()
