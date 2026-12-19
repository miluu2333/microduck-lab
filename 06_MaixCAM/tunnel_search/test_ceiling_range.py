import unittest
import numpy as np
from ceiling_range import plane_center

class CeilingRangeTests(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[170.,0,95.5],[0,170.,71.5],[0,0,1.]])
        self.up=np.array([0.,0.,1.]);self.origin=np.array([.032,-.011,.2]);self.center=np.array([.05,-.012,.55]);a=.081
        corners=self.center+np.array([[-a,a,0],[a,a,0],[a,-a,0],[-a,-a,0]])
        angle=.28;s,c=np.sin(angle),np.cos(angle);self.R=np.array([[c,0,s],[0,1.,0],[-s,0,c]])
        rays=(corners-self.origin)@self.R;pix=rays@self.K.T;self.pix=pix[:,:2]/pix[:,2:]
    def test_horizontal_square_with_tilted_camera(self):
        result=plane_center(self.pix,self.K,self.R,self.origin,self.up)
        np.testing.assert_allclose(result,self.center,atol=1e-10)
    def test_wrong_side_of_plane(self):
        self.assertIsNone(plane_center(self.pix,self.K,self.R,self.origin,-self.up))
    def test_inconsistent_square(self):
        self.pix[2]+=np.array([30.,20.]);self.assertIsNone(plane_center(self.pix,self.K,self.R,self.origin,self.up))
