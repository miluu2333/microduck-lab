import unittest

import numpy as np

from endpoint_target import frame_result, verdict


class EndpointTargetTest(unittest.TestCase):
    def test_requires_two_matching_usable_frames(self):
        self.assertEqual(verdict(['red','red']),'target_found')
        self.assertEqual(verdict(['no_red','no_red']),'target_not_seen_here')
        for samples in ([],['red'],['red','no_red'],['unusable','no_red']):
            with self.subTest(samples=samples):
                self.assertEqual(verdict(samples),'target_unknown')

    def test_pixel_inputs(self):
        img=np.full((144,192,3),110,dtype=np.uint8)
        self.assertEqual(frame_result(img),'no_red')
        img[40:105,70:120]=[230,15,12]
        self.assertEqual(frame_result(img),'red')
        self.assertEqual(frame_result(np.zeros_like(img)),'unusable')
