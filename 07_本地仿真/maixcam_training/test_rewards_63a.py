import math
import unittest

import torch

from rewards_63a import gait_quality, imitation_cost, pivot_terms


def pose(degrees):
    a = math.radians(degrees) / 2
    return torch.tensor([[0., 0., .115, math.cos(a), 0., 0., math.sin(a)]])


class RewardTests(unittest.TestCase):
    def test_support_on_slope(self):
        twist = torch.tensor([[.3, 0., .6]]).repeat(7, 1)
        velocity = twist.clone()
        velocity[1, 0] = 0
        velocity[2, 0] = .6
        contacts = torch.tensor([[True, False]]).repeat(7, 1)
        contacts[3] = False
        normal = torch.tensor([[-.6, 0., .8]]).repeat(7, 1)
        feet = torch.zeros(7, 2, 3)
        feet[:, 1] = 10.  # swing foot must not affect stance slip
        feet[0, 0] = normal[0]
        feet[4, 0, 1] = .2
        yaw = twist[:, 2].clone()
        yaw[5] *= -1
        twist[6] = 0.
        score = gait_quality(twist, velocity, yaw, contacts, feet, normal)
        self.assertAlmostEqual(score[0].item(), 1.)
        self.assertTrue((score[[1, 3, 6]] == 0).all())
        self.assertTrue((score[1:] < score[0]).all())

    def test_pivot(self):
        twist = torch.tensor([[0., 0., .6]]).repeat(5, 1)
        yaw = torch.tensor([-.6, 0., .3, .6, 1.2])
        xy = torch.zeros(5, 2)
        p, a, d = pivot_terms(twist, yaw, xy)
        self.assertTrue(p[0] < p[1] == d[1] == 0)
        self.assertTrue(p[1] < p[2] < p[3] > p[4])
        self.assertTrue(a[3] > a[4])
        torch.testing.assert_close(pivot_terms(-twist, -yaw, xy), (p, a, d))
        self.assertLess(pivot_terms(twist, yaw, xy + .05)[2][3], d[3])

    def test_no_pivot_for_stand_or_arc(self):
        twist = torch.tensor([[0., 0., 0.], [.1, 0., .6]])
        for term in pivot_terms(twist, torch.ones(2), torch.zeros(2, 2)):
            torch.testing.assert_close(term, torch.zeros(2))

    def test_wrap_and_quaternion_sign(self):
        target = pose(179)
        zero = torch.zeros(1)
        def cost(q):
            return imitation_cost(target, target[:, :3], q, zero, zero)
        self.assertEqual(cost(-target[:, 3:]).item(), 0.)
        self.assertLess(cost(pose(-179)[:, 3:]).item(), .001)
        self.assertGreater(cost(pose(0)[:, 3:]).item(), .59)

    def test_world_model_gradients(self):
        target = pose(0)
        aux = pose(35)
        aux[:, 0] = .1
        aux.requires_grad_()
        rate = torch.tensor([.6], requires_grad=True)
        cost = imitation_cost(aux, target[:, :3], target[:, 3:], rate, torch.zeros(1))
        self.assertTrue(0 < cost.item() < .90)
        cost.sum().backward()
        self.assertTrue(torch.isfinite(aux.grad).all())
        self.assertTrue(rate.grad.item() > 0 and aux.grad[0, 0] > 0 and aux.grad[0, 6] > 0)


if __name__ == '__main__':
    unittest.main()
