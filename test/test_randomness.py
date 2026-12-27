# Copyright 2026 The Kubric Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pytest

from kubric import randomness


def sample_points(inner_radius, outer_radius, offset, nr_points=10000):
  rng = np.random.RandomState(0)
  return np.array([
      randomness.sample_point_in_half_sphere_shell(inner_radius, outer_radius, offset, rng)
      for _ in range(nr_points)])


@pytest.mark.parametrize("inner_radius, outer_radius, offset", [
    (1.5, 1.7, 0.1),
    (7., 9., 0.1),
    (7., 9., 2.),
])
def test_half_sphere_shell_bounds(inner_radius, outer_radius, offset):
  points = sample_points(inner_radius, outer_radius, offset)
  distance = np.linalg.norm(points, axis=1)
  assert distance.min() >= inner_radius - 1e-9
  assert distance.max() <= outer_radius + 1e-9
  assert points[:, 2].min() >= offset


@pytest.mark.parametrize("inner_radius, outer_radius, offset", [
    (7., 9., 0.),
    (7., 9., 0.1),
    (7., 9., 2.),
])
def test_half_sphere_shell_is_uniform(inner_radius, outer_radius, offset):
  points = sample_points(inner_radius, outer_radius, offset)
  # On a sphere of radius r, uniform points have a uniform z. Here z goes from offset to r.
  distance = np.linalg.norm(points, axis=1)
  height = (points[:, 2] - offset) / (distance - offset)
  counts, _ = np.histogram(height, bins=10, range=(0, 1))
  # 1000 points are expected in each bin, with a standard deviation of 30.
  np.testing.assert_allclose(counts, 1000, atol=150)
