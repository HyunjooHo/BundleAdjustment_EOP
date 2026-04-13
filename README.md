# EOP Estimation Using Bundle Adjustment

"""
EOP refinement using collinearity equations and iterative least squares.

Author: Hyunjoo Ho
"""

This code implements a bundle adjustment for estimating and refining the exterior orientation parameters (EOPs) of multiple nadir-view images.

Using image observations and ground control points, the workflow:
- uses fixed initial IOP values,
- converts pixel coordinates into image coordinates,
- estimates initial EOPs for each image from sensor geometry,
- optionally allows external initial EOP values to be supplied, and
- refines the EOPs through the collinearity equations and a Gauss-Markov least-squares adjustment.