"""
Visualizations of multivariate distributions.

This subpackage collects plotting tools for exploring the structure of joint
distributions. It provides an UpSet-style plot of the atoms of a
distribution's information diagram, which scales to an arbitrary number of
random variables (unlike Venn/Euler diagrams), and MacKay-style Hinton
diagrams of bivariate distributions.
"""

from .hinton import *
from .upset import *
