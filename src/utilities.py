"""
This module contains various utilities that are used broadly
across other scripts and modules.

Author:
    Z. Vanderbosch (HET)

Last Updated:
    2026 Dec 3

"""
import numpy as np


class SphericalGeometry:
    """
    Utilities for various spherical geometry calculations
    """

    @staticmethod
    def angular_separation(ra1, de1, ra2, de2):
        '''
        Compute great circle angular separation between a list
        of coordinates (ra1, de1) and a single reference
        coordinate (ra2, de2) using the Vincenty formula:
        
        https://en.wikipedia.org/wiki/Great-circle_distance

        Parameters
        ----------
        ra1: array
            An array of RA values [radians]
        de1: array
            An array of Dec values [radians]
        ra2: float
            The reference RA [radians]
        de2: float
            The reference Dec [radians]

        Returns
        -------
        sep: float
            Angular separation in degrees
        '''

        # Calculate portions of the Vincenty equation
        deltaRA = abs(ra1 - ra2)
        t1 = np.cos(de2) * np.sin(deltaRA)
        t2 = np.cos(de1) * np.sin(de2)
        t3 = np.sin(de1) * np.cos(de2) * np.cos(deltaRA)
        t4 = np.sin(de1) * np.sin(de2)
        t5 = np.cos(de1) * np.cos(de2) * np.cos(deltaRA)

        # Vincenty equation
        sep = np.arctan2(np.sqrt(t1**2 + (t2-t3)**2), t4+t5)
        sep = np.rad2deg(sep)

        return sep