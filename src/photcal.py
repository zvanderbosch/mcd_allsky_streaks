"""
This module provides utilities used for photometric calibration
of the Fisheye images.

Author:
    Z. Vanderbosch (HET)

Last Updated:
    2026 Dec 3

"""

import os
import json
import subprocess
import numpy as np
import astropy.units as u
import astropy.wcs as wcs
import matplotlib.pyplot as plt
import astropy.coordinates as coord

from pathlib import Path
from dataclasses import dataclass
from typing import Any, Mapping, Tuple, Literal
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.table import Table
from astropy.stats import sigma_clipped_stats
from astropy.visualization import PercentileInterval
from photutils.detection import DAOStarFinder

# Local imports
import filepaths as fp
import printcolors as pc

# Fall back to XCB to avoid QT5 wayland warnings
os.environ["QT_QPA_PLATFORM"] = "xcb"

# Define print status prefix
scriptName = 'imageproc.py'
PREFIX = f'{pc.GREEN}{scriptName:19s}{pc.END}: '