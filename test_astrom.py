"""
Script used to test astrometric plate solving

Author:
    Z. Vanderbosch (HET)

Last Updated:
    2026 Dec 2
"""

import sys
sys.path.insert(0, "./src")

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors

from glob import glob
from functools import partial
from multiprocessing import Pool
from astropy.stats import sigma_clipped_stats
from astropy.visualization import PercentileInterval
piv = PercentileInterval(95.)

# Local imports
import filepaths as fp
import printcolors as pc
from imageproc import ImageIO
from imageproc import ImagePositioning as ImPos
from imageproc import PlateSolve

# Fall back to XCB to avoid QT5 wayland warnings
os.environ["QT_QPA_PLATFORM"] = "xcb"

# Define some workign directories
astDir = f"{fp.dataDir}/stamps/astrometry" # Astrometry data

# Load a raw FITS image
fitsFile1 = f"{fp.dataDir}/ALPACA.2026-08-08T23:22:17.570.fits"
# fitsFile1 = f"{fp.dataDir}/ALPACA.2026-08-08T23:24:21.850.fits"
image1 = ImageIO.load(fitsFile1)

# Divide the original image into a grid of smaller images
cs = 1000  # crop size for stamps in pixel units
numrings = 1
ydim,xdim = image1.data.shape
xcen = np.floor(xdim/2)+1
ycen = np.floor(ydim/2)+1

# Find the Fisheye optical center XY coordinates
optCenterX, optCenterY, optRadius, pixMask = ImPos.findFisheyeCenter(
    image1, binFactor=1, bkgSigma=5.0
)

rawStamps1 = []
for ring in range(numrings):
    for xshift in range(-ring,ring+1):
        for yshift in range(-ring,ring+1):

            # Make sure the shift belongs to the given ring
            if (abs(xshift) < ring) and (abs(yshift) < ring):
                continue

            # Get file names for each stamp
            stampPath1 = f"{fp.dataDir}/stamps/stamp_r{ring:02d}_{xshift:+03d}{yshift:+03d}_1.fits"
            stampPath1 = stampPath1.replace("-","m").replace("+","p")

            # Create new ImageData object for stamp
            stampXcen = xcen + xshift*cs
            stampYcen = ycen + yshift*cs
            stampHeader = image1.header.copy()
            stampHeader['STAMPX0'] = int(stampXcen-cs/2)
            stampHeader['STAMPY0'] = int(stampYcen-cs/2)
            stampHeader['STAMPSIZ'] = cs
            stampImage1 = ImageIO.create(
                data=image1.data[
                    int(stampYcen-cs/2):int(stampYcen+cs/2),
                    int(stampXcen-cs/2):int(stampXcen+cs/2)
                ],
                header=stampHeader,
                save_to=stampPath1
            )
            rawStamps1.append(stampImage1)



# Solve all images, using multiprocessing
partialSolver = partial(
    PlateSolve.fullPlateSolveANet, 
    astDir=astDir,
    useExistingSolve=True,
    plotImage=True
)

solvedStamps = []
astFiles = []
with Pool(processes=fp.numThreads) as pool:
    results = pool.imap_unordered(partialSolver,rawStamps1)
    for res in results:
        solvedStamps.append(res[0])
        astFiles.append(res[1])

# Re-sort the stamps list 
stampFiles = [s.path for s in solvedStamps]
sortIndex = sorted(range(len(stampFiles)), key=lambda i: stampFiles[i])
solvedStamps = [solvedStamps[i] for i in sortIndex]

# Get Zenith position
zenithXY = ImPos.getZenithPosition(solvedStamps[0])

#Validate the astro,etric fit
PlateSolve.validateWCS(
    solvedStamps[0],
    astFiles[0][2] # The corr file
)


# # Generate diagnostic figure for full-frame image
# fig,ax = plt.subplots(1,1,figsize=(14,14))

# # Show the mask with holes filled
# # ax[0].imshow(pixMask,vmin=0,vmax=1,cmap='Greys_r',origin='lower')

# # Show full image
# vmin,vmax = piv.get_limits(image1.data)
# ax.imshow(image1.data,vmin=vmin,vmax=vmax,cmap='nipy_spectral',origin='lower')

# # Show markers for CCD and optical centers
# ax.scatter(
#     zenithXY[0],
#     zenithXY[1],
#     marker='o',
#     edgecolor='k',
#     facecolor='gold',
#     linewidth=0.75,
#     s=75,
#     label=f'Zenith ({zenithXY[0]:.0f},{zenithXY[1]:.0f})'
# )
# ax.scatter(
#     xcen,
#     ycen,
#     marker='X',
#     edgecolor='k',
#     facecolor='w',
#     linewidth=0.75,
#     s=120,
#     label=f'Chip Center ({xcen:.0f},{ycen:.0f})'
# )
# ax.scatter(
#     optCenterX,
#     optCenterY,
#     marker='P',
#     edgecolor='k',
#     facecolor='r',
#     linewidth=0.75,
#     s=100,
#     label=f'Optical Center ({optCenterX:.0f},{optCenterY:.0f})'
# )

# # Add patch showing extent of image stamp
# circ = patches.Circle(
#     (optCenterX, optCenterY), 
#     optRadius, 
#     linewidth=2, 
#     edgecolor='r', 
#     facecolor='None',
#     label='_none'
# )
# ax.add_patch(circ)

# # Add legend
# ax.legend(loc='lower right',fontsize=14)

# plt.show()
# plt.close()


# ringColors = ['r','royalblue','forestgreen','goldenrod','mediumpurple']

# # Add rectangle patch to image
# ringsLabeled = []
# for stamp in solvedStamps:

#     # Recreate ring/shift data from filename
#     imgName = stamp.path.split('/')[-1]
#     ringnum = int(imgName.split("_")[1].strip("r"))
#     xyshift = imgName.split("_")[2]
#     if xyshift[0] == 'p':
#         xshift = int(imgName.split("_")[2][1:3])
#     else:
#         xshift = -int(imgName.split("_")[2][1:3])
#     if xyshift[3] == 'p':
#         yshift = int(imgName.split("_")[2][4:6])
#     else:
#         yshift = -int(imgName.split("_")[2][4:6])
#     stampXcen = xcen + xshift*cs
#     stampYcen = ycen + yshift*cs

#     ringLabel = f'Ring {ringnum}'
#     if ringLabel in ringsLabeled:
#         ringLabel = '_none'
#     else:
#         ringsLabeled.append(ringLabel)
    
#     # Add patch showing extent of image stamp
#     rect = patches.Rectangle(
#         (stampXcen - cs/2, stampYcen - cs/2), 
#         cs, cs, 
#         linewidth=2, 
#         edgecolor=mcolors.to_hex(ringColors[ringnum])+'FF', 
#         facecolor=mcolors.to_hex(ringColors[ringnum])+'22',
#         zorder=10-ringnum,
#         label=ringLabel
#     )
#     ax.add_patch(rect)

#     # Add symbol indicating whether plate was solved or not
#     if stamp.header['PLTSOLVD']:
#         ax.scatter(stampXcen, stampYcen, marker='o', c='g', s=100)
#     else:
#         ax.scatter(stampXcen, stampYcen, marker='X', c='r', s=100)

# ax.legend()
# plt.savefig(f"{fp.dataDir}/full_frame_pltsolvd.png",dpi=100,bbox_inches='tight')
# plt.close()
