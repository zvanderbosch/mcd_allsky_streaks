"""
All-sky image processing routines

This script will process and analyze all-sky fisheye images
to detect streaks from satellites and potentially from other 
artificial and natural sources (e.g. planes, meteors, NEOs).

Author:
    Z. Vanderbosch (HET)

Last Updated:
    2026 Sept 29

"""

import os
import cv2
import json
import warnings
import subprocess
import numpy as np
import pandas as pd
import astropy.units as u
import astropy.wcs as wcs
import matplotlib.pyplot as plt
import astropy.coordinates as coord

from os.path import isfile
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Mapping, Tuple, Literal
from scipy import ndimage as ndi
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.table import Table
from astropy.stats import sigma_clipped_stats
from astropy.visualization import PercentileInterval
from photutils.detection import DAOStarFinder

# Local imports
import utilities as util
import filepaths as fp
import printcolors as pc

# Ignore annoying astropy warnings
from astropy.utils.exceptions import AstropyWarning
warnings.simplefilter('ignore', category=AstropyWarning)

# Fall back to XCB to avoid QT5 wayland warnings
os.environ["QT_QPA_PLATFORM"] = "xcb"

# Define print status prefix
scriptName = 'imageproc.py'
PREFIX = f'{pc.GREEN}{scriptName:19s}{pc.END}: '


@dataclass(frozen=True)
class ImageData:
    """Class to store all-sky image data, header, and path"""

    data: np.ndarray
    header: Mapping[str, Any] | None
    path: str | None


class ImageIO:
    """Utilities for various FITS image IO tasks"""

    @staticmethod
    def load(
            source: str | Path
        ) -> ImageData:
        """
        Load primary-HDU image data and header for one FITS file.
        """

        # Get path to FITS file
        fits_source = str(source)
        if not isfile(fits_source):
            raise FileExistsError(f"FITS file not found: {fits_source}")
        
        # Open FITS file and retrieve data/header
        with fits.open(fits_source, memmap=False) as hdul:
            header = hdul[0].header
            data = np.array(hdul[0].data, copy=True).astype(np.float64)

        # Check that data is not empty
        if data.ndim == 0:
            raise ValueError(f"Primary HDU has no pixel data: {fits_source}")
        
        return ImageData(
            data=data,
            header=header,
            path=fits_source
        )
    
    @staticmethod
    def create(
            data: np.ndarray,
            header: Mapping[str, Any] | None = None,
            save_to: str | Path | None = None
        ) -> ImageData:
        """
        Create new ImageData object from provided data + header,
        optionally save to a FITS file.
        """

        # Define print status prefix
        funcName = 'ImageIO.create'
        funcPrefix = f'{PREFIX}({pc.ORANGE}{funcName}{pc.END}) '
        
        # Save to file if a path is given
        if save_to:
            if header:
                if isinstance(header,dict):
                    header = fits.Header(header)
                newHDU = fits.PrimaryHDU(data=data, header=header)
            else:
                newHDU = fits.PrimaryHDU(data=data)
            newHDU.writeto(save_to, overwrite=True)
            print(f"{funcPrefix}Saved image to FITS file: {save_to.split('/')[-1]}")
        
        return ImageData(
            data=data,
            header=header,
            path=save_to
        )
    
    @staticmethod
    def makeStamps(
            image1: ImageData,
            image2: ImageData,
            stampSize: int,
            numRings: int,
            diffType: Literal["2-1","1-2"] = "2-1",
            xyCenter: Tuple[int,int] | None = None,
            saveStamps: bool = False
        ) -> list:
        """
        Function to create difference image stamps
        """

        # Define directory to save stamps in
        stampDir = f"{fp.dataDir}/stamps"

        # Get image X,Y central pixel coordinates
        if xyCenter is None:
            ydim,xdim = image1.data.shape
            xcen = np.floor(xdim/2)+1
            ycen = np.floor(ydim/2)+1
        else:
            xcen = xyCenter[0]
            ycen = xyCenter[1]


        # Lists to store difference images in
        diffStamps = []

        # Iterate over each stamp, starting with central ring and moving outward
        for ring in range(numRings):
            for xshift in range(-ring,ring+1):
                for yshift in range(-ring,ring+1):

                    # Make sure the stamp belongs to the current ring
                    if (abs(xshift) < ring) and (abs(yshift) < ring):
                        continue

                    # Get center and extent of the current stamp
                    # X = column dimension, Y = row dimension
                    stampXcen = xcen + xshift*stampSize
                    stampYcen = ycen + yshift*stampSize
                    stampX0 = int(stampXcen-stampSize/2) 
                    stampX1 = int(stampXcen+stampSize/2)
                    stampY0 = int(stampYcen-stampSize/2)
                    stampY1 = int(stampYcen+stampSize/2)


                    # Create new ImageData object for stamp
                    stampXcen = xcen + xshift*stampSize
                    stampYcen = ycen + yshift*stampSize
                    stampImage1 = ImageIO.create(
                        data=image1.data[
                            stampY0:stampY1, stampX0:stampX1,
                        ]
                    )
                    stampImage2 = ImageIO.create(
                        data=image2.data[
                            stampY0:stampY1, stampX0:stampX1,
                        ]
                    )

                    # Define path for saved stamp FITS file
                    if saveStamps:
                        diffimPath = f"{stampDir}/stamp_r{ring:02d}_{xshift:+03d}{yshift:+03d}_diff.fits"
                        diffimPath = diffimPath.replace("-","m").replace("+","p")
                    else:
                        diffimPath = None

                    # Calculate the difference image data array
                    stampData1 = stampImage1.data - np.nanmean(stampImage1.data)
                    stampData2 = stampImage2.data - np.nanmean(stampImage2.data)
                    if diffType == "2-1":
                        diffData = stampData2 - stampData1
                    elif diffType == "1-2":
                        diffData = stampData1 - stampData2

                    # Generate the difference image header
                    diffHDR = image2.header
                    diffHDR['X0'] = stampX0
                    diffHDR['Y0'] = stampY0
                    diffHDR['X1'] = stampX1-1
                    diffHDR['Y1'] = stampY1-1

                    # Combine into an ImageData object and save to file
                    diffImage = ImageIO.create(
                        data=diffData,
                        header=diffHDR,
                        save_to=diffimPath
                    )
                    diffStamps.append(diffImage)

        return diffStamps
    

class PlateSolve:
    """Utilities for plate solving all-sky images"""

    @staticmethod
    def findStars(
            image: ImageData,
            astDir: str | Path
        ) -> str | Path:
        """
        Function to detect sources in an image and save XY positions
        to an output file in same directory as the image

        Parameters:
        -----------
        image: ImageData object
            Object containing image data, header, and source file name
        astDir: str | Path
            Directory where astrometric data and plots are saved

        Returns:
        --------
        sourceFileXY: str or Path
            FITS table filename where XY positions are saved
        """

        # Get some image stats
        _,_,std = sigma_clipped_stats(
            image.data, sigma=3.0
        )

        # Limit 100 stars to a 1024x1024 pixel area
        pixArea = image.data.shape[0] * image.data.shape[1]
        starLimit = int(pixArea / 1024**2 * 100)

        # Find stars in image
        daoFinder = DAOStarFinder(
            threshold=4.0*std, 
            fwhm=3.0,
            peak_max=50000,
            n_brightest=starLimit
        )
        daoSources = daoFinder(image.data)

        # Save sources to file
        baseFileName = image.path.split('/')[-1].split('.')[0]
        sourceFileXY = f"{astDir}/{baseFileName}_xy.fits"
        sourceTable = Table(
            {
                'x':daoSources['x_centroid'],
                'y':daoSources['y_centroid']
            }
        )
        sourceTable.write(sourceFileXY, format='fits', overwrite=True)

        return sourceFileXY

    @staticmethod
    def solveWithANetOnline(
            xyFile: str | Path,
            xsize: int,
            ysize: int,
            useExisting: bool = False
        ) -> str | None:
        """
        Function that sends a list of XY pixel coordinates for
        detected objects, along with the image X and Y extentz,
        to the Astrometry.net online service to obtain the image
        plate solution as WCS header keyword values.

        Parameters:
        -----------
        xyFile: str
            FITS table filename containing source XY positions
        xsize: int
            Image width (pixels)
        ysize: int
            Image height (pixels)
        useExisting: bool
            Use existing astrometry.net solutions (default = False)

        Returns:
        --------
        wcsFile: str | None
            Path to downloaded wcs header file, or None if solving failed
        """

        # Define print status prefix
        funcName = 'PlateSolve.solveWithANetOnline'
        funcPrefix = f'{PREFIX}({pc.ORANGE}{funcName}{pc.END}) '
        
        # Get the working directory and base filename
        xyFile = str(xyFile)
        astDir = "/".join(xyFile.split("/")[0:-1])
        fileBase = xyFile.split("/")[-1].split(".")[0]

        # Define paths to output files
        wcsFile = f'{astDir}/{fileBase}_wcs.fits'
        calibFile = f'{astDir}/{fileBase}_calib.txt'
        corrFile = f'{astDir}/{fileBase}_corr.fits'

        # Use existing solution if desired
        if useExisting:
            if isfile(wcsFile) and isfile(calibFile) and isfile(corrFile):
                return wcsFile, calibFile, corrFile

        # Plate solve using Astrometry.net client (anet_client.py)
        cmd = [
            'python', '/home/zach/HET/mcd_allsky_streaks/src/anet_client.py', 
            '--apikey', fp.anetAPIKey,
            '--upload-xy', xyFile,
            '--parity', '2',
            '--image-width', f'{xsize}',
            '--image-height', f'{ysize}',
            '--scale-units', 'arcsecperpix',
            '--scale-est', '70.0',
            '--scale-err', '10.0', # percent
            '--calibrate', calibFile,
            '--wcs', wcsFile,
            '--corr', corrFile,
            '--solve-time', '120.0',
            '--crpix-center'
        ]
        try:
            print(f'{funcPrefix}Sending Astrometry.net command for {xyFile.split("/")[-1]}')
            response = subprocess.run(cmd, timeout=None)
            response.check_returncode()
        except:
            print(f'{funcPrefix}{pc.RED}ERROR{pc.END}: Return code {response.returncode} from Astrometry.net API')
            return None, None, None
        
        return wcsFile, calibFile, corrFile

    @staticmethod
    def updateFITSHeader(
            imageFile: str | Path,
            wcsFile: str | Path | None,
            calibFile: str | Path | None
        ) -> str | Path:
        """
        Function that updates a FITS image file's header with
        the WCS info contained in the provided WCS header file.

        Parameters:
        -----------
        imageFile: str | Path
            Path to FITS image file
        wcsFile: str | Path | None
            Path to FITS WCS file. If None, assumes plate solving failed.
        calibFile: str | Path | None
            Path to JSON calibration file. If None, assumes plate solving failed.

        Returns:
        --------
        imageFile: str | Path
            Return path to updated FITS image file, same as the input file.
        """

        # WCS Solution FITS header keys to save into image headers
        wcsKeys = [
            'WCSAXES', 'CTYPE1', 'CTYPE2','EQUINOX','LONPOLE','LATPOLE',
            'CRVAL1','CRVAL2','CRPIX1','CRPIX2','CUNIT1','CUNIT2',
            'CD1_1','CD1_2','CD2_1','CD2_2',
            'A_ORDER','A_0_0','A_0_1','A_0_2','A_1_0','A_1_1','A_2_0',
            'B_ORDER','B_0_0','B_0_1','B_0_2','B_1_0','B_1_1','B_2_0',
            'AP_ORDER','AP_0_0','AP_0_1','AP_0_2','AP_1_0','AP_1_1','AP_2_0',
            'BP_ORDER','BP_0_0','BP_0_1','BP_0_2','BP_1_0','BP_1_1','BP_2_0'
        ]

        # If wcsFile is not present, add keyword to indicate solution failed
        if (wcsFile is None) or (calibFile is None):
            with fits.open(imageFile, mode='update') as hdul:
                hdul[0].header['PLTSOLVD'] = (False, 'Astrometric solution solved')
                hdul.flush()
            return imageFile
        
        # Load the WCS FITS headers
        with fits.open(wcsFile) as hdul:
            wcsHDR = hdul[0].header

        # Create coordinate object using CRVAL values
        imgCoord = coord.SkyCoord(
            ra=wcsHDR['CRVAL1']*u.deg,
            dec=wcsHDR['CRVAL2']*u.deg,
            frame='icrs'
        )

        # Get pixel scale from the calibration file
        with open(calibFile) as js:
            calib = json.load(js)
        pixscale = calib['pixscale'] # [arcsec/pix] platescale

        # Update the image FITS header
        with fits.open(imageFile, uint=False, mode='update') as hdul:
            imgHDR = hdul[0].header
            imgHDR['PLTSOLVD'] = (True, 'Astrometric solution solved')
            for key in wcsKeys:
                if key not in list(wcsHDR.keys()):
                    continue
                imgHDR[key] = (wcsHDR[key], wcsHDR.comments[key])

            # Add RA and DEC values to the header
            imgHDR.set(
                'RA',
                imgCoord.ra.to_string(unit='hour',sep=':',precision=2),
                'Right Ascension at image center',
                before='WCSAXES'
            )
            imgHDR.set(
                'DEC',
                imgCoord.dec.to_string(unit='deg',sep=':',precision=2),
                'Declintation at image center',
                before='WCSAXES'
            )
            
            # Add pixel scale to header values
            imgHDR.set(
                'PIXSCALE', 
                pixscale, 
                '[deg/pixel] plate scale', 
                before='WCSAXES'
            )

            # Add history
            if 'HISTORY' not in imgHDR:
                imgHDR['HISTORY'] = 'WCS created using the Astrometry.net suite'
                imgHDR['HISTORY'] = wcsHDR['HISTORY'][1]
                imgHDR['HISTORY'] = wcsHDR['HISTORY'][2]

            # Flush changes to file
            hdul.flush()

        return imageFile
    
    @staticmethod
    def fullPlateSolveANet(
            image: ImageData,
            astDir: str | Path | None = None,
            useExistingSolve: bool = False,
            plotImage: bool = False
        ) -> ImageData:
        """
        A convenience function that executes multiple steps needed
        for plate solving an image using Astrometry.net online.

        1) Detect sources, output positions to FITS table file
        2) Submit source positions and image dimensions to Astrometry.net
        for plate solving, downloading the results when finished.
        3) Update the original image header with WCS header info.
        4) Load and return the updated image.

        Parameters:
        -----------
        image: ImageData
            Image to be plate solved.
        astDir: str | Path | None
            Directory where astrometric data and plots are saved.
            If None (default), uses directory of input image.
        useExistingSolve: bool
            Use existing astrometry.net solutions (default = False)
        plotImage: bool
            WHether to save a plot of the solved image (default = False)

        Returns:
        --------
        imageSolved: ImageData
            Same image provided as input, but with header updated to
            include the results of the plate solution. If plate solving
            succeeded, header will contain many new WCS keywords. If 
            plate solving failed, only the header value PLTSOLVD = F
            will be added to indicate the plate solving failed.
        """

        # Get image name
        imgName = image.path.split('/')[-1]

        # Set the astrometry directory
        if astDir is None:
            astDir = "/".join(image.path.split("/")[0:-1])
        else:
            # Remove a trailing "/" if rpresent
            astDir = astDir.rstrip("/")

        # Define print status prefix
        funcName = 'fullPlateSolveANet'
        funcPrefix = f'{PREFIX}({pc.ORANGE}{funcName}{pc.END}) '
        print(f"{funcPrefix}Starting plate solving for {imgName}")

        # Get image dimensions
        ny,nx = image.data.shape

        # Get source XY positions
        sourceFileXY = PlateSolve.findStars(image, astDir)

        # Plate solve using source XY positions
        wcsPath, calibPath, corrPath = PlateSolve.solveWithANetOnline(
            sourceFileXY, nx, ny, useExisting=useExistingSolve
        )
        astFiles = (wcsPath, calibPath, corrPath)

        # Update the saved FITS file
        _ = PlateSolve.updateFITSHeader(
            image.path, wcsPath, calibPath
        )

        # Load in the updated FITS image
        imageSolved = ImageIO.load(image.path)

        # Plot stamp image
        if plotImage:
            print(f"{funcPrefix}Generating figure for {imgName}")

            # Generate filename for the saved figure
            figFile = f'{astDir}/{imgName.split(".")[0]}.png'

            # Load source positions used for solving
            with fits.open(sourceFileXY) as hdul:
                sourceTable = hdul[1].data

            # Load in the corr file 
            corrTable = Table.read(corrPath)
            corrTable = corrTable.to_pandas()

            # Get metadata from image file name
            ringnum = int(imgName.split("_")[1].strip("r"))
            xyshift = imgName.split("_")[2]
            if xyshift[0] == 'p':
                xshift = int(imgName.split("_")[2][1:3])
            else:
                xshift = -int(imgName.split("_")[2][1:3])
            if xyshift[3] == 'p':
                yshift = int(imgName.split("_")[2][4:6])
            else:
                yshift = -int(imgName.split("_")[2][4:6])

            # Define image scaling object
            piv = PercentileInterval(95.)

            # Generate WCS object if PLTSOLVD = True
            plateSolved = imageSolved.header['PLTSOLVD']
            if plateSolved:
                wcs = WCS(imageSolved.header)
                _,ax = plt.subplots(
                    figsize=(10,10),
                    subplot_kw=dict(projection=wcs)
                )
            else:
                _,ax = plt.subplots(
                    figsize=(10,10)
                )
            
            # Plot the image
            vmin,vmax = piv.get_limits(imageSolved.data)
            ax.imshow(imageSolved.data,vmin=vmin,vmax=vmax,cmap='Greys_r')

            # Plot detected sources from the corr file
            ax.scatter(
                corrTable.field_x,
                corrTable.field_y,
                marker='o', fc='None', ec='c', s=125, lw=2,
                label='Measured Position'
            )
            ax.scatter(
                corrTable.index_x,
                corrTable.index_y,
                marker='o', fc='None', ec='m', s=90, lw=1.5,
                label='Expected Position'
            )

            # Add legend
            ax.legend(
                loc='lower right',
                fontsize=12,
                handletextpad=0.1
            )

            # Add grid for plate solved images only
            if plateSolved:
                ax.grid(ls='-',color='indianred',lw=1.5)

            # Add title
            pltTitle = (
                f"{image.path.split('/')[-1]} "
                f"(PLTSOLVD = {plateSolved})\n"
                f"{nx}x{ny} Stamp for Ring {ringnum}, "
                f"X-shift {xshift:+d}, "
                f"Y-shift {yshift:+d}"
            )
            ax.set_title(pltTitle,fontsize=18)

            # Change axis labels
            if 'ra' in ax.get_xlabel():
                ax.set_xlabel('Right Ascension', fontsize=14)
                ax.set_ylabel('Declination', fontsize=14)
            elif 'ra' in ax.get_ylabel():
                ax.set_xlabel('Declination', fontsize=14)
                ax.set_ylabel('Right Ascension', fontsize=14)
            else:
                ax.set_xlabel('X (pixels)', fontsize=14)
                ax.set_ylabel('Y (pixels)', fontsize=14)

            # Save figure
            plt.savefig(figFile, dpi=200, bbox_inches='tight')
            plt.close()

        return imageSolved, astFiles
    
    @staticmethod
    def validateWCS(
            image: ImageData,
            corrFile: str | Path
        ):
        """
        Function to visualize and validate the fisheye WCS solution

        Parameters:
        -----------
        image: ImageData
        catalogFile: str | Path
        """

        # Get approximate image size in angular units
        hdr = image.header
        ydim,xdim = image.data.shape
        pixScale = hdr['PIXSCALE']
        diagonalSize = pixScale * np.sqrt(xdim**2 + ydim**2) / 3600

        # Load the corr file
        corrTable = Table.read(corrFile)
        corrTable = corrTable.to_pandas()

        _,ax = plt.subplots(
            figsize=(10,10)
        )

        ax.scatter(
            corrTable.field_x - corrTable.index_x,
            corrTable.field_y - corrTable.index_y,
            marker='o', s=20, c='k'
        )
        ax.axhline(0.0, ls='--', c='C7',zorder=-1)
        ax.axvline(0.0, ls='--', c='C7',zorder=-1)


        ax.set_xlim(-4,4)
        ax.set_ylim(ax.get_xlim())

        plt.show()
        plt.close()




class ImagePositioning:
    """Utilities for calibrating and manipulating image positioning"""

    @staticmethod
    def findFisheyeCenter(
            image: ImageData,
            binFactor: int = 1,
            bkgSigma: float = 5.0
        ):
        """
        Function that automates the detection of the optical center
        of the fisheye image and the distance from center to edge of 
        the field of view.

        Parameters:
        -----------
        image: ImageData
            Image to be analyzed
        binFactor: int
            Amount of pixel binning to use (Default = 1)
        bkgSigma : float
            How many sigmas above background median to use for sky threshold.


        Returns:
        --------
        xcen: float
            X pixel coordinate of optical center
        ycen: float
            Y pixel coordinate of optical center
        fisheyeRadius: float
            Radius of field of view in pixels
        fisheyeMask: array
            The pixel mask used to calculate optical center
        """

        # Get raw image dimensions
        ydim,xdim = image.data.shape

        # Bin and smooth the image
        imgBinned = cv2.resize(
            image.data, 
            (
                xdim // binFactor, 
                ydim // binFactor
            ),
            interpolation=cv2.INTER_AREA
        )

        # Setup the index arrays
        ydim,xdim = imgBinned.shape
        X,Y = np.meshgrid(
            np.arange(xdim,dtype=int),
            np.arange(ydim,dtype=int),
        )

        # Get threshold for sky pixels versus pixels outside the lens FOV
        boxSize = int(1000 // binFactor)
        cornerPixels = imgBinned[
            ((X < boxSize) & (Y < boxSize)) |
            ((X < boxSize) & (Y > int(ydim-boxSize))) |
            ((X > int(xdim-boxSize)) & (Y < boxSize)) |
            ((X > int(xdim-boxSize)) & (Y > int(ydim-boxSize)))
        ]
        _,darkMedian,darkStdev = sigma_clipped_stats(cornerPixels)
        sky_thresh = darkMedian + bkgSigma*darkStdev

        # Mask pixels outside the fisheye field of view
        startingMask = imgBinned > sky_thresh
        labeledMask, numFeatures = ndi.label(startingMask)
        if numFeatures == 0:
            raise RuntimeError("Could not find the fisheye disc")
        
        # Fill in small holes between un-masked pixels for the largest feature
        featureSizes = ndi.sum(
            startingMask, 
            labeledMask, 
            range(1, numFeatures + 1)
        )
        fisheyeMask = ndi.binary_fill_holes(
            labeledMask == 1 + np.argmax(featureSizes)
        )

        # Calculate XY coordinates of the optical center and field-of-view radius
        yIdx, xIdx = np.nonzero(fisheyeMask)
        xcen, ycen = (
            xIdx.mean()*binFactor, 
            yIdx.mean()*binFactor
        )
        fisheyeRadius = np.sqrt(fisheyeMask.sum() / np.pi) * binFactor

        return xcen, ycen, fisheyeRadius, fisheyeMask.astype(int)
    
    @staticmethod
    def getZenithPosition(
            image: ImageData
        ):
        """
        A function to retrieve the XY pixel position of Zenith within
        the fisheye field of view.

        Parameters:
        -----------
        image: ImageData
            The plate-solved image to use for finding Zenith

        Returns:
        --------
        (xZenith,yZenith): tuple(float,float)
            The global XY pixel position of Zenith in the fisheye image
        """

        # Get the image header
        hdr = image.header

        # Set the observing site
        siteLon = hdr['HIERARCH ESO TEL GEOLON']
        siteLat = hdr['HIERARCH ESO TEL GEOLAT']
        siteElev = hdr['HIERARCH ESO TEL GEOELEV']
        obsSite = coord.EarthLocation(
            lon=siteLon*u.deg,
            lat=siteLat*u.deg,
            height=siteElev*u.m
        )

        # Set the observing time
        obsTime = Time(
            hdr['MJD-OBS'],
            format='mjd',
            scale='utc'
        )

        # Define Alt-Az coordinate object at zenith
        zenithTopoCoord = coord.SkyCoord(
            az=0.0*u.deg,
            alt=90.0*u.deg,
            obstime=obsTime,
            location=obsSite,
            frame='altaz'
        )

        # Transform to ICRS reference frame
        zenithICRSCoord = zenithTopoCoord.transform_to(coord.ICRS())
        raZenith = zenithICRSCoord.ra.deg
        decZenith = zenithICRSCoord.dec.deg

        # Transform to image pixel coordinates
        imgWCS = wcs.WCS(hdr)
        xyZenith = imgWCS.all_world2pix(
            [[raZenith,decZenith]], 0
        )
        xZenith = xyZenith[0][0] + hdr['STAMPX0']
        yZenith = xyZenith[0][1] + hdr['STAMPY0']

        return (xZenith,yZenith)

