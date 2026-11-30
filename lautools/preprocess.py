#!/usr/bin/env python
"""
PREPROCESS.py – Core preprocessing utilities for tomography datasets

Author: Vojtech Kulvait
Year: 2026
License: GNU GPL v3
"""

import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import median_filter, convolve, uniform_filter
import logging


# Create a logger specific to this module
log = logging.getLogger(__name__)
log.setLevel(logging.INFO) # Set the logging level to INFO
# Create a console handler and set its level to INFO
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
# Create a formatter and set it for the handler
formatter = logging.Formatter('%(asctime)s - %(name)s:%(lineno)d - %(levelname)s : %(message)s', datefmt='%d.%m.%Y %H:%M:%S')
ch.setFormatter(formatter)
# Add the handler to the logger
log.addHandler(ch)
log.propagate = False # Prevent log messages from being propagated to the root logger


#	Parameters
#	----------
#	mask : np.ndarray (bool)
#		Binary mask where True indicates detected outliers.
#	max_size : int
#		Maximum allowed size (in pixels) of connected components to keep.
#
#	Returns
#	-------
#	np.ndarray (bool)
#		Mask with only small connected components retained.
def delete_large_components(mask: np.ndarray, max_size: int) -> np.ndarray:
	"""Remove connected components larger than `max_size` pixels."""
	if mask.dtype != bool:
		mask = mask.astype(bool)
	labels, num = ndi.label(mask)
	if num == 0:
		return mask  # already boolean
	# Compute size of each labeled component (labels start at 1)
	sizes = ndi.sum(mask, labels, index=np.arange(1, num + 1)) 
	# Identify labels to keep (small enough components)
	keep_labels = np.where(sizes <= max_size)[0] + 1 
	# Build filtered mask
	filtered_mask = np.isin(labels, keep_labels)
	return filtered_mask


#    Parameters
#    ----------
#    frame : np.ndarray
#        2D image array.
#    iterations : int
#        Number of iterations to apply the filter.
#    filter_size : int
#        Size of the median or Zinger kernel.
#    correct_threshold_abs_sigma : float | None
#        Number of standard deviations (robust: 1.4826 * MAD) of the difference to the filtered frame.
#        Without any threshold given, 3.0.
#    correct_threshold_abs : float | None
#        Absolute value threshold of the difference.
#    correct_threshold_rel_sigma : float | None
#        Number of standard deviations (robust) for relative thresholding.
#    correct_threshold_rel : float | None
#        Relative threshold.
#    correct_threshold_local_sigma : float | None
#        Number of standard deviations (robust) of the difference relative to its local scale, see
#        local_scale.
#    correct_threshold_local : float | None
#        Threshold of the difference relative to its local scale (its value depends on local_scale:
#        the mean of |difference| is larger than its median).
#    local_scale : str
#        Local scale of the difference for the local thresholds, all of |difference|:
#        "mean"   mean in a window of 2 * filter_size - 1 pixels, |difference| clipped at 5 robust
#                 standard deviations of the frame first, so that a hot pixel does not raise its own
#                 scale (fast, default)
#        "median" median in a window of 2 * filter_size - 1 pixels (slow: ~20 s for 5120 x 3840)
#        "block"  median of each tile of block_size x block_size pixels, one value per tile (fast)
#    block_size : int
#        Tile size of local_scale "block".
#    zinger_algorithm : bool
#        Use Zinger-style directional filter instead of median.
#    filter_large_components : bool
#        Remove large connected components from mask after filtering.
#    large_component_minpixcount : int
#        Maximum pixel count of components to keep.
#    epsilon : float
#        Small constant to avoid division by zero in relative threshold.
#    leave_dark_pixels : bool
#        Correct only pixels brighter than the filtered frame (hot pixels, zingers) and leave darker
#        ones, e.g. dark texture; by default both (darker ones may be defective pixel readings).
#    keep_dtype : bool
#        Return the cleaned frame in the dtype of frame (integers rounded to nearest and clipped to
#        the range of the dtype; smaller storage) instead of float32; computed in float32 either way.
#
#    Returns
#    -------
#    cleaned_frame : np.ndarray
#        Filtered frame with hot pixels corrected, float32 (dtype of frame with keep_dtype).
#    mask : np.ndarray (bool)
#        Boolean mask of corrected pixels.
#    corrected_pixel_count : int
#        Total number of corrected pixels in the frame.
def remove_hot_pixels(frame, iterations, filter_size, correct_threshold_abs_sigma=None, correct_threshold_abs=None, correct_threshold_rel_sigma=None, correct_threshold_rel=None, correct_threshold_local=None, correct_threshold_local_sigma=None, zinger_algorithm=False, filter_large_components=False, large_component_minpixcount=10, epsilon=1e-6, leave_dark_pixels=False, keep_dtype=False, local_scale="mean", block_size=16):
	"""Detect and correct hot pixels in a 2D image frame using median or Zinger filtering."""
	if local_scale not in ("mean", "median", "block"):
		raise ValueError(f"local_scale must be mean, median or block, not {local_scale!r}")
	if all(t is None for t in (correct_threshold_abs_sigma, correct_threshold_abs, correct_threshold_rel_sigma,
							   correct_threshold_rel, correct_threshold_local, correct_threshold_local_sigma)):
		correct_threshold_abs_sigma = 3.0
	xi = frame.astype(np.float32)
	# Smallest scale of a difference: one count for integer data (a local median of |difference| is 0
	# in flat or clipped areas, dividing by epsilon would make any count an outlier)
	scale_floor = 1.0 if np.issubdtype(frame.dtype, np.integer) else epsilon
	if zinger_algorithm:
		# Zinger algorithm described in https://opg.optica.org/oe/fulltext.cfm?uri=oe-29-12-17849
		if filter_size % 2 == 0:
			log.warning("Zinger algorithm expects odd filter size, but got %d. Effective filter size will be %d."%(filter_size, filter_size+1))
			filter_size += 1
		kernel = np.zeros((filter_size, filter_size), dtype=np.float32)
		size = filter_size // 2
		offsets = [
			(-size, -size), (-size, 0), (-size, size),
			(0, -size),					(0, size),
			(size, -size),	(size, 0), (size, size),
		]
		for di, dj in offsets:
			kernel[size + di, size + dj] = 1.0
		kernel /= kernel.sum()
	mask_corrupted_pixel = np.zeros_like(xi, dtype=bool)
	for _ in range(iterations):
		if zinger_algorithm:
			frame_filtered = convolve(xi, kernel, mode="reflect")
		else:
			frame_filtered = median_filter(xi, size=filter_size, mode="reflect")
		frame_dif = xi - frame_filtered
		# Deviation tested against the thresholds: both directions, brighter pixels only with leave_dark_pixels
		frame_dev = np.maximum(frame_dif, 0) if leave_dark_pixels else np.abs(frame_dif)
		flt = np.zeros_like(xi, dtype=bool)
		if correct_threshold_abs_sigma is not None:
			# Robust standard deviation (MAD): the outliers do not inflate it
			frame_dif_sigma = max(np.median(np.abs(frame_dif)) * 1.4826, scale_floor)
			flt |= frame_dev > correct_threshold_abs_sigma * frame_dif_sigma
		if correct_threshold_abs is not None:
			flt |= frame_dev > correct_threshold_abs
		if correct_threshold_rel_sigma is not None or correct_threshold_rel is not None:
			frame_dev_rel = frame_dev / (np.abs(frame_filtered) + epsilon) # Increase detection sensitivity for low-intensity pixels
			if correct_threshold_rel_sigma is not None:
				frame_dif_rel_mad = np.median(np.abs(frame_dif) / (np.abs(frame_filtered) + epsilon)) * 1.4826 # MAD, division by small values makes the std unstable
				flt |= frame_dev_rel > correct_threshold_rel_sigma * frame_dif_rel_mad
			if correct_threshold_rel is not None:
				flt |= frame_dev_rel > correct_threshold_rel
		if correct_threshold_local_sigma is not None or correct_threshold_local is not None:
			# Local scale of |difference| (see local_scale), at least scale_floor
			frame_dif_abs = np.abs(frame_dif)
			if local_scale == "mean":
				clip = 5.0 * max(np.median(frame_dif_abs) * 1.4826, scale_floor)
				frame_dif_med = uniform_filter(np.minimum(frame_dif_abs, clip), size=2 * filter_size - 1, mode="reflect")
			elif local_scale == "median":
				frame_dif_med = median_filter(frame_dif_abs, size=2 * filter_size - 1, mode="reflect")
			else:
				# median of each block_size x block_size tile (edge tiles completed by reflection), one value per tile
				h, w = frame_dif_abs.shape
				padded = np.pad(frame_dif_abs, ((0, -h % block_size), (0, -w % block_size)), mode="reflect")
				tiles = padded.reshape(padded.shape[0] // block_size, block_size, padded.shape[1] // block_size, block_size)
				tile_median = np.median(tiles.transpose(0, 2, 1, 3).reshape(tiles.shape[0], tiles.shape[2], -1), axis=2)
				frame_dif_med = np.repeat(np.repeat(tile_median, block_size, axis=0), block_size, axis=1)[:h, :w]
			varying = frame_dif_med > scale_floor  # not flat: the local scale is measured
			frame_dif_med = np.maximum(frame_dif_med, scale_floor)
			frame_dev_local = frame_dev / frame_dif_med # Local relative difference to adapt to local variations in the image
			if correct_threshold_local_sigma is not None:
				# MAD of the normalised difference where the image varies (flat areas, normalised 0,
				# would pull it to 0 and flag all texture); about 1 by construction
				frame_dif_local_mad = np.median(np.abs(frame_dif[varying]) / frame_dif_med[varying]) * 1.4826 if varying.any() else 1.0
				flt |= frame_dev_local > correct_threshold_local_sigma * max(frame_dif_local_mad, epsilon)
			if correct_threshold_local is not None:
				flt |= frame_dev_local > correct_threshold_local
		xi[flt] = frame_filtered[flt]
		mask_corrupted_pixel |= flt
	if filter_large_components:
		mask_corrupted_pixel = delete_large_components(mask_corrupted_pixel, large_component_minpixcount)
		xi[mask_corrupted_pixel == False] = frame[mask_corrupted_pixel == False]
	corrected_pixel_count = int(mask_corrupted_pixel.sum())
	if keep_dtype and xi.dtype != frame.dtype:
		if np.issubdtype(frame.dtype, np.integer):  # round to nearest, astype would truncate
			info = np.iinfo(frame.dtype)
			xi = np.clip(np.rint(xi), info.min, info.max)
		xi = xi.astype(frame.dtype)
	return xi, mask_corrupted_pixel, corrected_pixel_count
