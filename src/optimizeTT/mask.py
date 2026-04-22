import logging
import numpy as np

from typing import Callable
from math import ceil, floor

from formats import GeneData

class MaskError(Exception): pass

def mask_by_var(cov:np.ndarray,threshold:float) -> np.ndarray:
	# Normalize using mean and standard deviation
	normalized = (cov - np.mean(cov)) / np.std(cov)

	# Find the indices of values outside threshold
	return np.where(normalized < threshold)[0]

def mask_by_std(cov:np.ndarray,threshold:float) -> np.ndarray:
	# Normalize using mean and standard deviation
	normalized = np.abs((cov - np.mean(cov)) / np.std(cov))

	# Find the indices of values outside threshold
	return np.where(normalized > threshold)[0]

def interval_mask_by_func(cov:np.ndarray,threshold:float,critpoints:list[int],func:Callable[[np.ndarray,float],np.ndarray]) -> np.ndarray:
	return np.concatenate([func(cov[start:stop],threshold)+start for start,stop in zip(critpoints[:-1],critpoints[1:])])

def window_mask_by_func(cov:np.ndarray,threshold:float,window:int|float,critpoints:list[int],func:Callable[[np.ndarray,float],np.ndarray]) -> np.ndarray:
	# Find new breakpoints
	breakpoints = []
	for start,stop in zip(critpoints[:-1],critpoints[1:]):
		delta = stop - start
		n_window = ceil(delta / window)
		step = floor(delta / n_window)
		breakpoints.extend([i for i in range(start,stop,step)])

	return interval_mask_by_func(cov,threshold,breakpoints,func)

def getMask(algorithm:str,gene:GeneData) -> np.ndarray:
	logger = logging.getLogger()
	# Allocate array for mask
	if isinstance(gene.tt,(list,tuple)):
		mask = np.ones(len(gene.tt[0]),dtype=bool)
	else: mask = np.ones(len(gene.tt),dtype=bool)

	# Skip empty masks
	if (algorithm == None) or (algorithm == 'None') or (algorithm == 'none') or (algorithm == ''):
		return mask
	logger.warning('MASKING IS AN EXPERIMENTAL FEATURE')

	# Parse algorithm string
	# {source}_{method}_{threshold}
	try:
		x = algorithm.split('_')
		source = x[0]
		method = x[1]
		threshold = float(x[2])
	except IndexError:
		raise MaskError('invalid mask string')
	except ValueError:
		raise MaskError('invalid mask threshold')
	
	# Get source of mask
	if source == 'mask' or source == 'Mask': cov = gene.mask
	elif source == 'tt' or source == 'TT': 
		if isinstance(gene.tt,(list,tuple)): cov = gene.tt[0]
		else: cov = gene.tt
	elif source == 'pro' or source == 'PRO': cov = gene.pro
	else: raise MaskError('invalid mask source')

	# Find critpoints
	if type(gene.introns) == dict:
		critpoints = list(set([i[0] for i in gene.introns.keys()]+[i[1] for i in gene.introns.keys()]+[i for i in gene.cps]+[len(gene.tt)]))
	elif isinstance(gene.introns,(list,tuple)):
		critpoints = list(set([i[0] for x in gene.introns for i in x.keys()]+[i[1] for x in gene.introns for i in x.keys()]+[i for i in gene.cps]+[len(gene.tt[0])]))
	else: raise MaskError('invalid intron type')
	critpoints.sort()
	
	# Get method for mask
	if method == 'std' or method == 'stdev':
		idx = interval_mask_by_func(cov,threshold,critpoints,mask_by_std)
	elif method == 'var' or method == 'variance':
		idx = interval_mask_by_func(cov,threshold,critpoints,mask_by_var)
	elif method == 'count' or method == 'counts':
		idx = np.where(cov < threshold)[0]
	elif method[:3] == 'std':
		if method[-1] == 'k' or method[-1] == 'K':
			try: window = float(method[3:-1])*1000
			except ValueError: raise MaskError('invalid mask method')
		else:
			try: window = float(method[3:-1])
			except ValueError: raise MaskError('invalid mask method')
		idx = window_mask_by_func(cov,threshold,window,critpoints,mask_by_std)
	elif method[:3] == 'var':
		if method[-1] == 'k' or method[-1] == 'K':
			try: window = float(method[3:-1])*1000
			except ValueError: raise MaskError('invalid mask method')
		else:
			try: window = float(method[3:-1])
			except ValueError: raise MaskError('invalid mask method')
		idx = window_mask_by_func(cov,threshold,window,critpoints,mask_by_var)
	elif method[:5] == 'stdev':
		if method[-1] == 'k' or method[-1] == 'K':
			try: window = float(method[5:-1])*1000
			except ValueError: raise MaskError('invalid mask method')
		else:
			try: window = float(method[5:-1])
			except ValueError: raise MaskError('invalid mask method')
		idx = window_mask_by_func(cov,threshold,window,critpoints,mask_by_std)
	elif method[:8] == 'variance':
		if method[-1] == 'k' or method[-1] == 'K':
			try: window = float(method[8:-1])*1000
			except ValueError: raise MaskError('invalid mask method')
		else:
			try: window = float(method[8:-1])
			except ValueError: raise MaskError('invalid mask method')
		idx = window_mask_by_func(cov,threshold,window,critpoints,mask_by_var)
	else: raise MaskError('invalid mask method')

	# Update mask
	mask[idx] = False

	return mask