import sys
import pickle
import logging
import numpy as np

from pathlib import Path
from copy import deepcopy
from typing import Callable
from functools import partial
from importlib import import_module
from collections import defaultdict

from formats import OptimizerSolution, GeneData

from .mask import getMask
from .compiled import tau, likelihood_fixed_component
from .optimize import Junction, Interval, getZeroChecker, all_scores

def get_bounds(n_introns:int,n_cps:np.ndarray) -> np.ndarray:
	# Assign bounds for coverage, splicing, cleavage, and elongation rate
	g_bounds = [(10**-5, 10**3)]
	v_bounds = [(10**-5,10**3) for _ in range(n_introns+n_cps)]
	p_bounds = [(10,15000)]

	return np.array(g_bounds+v_bounds+p_bounds)

def overlap(intervals:list[tuple[int,int,int]]) -> dict[tuple[int,int],list[tuple[int,int,int]]]:
	localInt = deepcopy(intervals)
	localInt.sort(key = lambda x: (x[0],-1*x[1]))
	segments = dict()
	while len(localInt) > 0:
		check = True
		bound = [localInt[0][0],localInt[0][1]]
		temp = [localInt.pop(0)]
		while check:
			check = False
			for i in localInt[:]:
				if bound[0] <= i[0] <= bound[1]:
					if i[1] > bound[1]:
						bound[1] = i[1]
					temp.append(i)
					localInt.remove(i)
					check = True
				elif bound[0] <= i[1] <= bound[1]:
					if i[0] < bound[0]:
						bound[0] = i[0]
					temp.append(i)
					localInt.remove(i)
					check = True
			temp.sort(key=lambda x: (x[1],x[0]))
		segments[(bound[0],bound[1])] = temp
	return segments

def get_event_code(introns:list[tuple[int,int,int]],cps:list[tuple[int,int]]) -> str:
	# Find critical points
	five = list(set([i[0] for i in introns]))
	five.sort()
	three = list(set([i[1] for i in introns]))
	three.sort()
	cleave = list(set([i[0] for i in cps]))
	cleave.sort()
	temp = []
	for i,j in enumerate(five): temp.append((j,'F',i))
	for i,j in enumerate(three): temp.append((j,'T',i))
	for i,j in enumerate(cleave): temp.append((j,'C',i))
	temp.sort()

	# Add junctions to eventCode
	junction = []
	for i in introns:
		x = [-1,-1]
		for j in temp: #critPoint is still sorted list
			if i[0] == j[0] and j[1] == 'F': x[0] = j[2]# critpoint is intron start
			elif i[1] == j[0] and j[1] == 'T': x[1] = j[2]# critpoint is intron end
		if x[0] < 0 or x[1] < 0: raise TypeError('Invalid Intron')
		junction.append(x)
	junction.sort(key=lambda x: (x[1],x[0]))

	# Put together and return code
	return ''.join([f"{i[1]}{i[2]}" for i in temp]) + ''.join([f"J{j[0]}_{j[1]}" for j in junction])

def find_events(gene:GeneData) -> tuple[list[str],list[str]]:
	# Get introns
	if isinstance(gene.introns,(list,tuple)):
		gene_introns = defaultdict(lambda: ([], []))
		for x in gene.introns:
			for i, (a,b) in x.items():
				gene_introns[i][0].append(a)
				gene_introns[i][1].append(b)
		gene_introns = dict(gene_introns)
		for i, (a,b) in gene_introns.items():
			gene_introns[i] = (np.concatenate(a),np.concatenate(b))
	else: gene_introns = gene.introns

	# Get locations of all critical points (tss, junctions, and cps)
	critpoints = list(set([0]+[j for i in gene_introns.keys() for j in i]+list(gene.cps)))
	critpoints.sort()

	# Assign parameter for each intron and cps
	introns_v = [(i[0],i[1],j) for j,i in enumerate(gene_introns.keys())]
	cps_v = [(c,j+len(introns_v)) for j,c in enumerate(gene.cps)]

	# Determine event intervals
	intervals = overlap(introns_v)

	# Get introns included in base event (i.e. those that conflict with cleavage)
	basic:list[tuple[int,int,int]] = []
	for i,k in intervals.items():
		if any([i[0] <= c <= i[1] for c in gene.cps]):
			basic.extend(k)
	
	required_events = list(set([get_event_code(x+basic,cps_v) for x in intervals.values()] + [get_event_code(basic,cps_v)]))

	# Determine which events are optional
	optional_events = []
	for intron,(pos,_) in gene_introns.items():
		for p in pos:
			local_introns = [i for i in basic]
			for i,j in intervals.items():
				if i[0] >= intron[1] and i[1] >= p:
					local_introns.extend(j)
			local_introns = list(set(local_introns))
			optional_events.append(get_event_code(local_introns,cps_v))
	optional_events = [i for i in set(optional_events) if i not in required_events]

	return required_events, optional_events

def assign_lambdas(gene:GeneData) -> tuple[dict[tuple[int,int],list[tuple[int,int,int]]],list[tuple[int,int,int]],list[tuple[int,int]]]:
	# Assign lambdas
	if isinstance(gene.introns,(list,tuple)):
		introns = list(set([i for x in gene.introns for i in x.keys()]))
	else: introns = [i for i in gene.introns.keys()]
	introns.sort(key=lambda x: (x[1],x[0]))
	introns = [(i[0],i[1],j) for j,i in enumerate(introns)]
	cleave = [(c,i + len(introns)) for i,c in enumerate(gene.cps)]
	# Find group introns by interval
	grouped_introns = overlap(introns)

	# Find introns in base event (i.e. those that conflict with cps)
	basic = []
	remove_intervals = []
	basic = []
	for i,k in grouped_introns.items():
		if any([i[0] <= c <= i[1] for c in gene.cps]):
			basic.extend(k)
			remove_intervals.append(i)
	for i in remove_intervals: del grouped_introns[i]

	return grouped_introns,basic,cleave

def initialize_intervals(start:np.ndarray,stop:np.ndarray,subgroup:list[tuple[int,int,int]],basic:list[tuple[int,int,int]],cleave:list[tuple[int,int]]) -> tuple[Interval,tuple[Callable[[np.ndarray], bool],np.ndarray]]:
	local_introns = subgroup + basic	

	# Get local v index
	local_v = np.sort([i[2] for i in local_introns] + [i[1] for i in cleave]) + 1

	# Get local crticical point index
	local_c = np.sort(list(set([0] + [i[0] for i in local_introns] + [i[1] for i in local_introns] + [i[0] for i in cleave])))
	
	# Get event code
	event_code = get_event_code(local_introns,cleave)

	# Load functions
	mod = import_module(event_code)
	f_z:Callable[[np.ndarray],bool] = mod.zeroCheck
	f_vi:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
	f_dr:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
	f_cov:Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] = mod.coverage
	
	return Interval(start,stop,local_c,local_v,f_dr,f_vi,f_cov,1.0,event_code), (f_z,local_v)

def initialize_junctions(intron:tuple[int,int],position:np.ndarray,status:np.ndarray,grouped_introns:dict[tuple[int,int],list[tuple[int,int,int]]],basic:list[tuple[int,int,int]],cleave:list[tuple[int,int]]) -> tuple[list[Junction],list[tuple[Callable[[np.ndarray], bool],np.ndarray]]]:
	# Sort groups by position
	groups =  [i for i in grouped_introns.keys()]
	groups.sort()
	next_window = [groups[i+1][0] for i in range(len(groups[:-1]))]+[float('inf')]

	# Sort positions
	sort_idx = np.argsort(position)
	pos_sorted = position[sort_idx]
	status_sorted = status[sort_idx]

	local_introns = [i for i in basic] # Add basic introns
	unassigned_positions = np.ones(len(pos_sorted),dtype=bool)
	junction_list = [] 
	zerocheck_list = []
	for i in range(len(groups)):
		if intron[0] > groups[i][1]: continue # intron starts after group

		# Add intervening introns to list of local introns
		local_introns.extend(grouped_introns[groups[i]])

		# Remove duplicates
		local_introns = list(set(local_introns))
		
		# Sort by intron number
		local_introns.sort(key = lambda x : x[2])

		# Determine which positions need this group (i.e. all positions until the next group starts that are not yet assigned).
		idx = np.where(np.logical_and(pos_sorted < next_window[i], unassigned_positions))[0]

		# If no positions, skip
		if len(idx) == 0: continue

		# Find event code
		event_code = get_event_code(local_introns,cleave)

		# Determine which junction should be used
		for j,x in enumerate(local_introns):
			if intron == (x[0],x[1]):
				jct_str = 'J' + event_code.split('J')[1:][j]
				break

		# Load event module
		try: mod = import_module(event_code)
		except ModuleNotFoundError: break

		# Get functions from module
		f_z:Callable[[np.ndarray],bool] = mod.zeroCheck
		f_vi:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
		f_dr:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
		f_jct:Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] = getattr(mod,jct_str)

		# Get local v index
		local_v = np.sort([j[2] for j in local_introns] + [j[1] for j in cleave]) + 1

		# Get local crticical point index
		local_c = np.sort([0] + [j[0] for j in local_introns] + [j[1] for j in local_introns] + [j[0] for j in cleave])
		
		# Add junction to junction list
		junction_list.append(Junction(pos_sorted[idx],status_sorted[idx],intron[0],intron[1],local_c,local_v,f_dr,f_vi,f_jct,1.0,event_code))

		# Get new zerochecker
		zerocheck_list.append((f_z,local_v))

		# Update unassiged_positions
		unassigned_positions[idx] = False

	return junction_list, zerocheck_list

def initialize_gene(function_dir:Path,gene:GeneData,weight:str=None) -> tuple[tuple[Interval,...],tuple[tuple[Junction,...],...],list[tuple[Callable[[np.ndarray], bool],np.ndarray]],np.ndarray]:
	# Add function to path
	sys.path.append(str(function_dir.resolve()))

	grouped_introns, basic, cleave = assign_lambdas(gene)

	# Find all intervals 
	positions = [0]
	for i in grouped_introns.keys():
		positions.extend([i[0],i[1]])
	positions = list(set(positions))
	positions.sort()
	positions.append(len(gene.pro))

	basic_start = []
	basic_stop = []
	zero_checkers = []
	intervals:list[Interval] = []
	for start,stop in zip(positions[:-1],positions[1:]):
		# Check if positions are in the interval
		if (start,stop) not in grouped_introns.keys():
			basic_start.append(start)
			basic_stop.append(stop)
			continue
		i,z = initialize_intervals(np.array([start]),np.array([stop]),grouped_introns[(start,stop)],basic,cleave)
		intervals.append(i)
		zero_checkers.append(z)
	
	# Get intervals for basic intervals
	i,z = initialize_intervals(np.array(basic_start),np.array(basic_stop),basic,[],cleave)
	intervals.append(i)
	zero_checkers.append(z)
#	if weight == 'jct' or weight == 'intron_length':
#		for i in intervals: i.weight = 0.0

	# Get junctions
	if isinstance(gene.introns,(list,tuple)):
		junctions:list[tuple[Junction,...]] = []
		for x in gene.introns:
			local_jct:list[Junction] = []
			for i,(pos,status) in x.items():
				jct,z = initialize_junctions(i,pos,status,grouped_introns,basic,cleave)
				zero_checkers.extend(z)
				local_jct.extend(jct)
			junctions.append(tuple(local_jct))
	else:
		junctions:list[Junction] = []
		for i,(pos,status) in gene.introns.items():
			jct,z = initialize_junctions(i,pos,status,grouped_introns,basic,cleave)
			zero_checkers.extend(z)
			junctions.extend(jct)
		junctions = [tuple(junctions)]
	"""
	# Calculate weights
	if weight == 'cov':
		for j in junctions: j.weight = 0.0
	elif weight == 'jct':
		for j in junctions: j.weight = 1000.0
	elif weight == 'intron_length':
		for j in junctions: j.weight = 10**6 / (j.stop - j.start)
	elif weight == 'even':
		for j in junctions: j.weight = len(gene.pro) / len(junctions)
	elif isinstance(weight,(list,tuple)):
		# Determine maximum RSS for coverage
		cov_max = np.sum([np.sum((gene.tt[start:stop] - np.average(gene.tt[start:stop]))**2) for i in intervals for start,stop in zip(i.start,i.stop)])

		# Determine maximum RSS for junctions
		jct_max = np.sum([len(j.final) for j in junctions])

		# Set weights based on maximum RSS
		for i in intervals: i.weight = weight[0]/cov_max
		for j in junctions: j.weight = weight[1]/jct_max
	"""

	return tuple(intervals),tuple(junctions),zero_checkers,np.array(cleave)

def initialize(gene_path:Path,config:dict) -> tuple[OptimizerSolution,np.ndarray,Callable[[np.ndarray],bool],Callable[[np.ndarray],list[float]],float]:
	### Read gene data to initialize optimizer
	logger = logging.getLogger()

	with open(gene_path,'rb') as fb:
		gene:GeneData = pickle.load(fb)
	logger.debug('loaded gene')

	# Get parameter bounds
	multiTT = isinstance(gene.introns,(list,tuple))
	if multiTT: all_introns = list(set([i for x in gene.introns for i in x.keys()]))
	else: all_introns = [i for i in gene.introns.keys()]
	bounds = get_bounds(len(all_introns),len(gene.cps))
	logger.debug('loaded bounds')
	
	# Get optimization tuple
	intervals,junctions,zero_checkers,cleave = initialize_gene(Path(config['files']['function_directory']),gene,config['optimizer']['weight'])
	logger.debug('loaded functions')

	# Get gene minimal gene properties
	all_introns.sort(key=lambda x: (x[1],x[0]))
	if gene.strand == '+':
		tes = list(gene.tss+gene.cps)
		tes.sort()
		genomic_intron = [(i[0]+gene.tss,i[1]+gene.tss) for i in all_introns]
	else:
		tes = list(gene.tss-gene.cps)
		tes.sort(reverse=True)
		genomic_intron = [(gene.tss-i[1],gene.tss-i[0]) for i in all_introns]

	gene_prop = OptimizerSolution(gene.gene,gene.chrom,gene.strand,gene.tss,tes,len(gene.pro)-max(gene.cps),genomic_intron,-1,0,np.nan,'',np.array([]))

	# Get ZeroChecker
	zeroCheck = getZeroChecker(zero_checkers,gene.pro,cleave)

	# Get mask
	mask = getMask(config['optimizer']['mask'],gene)

	# Calculate fixed component of likelihood
	pos = np.concatenate([np.arange(s0,s1) for x in intervals for s0,s1 in zip(x.start,x.stop)])
	masked_pos = pos[mask[pos]]
	if multiTT: likelihood_fix_comp = np.sum([likelihood_fixed_component(x,masked_pos) for x in gene.tt])
	else: likelihood_fix_comp = likelihood_fixed_component(gene.tt,masked_pos)

	# Update data formats
	label = config['experimental']['label']
	if multiTT: 
		label = np.array(config['experimental']['label'])
		cov_data = gene.tt
		scale_factor = np.array(config['experimental']['scale_factor'])
	else: 
		label = np.array([label])
		cov_data = [gene.tt]
		scale_factor = np.ones(1)

	# Initialize RSS
	if config['optimizer']['parallel']:
		global calc_tau
		def calc_tau(param):
			return tau(param,gene.pro,cleave)

		global calc_rss
		def calc_rss(param):
			return all_scores(param,cov_data,mask,intervals,junctions,calc_tau,scale_factor,label)
	else:
		calc_tau = partial(tau,pro=gene.pro,cleave=cleave)
		calc_rss = partial(all_scores,cov=cov_data,mask=mask,intervals=intervals,junctions=junctions,calc_tau=calc_tau,scale_factor=scale_factor,label=config['experimental']['label'])
	return gene_prop,bounds,zeroCheck,calc_rss,likelihood_fix_comp