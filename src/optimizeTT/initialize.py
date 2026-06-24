import sys
import pickle
import logging
import numpy as np

from pathlib import Path
from typing import Callable
from importlib import import_module

from formats import OptimizerSolution, GeneData
from formats.events import overlap, get_event_code

from .optimize import Junction, Interval, RssProperties, getZeroChecker

def get_bounds(n_introns:int,n_cps:int) -> np.ndarray:
	# Assign bounds for coverage, splicing, cleavage, and elongation rate
	g_bounds = [(10**-5, 10**3)]
	v_bounds = [(10**-5,10**3) for _ in range(n_introns+n_cps)]
	p_bounds = [(10,15000)]

	return np.array(g_bounds+v_bounds+p_bounds)

def getEmpirics(gene:GeneData,config:dict,introns:list[tuple[int,int]]) -> np.ndarray:
	# Find gene body end
	gene_body_stop = int(np.max(gene.cps))
	pause_distance = int(config['parser']['tss']['distance'])

	# Calculate coverage per nt
	if isinstance(gene.tt,(list,tuple)):
		g = sum([float(np.sum(cov[pause_distance:gene_body_stop]) / (gene_body_stop - pause_distance)) for cov in gene.tt])
	else:
		g = float(np.sum(gene.tt[pause_distance:gene_body_stop]) / (gene_body_stop - pause_distance))
	
	# Calculate intronic junction evidence
	if isinstance(gene.introns,(list,tuple)):
		splice = [0.0 for _ in introns]
		for x in gene.introns:
			for k,i in enumerate(introns):
				try: splice[k] += len(x[i][0])	
				except KeyError: continue
	else: splice = [float(len(gene.introns[i][0])) for i in introns]
			
	# Calculate downstream coverage per CPS
	cleave = [len(gene.pro) - x for x in gene.cps]

	# Calculate pro per nt
	pro = float(np.sum(gene.pro[pause_distance:gene_body_stop]) / (gene_body_stop - pause_distance))

	return np.array([g] + splice + cleave + [pro],dtype=float)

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
	f_cov:Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float],np.ndarray] = mod.coverage
	
	return Interval(start,stop,local_c,local_v,f_dr,f_vi,f_cov,event_code), (f_z,local_v)

def initialize_junctions(intron:tuple[int,int],position:np.ndarray,status:np.ndarray,grouped_introns:dict[tuple[int,int],list[tuple[int,int,int]]],basic:list[tuple[int,int,int]],cleave:list[tuple[int,int]],spliceout_distance:int) -> tuple[list[Junction],list[tuple[Callable[[np.ndarray], bool],np.ndarray]]]:
	logger = logging.getLogger()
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
	
	# Check if intron is basic (i.e. its first interval MAY NOT BE IN A GROUP).
	# NOTE: This should never get called as genes where splicing conflicts with cleavage are excluded due to PRO-seq modeling limitations.
	if intron in [(i[0],i[1]) for i in basic]:
		# Next group start position
		upcoming_window = min([g[0] for g in groups if g[0] > intron[1]], default=float('inf'))

		# Remove duplicates
		local_introns = list(set(basic))
		
		# Sort by intron number
		local_introns.sort(key = lambda x : x[2])

		# Determine which positions need this group (i.e. all positions until the next group starts that are not yet assigned).
		idx = np.where(np.logical_and(pos_sorted < upcoming_window, unassigned_positions))[0]

		# If no positions, skip
		if len(idx) > 0:
			# Find event code
			event_code = get_event_code(local_introns,cleave)

			# Determine which junction should be used
			for j,x in enumerate(local_introns):
				if intron == (x[0],x[1]):
					jct_str = 'J' + event_code.split('J')[1:][j]
					break

			# Load event module
			try: mod = import_module(event_code)
			except ModuleNotFoundError: 
				logger.debug(f'Missing module {event_code}')
				return junction_list, zerocheck_list

			# Get functions from module
			try:
				f_z:Callable[[np.ndarray],bool] = mod.zeroCheck
				f_vi:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
				f_dr:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
				f_jct:Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,int],np.ndarray] = getattr(mod,jct_str)
			except AttributeError:
				logger.debug(f'Incomplete module {event_code}')
				return junction_list, zerocheck_list

			# Get local v index
			local_v = np.unique([j[2] for j in local_introns] + [j[1] for j in cleave]) + 1

			# Get local crticical point index
			local_c = np.unique([0] + [j[0] for j in local_introns] + [j[1] for j in local_introns] + [j[0] for j in cleave])
			
			# Add junction to junction list
			junction_list.append(Junction(pos_sorted[idx],status_sorted[idx],intron[0],intron[1],spliceout_distance,local_c,local_v,f_dr,f_vi,f_jct,event_code))

			# Get new zerochecker
			zerocheck_list.append((f_z,local_v))

			# Update unassiged_positions
			unassigned_positions[idx] = False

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
		except ModuleNotFoundError: 
			logger.debug(f'Missing module {event_code}')
			break

		# Get functions from module
		try:
			f_z:Callable[[np.ndarray],bool] = mod.zeroCheck
			f_vi:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
			f_dr:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
			f_jct:Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,int],np.ndarray] = getattr(mod,jct_str)
		except AttributeError:
			logger.debug(f'Incomplete module {event_code}')
			break

		# Get local v index
		local_v = np.unique([j[2] for j in local_introns] + [j[1] for j in cleave]) + 1

		# Get local crticical point index
		local_c = np.unique([0] + [j[0] for j in local_introns] + [j[1] for j in local_introns] + [j[0] for j in cleave])
		
		# Add junction to junction list
		junction_list.append(Junction(pos_sorted[idx],status_sorted[idx],intron[0],intron[1],spliceout_distance,local_c,local_v,f_dr,f_vi,f_jct,event_code))

		# Get new zerochecker
		zerocheck_list.append((f_z,local_v))

		# Update unassiged_positions
		unassigned_positions[idx] = False

	return junction_list, zerocheck_list

def initialize_gene(function_dir:Path,gene:GeneData,spliceout_distance:int) -> tuple[tuple[Interval,...],tuple[tuple[Junction,...],...],list[tuple[Callable[[np.ndarray], bool],np.ndarray]],np.ndarray]:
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

	# Get junctions
	if isinstance(gene.introns,(list,tuple)):
		junctions:list[tuple[Junction,...]] = []
		for x in gene.introns:
			local_jct:list[Junction] = []
			for i,(pos,status) in x.items():
				jct,z = initialize_junctions(i,pos,status,grouped_introns,basic,cleave,spliceout_distance)
				zero_checkers.extend(z)
				local_jct.extend(jct)
			junctions.append(tuple(local_jct))
	else:
		local_jct:list[Junction] = []
		for i,(pos,status) in gene.introns.items():
			jct,z = initialize_junctions(i,pos,status,grouped_introns,basic,cleave,spliceout_distance)
			zero_checkers.extend(z)
			local_jct.extend(jct)
		junctions = [tuple(local_jct)]

	return tuple(intervals),tuple(junctions),zero_checkers,np.array(cleave)

def initialize(gene_path:Path,config:dict) -> tuple[OptimizerSolution,np.ndarray,Callable[[np.ndarray],bool],RssProperties]:
	### Read gene data to initialize optimizer
	logger = logging.getLogger()

	with open(gene_path,'rb') as fb:
		gene:GeneData = pickle.load(fb)
	logger.debug('loaded gene')

	# Get parameter bounds
	if isinstance(gene.introns,(list,tuple)): all_introns = list(set([i for x in gene.introns for i in x.keys()]))
	else: all_introns = [i for i in gene.introns.keys()]
	bounds = get_bounds(len(all_introns),len(gene.cps))
	logger.debug('loaded bounds')
	
	# Get optimization tuple
	intervals,junctions,zero_checkers,cleave = initialize_gene(Path(config['files']['function_directory']),gene,config['parser']['spliceout_distance'])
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

	# Calculate empirics
	empirics = getEmpirics(gene,config,all_introns)

	# Crate optimizer solution variable
	gene_prop = OptimizerSolution(gene.gene,gene.chrom,gene.strand,gene.tss,tes,len(gene.pro)-max(gene.cps),genomic_intron,-1,0,np.nan,'',np.array([]),empirics)

	# Get ZeroChecker
	zeroCheck = getZeroChecker(zero_checkers,gene.pro,cleave)

	# Update data formats
	label = config['experimental']['label']
	if isinstance(gene.tt,(list,tuple)): 
		label = np.array(config['experimental']['label'])
		cov_data:list[np.ndarray] = gene.tt
		scale_factor = np.array(config['experimental']['scale_factor'])
	else: 
		label = np.array([label])
		cov_data:list[np.ndarray] = [gene.tt]
		scale_factor = np.ones(1)

	# Initialize RSS properties
	prop = RssProperties(intervals,junctions,tuple(cov_data),gene.pro,cleave,scale_factor,label)

	return gene_prop,bounds,zeroCheck,prop
