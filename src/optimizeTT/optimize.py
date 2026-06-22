import pickle
import logging
import numpy as np
import multiprocessing as mp

from pathlib import Path
from functools import partial
from typing import Callable, cast
from dataclasses import dataclass, field

from formats import OptimizerSolution, OptimizerPopulation

from .compiled import differential_evo_core, tau, likelihood_fixed_component

@dataclass
class Junction:
	final: np.ndarray # Final positions in each read
	status: np.ndarray # Splicing status at each position (0 or 1)
	start: int # 5' splice site
	stop: int # 3' splice site
	spliceout_distance:int # distance from 3' splice site to require intervening introns spliced out
	critical: np.ndarray # Coordinates of critical points
	v: np.ndarray # index of v in parameter array for use in this interval
	f_dr: Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] # Function (v,critTau) -> DR
	f_vi: Callable[[np.ndarray],np.ndarray] # Function (v) -> VI
	f_jct: Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,int],np.ndarray] # Function to calculate splicing status
	name:str # Event code used

@dataclass
class Interval:
	start: np.ndarray # interval starts
	stop: np.ndarray # interval stops
	critical: np.ndarray # Coordinates of critical points
	v: np.ndarray # index of v in parameter array for use in this interval
	f_dr: Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] # Function (v,critTau) -> DR
	f_vi: Callable[[np.ndarray],np.ndarray] # Function (v) -> VI
	f_cov: Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float],np.ndarray] # Function to calculate coverage (pos,tau,critNT,G,v,VI,DR,label)
	name: str # Event code used

@dataclass
class RssProperties:
	intervals: tuple[Interval,...]
	junctions: tuple[tuple[Junction,...],...]
	cov: tuple[np.ndarray,...]
	pro: np.ndarray
	cleave: np.ndarray
	scale_factor: np.ndarray
	label: np.ndarray
	fixed: float = field(init=False)

	def __post_init__(self) -> None:
		self.fixed = np.sum([likelihood_fixed_component(x) for x in self.cov])

class ParameterEvolution:
	def __init__(self,parameters,scores):
		n_population = len(parameters)
		self.gen = [np.zeros(n_population)]
		self.scores = [np.copy(scores)]
		self.parameters = [np.copy(parameters)]
	def addGen(self,parameters,generation,scores):
		n_population = len(parameters)
		if type(self.gen) == list and type(self.scores) == list and type(self.parameters) == list:
			self.gen.append(np.zeros(n_population)+generation)
			self.scores.append(np.copy(scores))
			self.parameters.append(np.copy(parameters))
		else: raise Exception('Cannot add generation to concatenated ParameterEvolution')
	def concat(self):
		self.gen = np.concatenate(self.gen)
		self.scores = np.concatenate(self.scores)
		self.parameters = np.concatenate(self.parameters)

def generateGuess(bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rng:np.random.Generator) -> np.ndarray:
	invalid = True
	counter = 0
	while invalid:
		temp = np.array([10**rng.uniform(np.log10(x[0]),np.log10(x[1])) for x in bounds])
		if zeroCheck(temp): invalid = False
		else: counter += 1
		if counter > 1000: raise(TypeError('Unable to generate valid guess'))
	return temp

def basicDiffEvo(input_population:np.ndarray,mutation:float,crossover:float,input_bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rng:np.random.Generator) -> np.ndarray:
	population = np.log10(input_population)
	bounds = np.log10(input_bounds)
	pop_count = len(population)
	n_param = len(population[0])
	new = []
	for i in range(pop_count):
		invalid = True
		count = 0
		while invalid:
			a,b,c = i,i,i
			while a == i: a = rng.integers(0,pop_count)
			while b == i or b == a: b = rng.integers(0,pop_count)
			while c == i or c == b or c == a: c = rng.integers(0,pop_count)

			cr = np.arange(n_param)[np.array([x < crossover for x in rng.uniform(size=n_param)])]
			temp = differential_evo_core(np.copy(population[i]),population[a],population[b],population[c],mutation,cr,bounds)
			if zeroCheck(10**temp): invalid = False
			else: count += 1
			if count > 1000: raise TypeError('DE exceeded max attempts')
		new.append(np.array(temp))
	return 10**np.array(new)

def getZeroChecker(function_pairs:list[tuple[Callable[[np.ndarray],bool],np.ndarray]],pro:np.ndarray,cleave:np.ndarray) -> Callable[[np.ndarray],bool]:
	# Get array of cleavage rate indexes and maximum counts
	cleave_idx = cleave[:,1]+1
	cleave_start = min(cleave[:,0])
	pro_count = np.array([np.sum(pro[cleave[i,0]:cleave[i+1,0]]) for i in range(len(cleave[:,0])-1)] + [np.sum(pro[cleave[-1,0]:])])
	
	# Define zerocheck function
	def zeroCheck(parameters:np.ndarray) -> bool:
		# Check intron pairs for divide by zero errors
		for x,y in function_pairs:
			if not x(parameters[y]):
				return False
		
		# Check pro-seq coverage for divide by zero errors
		p = cleave_start / (np.sum(pro[:cleave_start]) * parameters[-1])
		v_c = 0
		for i in range(len(cleave_idx)):
			v_c += parameters[cleave_idx[i]]
			if pro_count[i]*v_c*p >= 1:
				return False
			p = p / (1 - pro_count[i]*v_c*p)

		return True
	return zeroCheck

def calc_score(parameters:np.ndarray,cov:np.ndarray,intervals:tuple[Interval,...],junctions:tuple[Junction,...],tau:np.ndarray,scale_factor:float,label:float) -> np.ndarray:
	scores = np.zeros(2)

	g = parameters[0]*scale_factor
	gj = 1/label
	epsilon = np.nextafter(np.float64(0),1)
	for x in intervals:
		# Get local variables
		local_v = parameters[x.v]
		local_c = tau[x.critical]
	
		# Calculate precomputed variables
		vi = x.f_vi(local_v)
		dr = x.f_dr(local_v,vi,local_c)
		
		# Iterate over windows in interval
		for s0,s1 in zip(x.start,x.stop):
			pos = np.arange(s0,s1)

			# Model coverage
			p = x.f_cov(pos,tau,x.critical,g,local_v,vi,dr,label)
			p[p==0] = epsilon
	
			# Calculate log probability
			# Poisson distribution: prob = (p ** c) * exp(-p) / (c!)
			# log(prob) ~ c * ln (p) - p
			scores[0] -= np.sum(cov[pos] * np.log(p) - p)

	# Iterate over junctions
	for x in junctions:
		# Skip unused junctions:
		if len(x.final) == 0: continue

		# Get local variables
		local_v = parameters[x.v]
		local_c = tau[x.critical]
	
		# Calculate precomputed variables
		vi = x.f_vi(local_v)
		dr = x.f_dr(local_v,vi,local_c)
	
		# Calculate predicted junctional coverage
		p = x.f_jct(x.final,tau,x.critical,gj,local_v,vi,dr,label,x.spliceout_distance)

		# Calculate log probability
		# Binomial distribution: prob = (p ** x) * (1 - p) ** (1 - x)
		#with np.errstate(divide='ignore'):
		prob = (p**x.status)*((1-p)**(1-x.status))
		prob[prob==0] = epsilon
		scores[1] -= np.sum(np.log(prob))

	return scores

def all_scores(parameters:np.ndarray,prop:RssProperties) -> np.ndarray:
	tt = tau(parameters,prop.pro,prop.cleave)
	total_scores = np.zeros(2)
	for i in range(len(prop.label)):
		total_scores += calc_score(parameters,prop.cov[i],prop.intervals,prop.junctions[i],tt,prop.scale_factor[i],prop.label[i])
	total_scores[0] += prop.fixed
	return total_scores

_rss_properties: RssProperties | None = None

def worker_init(prop:RssProperties):
	global _rss_properties
	_rss_properties = prop

def worker_rss(parameters:np.ndarray) -> np.ndarray:
	global _rss_properties
	if _rss_properties is None:
		raise Exception('RSS properties not initialized in worker')
	return all_scores(parameters,_rss_properties)

def convergeStatus(parameters:np.ndarray,param_converge_threshold:list[float]) -> str:
	"""
	convergeStatus returns a string if population is converged 

	Inputs:
	parameters : parameter population
	param_converg_threshold : threshold for convergance for each parameter

	Returns:
	String (T if converged, X if converged by wide threshold, F if not converged)	
	"""
	temp_parameters = np.transpose(parameters)
	out_string = ''
	for x in temp_parameters:
		if x[0] != 0:
			score = abs(x - x[0]) / x[0]
			if all(score < param_converge_threshold[1]):
				out_string += 'T'
			elif all(score < param_converge_threshold[0]):
				out_string += 'X'
			else:
				out_string += 'F'
		else:
			if all([i == 0 for i in x]): out_string += 'T'
			else: out_string += 'F'
	return out_string

def optimize(optimizer_population_path:Path,gene_prop:OptimizerSolution,bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rss_prop:RssProperties,config:dict) -> tuple[OptimizerSolution,ParameterEvolution]:
	logger = logging.getLogger('__main__')

	# Gather optimization properties
	pop_size:int = config['optimizer']['pop_size']
	max_iter:int = config['optimizer']['max_iter']
	min_iter:int = config['optimizer']['min_iter']
	min_score:int = config['optimizer']['min_score']
	parallel_task:bool = config['optimizer']['parallel']
	track_evolution:bool = config['optimizer']['track_evolution']
	crossover:float = config['optimizer']['crossover']
	mutation_lower:float = config['optimizer']['mutation'][0]
	mutation_upper:float = config['optimizer']['mutation'][1]
	save_state:int = config['optimizer']['save_state']

	# Perform basic logic checks
	if pop_size < 4: raise Exception('Invalid pop_size')
	if max_iter < 1: raise Exception('Invalid max_iter')
	if min_iter >= max_iter: raise Exception('Invalid min_iter and max_iter')
	if min_score <= 0: raise Exception('Invalid min_score')
	if crossover < 0 or crossover > 1: raise Exception('Invalid crossover rate')
	if mutation_lower < 0: raise Exception('Invalid mutation rate')
	if mutation_lower > mutation_upper: raise Exception('Invalid mutation rate')

	# Initialize functions
	if parallel_task: pool = mp.Pool(initargs=(rss_prop,),initializer=worker_init)
	rss = partial(all_scores,prop=rss_prop)

	# Check if previous round concluded
	try:
		with open(optimizer_population_path,'rb') as fb:
			optimizer_file:OptimizerPopulation = pickle.load(fb)
		seed:int = optimizer_file.seed
		init_gen:int = optimizer_file.generation
		scores:np.ndarray = optimizer_file.scores
		parameters:np.ndarray = optimizer_file.parameters
		rng:np.random.Generator = optimizer_file.rng
		logger.debug(f"load population at gen {init_gen}")
		if track_evolution:
			logger.warning('Optimization closed unexpectedly. Population plots will be incomplete.')
		init_gen += 1
		i = init_gen
	except (FileNotFoundError, PermissionError, TimeoutError, EOFError, pickle.UnpicklingError, ImportError, TypeError, AttributeError):
		init_gen = 0

		# Get initial seed
		if isinstance(config['optimizer']['seed'],int) and not isinstance(config['optimizer']['seed'],bool): seed = config['optimizer']['seed']
		else: seed = cast(int,np.random.SeedSequence().entropy)
		logger.info(f"seed:\t{seed}")

		# Initalize random number generator
		rng = np.random.default_rng(seed)

		# Get first guess
		parameters = np.array([generateGuess(bounds,zeroCheck,rng) for _ in range(pop_size)])
		logger.debug('built initial population')

		# Calculate first scores
		scores = np.ones(len(parameters))*np.inf
		if parallel_task:
			for i,s in enumerate(pool.map(worker_rss,parameters)):
				scores[i] = np.sum(s)
		else:
			for i in range(len(parameters)):
				scores[i] = np.sum(rss(parameters[i]))
		logger.debug('scored population')
		
	# Find best scores
	idx = np.argsort(scores)
	parameters_sorted = parameters[idx]
	scores_sorted = scores[idx]
	init_score = scores_sorted[0]

	if track_evolution:
		parameter_tracker = ParameterEvolution(parameters_sorted,scores_sorted)

	# Generation Loop
	for i in range(init_gen,max_iter):
		# Check for exit condition
		if (i > min_iter) and ((max(scores_sorted) - min(scores_sorted)) < min_score):
			break

		# Mutate based on scores
		f = rng.uniform(mutation_lower,mutation_upper)
		parameters = basicDiffEvo(parameters_sorted,f,crossover,bounds,zeroCheck,rng)
		
		# Calculate new RSS
		scores = np.ones(len(parameters))*np.inf
		if parallel_task:
			for j,s in enumerate(pool.map(worker_rss,parameters)):
				scores[j] = np.sum(s)
		else:
			for j in range(len(parameters)):
				scores[j] = np.sum(rss(parameters[j]))

		# Replace if new parameters are better
		for j in range(pop_size):
			if np.isnan(scores[j]) or scores_sorted[j] < scores[j]:
				scores[j] = scores_sorted[j]
				parameters[j] = parameters_sorted[j]

		# Find best scores
		idx = np.argsort(scores)
		parameters_sorted = parameters[idx]
		scores_sorted = scores[idx]
		
		# Save Optimizer State
		if save_state != 0:
			if (i % save_state) == 0:
				logger.debug(f"gen #{i}")
				optimizer_file = OptimizerPopulation(seed,i,scores_sorted,parameters_sorted,rng)
				with open(optimizer_population_path,'wb') as fb:
					pickle.dump(optimizer_file,fb)
		if track_evolution:
			parameter_tracker.addGen(parameters_sorted,i,scores_sorted)
	
	logger.debug('optimizer done')
	if parallel_task:
		pool.close()
		pool.join()
		logger.debug('Pool shutdown')
	logger.debug(f"{round(init_score,2)}\t->\t{round(scores_sorted[0],2)}")

	status = convergeStatus(parameters_sorted,config['optimizer']['param_converge_threshold'])

	# Return optimization
	gene_prop.gen = i
	gene_prop.seed = seed
	gene_prop.status = status
	gene_prop.scores = rss(parameters_sorted[0])
	gene_prop.parameters = parameters_sorted[0]

	if not track_evolution:
		parameter_tracker = ParameterEvolution(parameters_sorted,scores_sorted)

	return gene_prop, parameter_tracker