import pickle
import logging
import numpy as np
import multiprocessing as mp

from numba import njit
from pathlib import Path
from typing import Callable
from dataclasses import dataclass

from formats import OptimizerSolution, OptimizerPopulation

@dataclass
class Junctions:
	f_jct: Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] # Function to calculate splicing status
	final: np.ndarray # Final positions in each read
	status: np.ndarray # Splicing status at each position (0 or 1)
	start: int # 5' splice site
	stop: int # 3' splice site

@dataclass
class Interval:
	start: np.ndarray # interval starts
	stop: np.ndarray # interval stops
	critical: np.ndarray # Coordinates of critical points
	v: np.ndarray # index of v in parameter array for use in this interval
	f_dr: Callable[[np.ndarray,np.ndarray],np.ndarray] # Function (v,critTau) -> DR
	f_vi: Callable[[np.ndarray],np.ndarray] # Function (v) -> VI
	f_cov: Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] # Function to calculate coverage (pos,tau,critNT,G,v,VI,DR,offset,label)
	jct_list: tuple[Junctions,...] # List of junctions

class ParameterEvolution:
	def __init__(self,parameters,scores):
		n_population = len(parameters)
		self.gen = [np.zeros(n_population)]
		self.scores = [np.copy(scores)]
		self.parameters = [np.copy(parameters)]
	def addGen(self,parameters,generation,scores):
		n_population = len(parameters)
		self.gen.append(np.zeros(n_population)+generation)
		self.scores.append(np.copy(scores))
		self.parameters.append(np.copy(parameters))
	def concat(self):
		self.gen = np.concatenate(self.gen)
		self.scores = np.concatenate(self.scores)
		self.parameters = np.concatenate(self.parameters)

def get_bounds(n_introns:int,cps:np.ndarray,pro_array:np.ndarray) -> np.ndarray:
	# Assign bounds for coverage, splicing, and cleavage
	g_bounds = [(10**-5, 10**3)]
	v_bounds = [(10**-5,10**3) for _ in range(n_introns+len(cps))]

	# Find index of CPS
	cps_idx = np.min(cps) 

	# Find promoter proximal pause idx (point of max coverage in first half of gene)
	pause_idx = np.argmax(pro_array[:int(cps_idx/2)])
	
	# Get pro-seq coverage in middle of gene
	mid_gene_pro = pro_array[(pause_idx+100):(cps_idx-100)]

	# {min/pol} = {nt} / ({nt/min} * {pol})
	t_upper = len(mid_gene_pro) / (10  * np.sum(mid_gene_pro))
	t_lower = len(mid_gene_pro) / (15000  * np.sum(mid_gene_pro))
	
	t_bounds = [(t_lower,t_upper)] # time / polymerase
	return np.array(g_bounds+v_bounds+t_bounds)

def generateGuess(bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rng:np.random.Generator) -> np.ndarray:
	invalid = True
	counter = 0
	while invalid:
		temp = np.array([10**rng.uniform(np.log10(x[0]),np.log10(x[1])) for x in bounds])
		if zeroCheck(temp): invalid = False
		else: counter += 1
		if counter > 1000: raise(TypeError('Unable to generate valid guess'))
	return temp

@njit(cache = True)
def differential_evo_core(temp:np.ndarray,a:np.ndarray,b:np.ndarray,c:np.ndarray,mutation:float,crossover:np.ndarray,bounds:np.ndarray) -> np.ndarray:
	for i in crossover: # Loop through all crossed over parameters
		guessing = True
		a_new = a[i] + mutation*(b[i]-c[i]) # calculate new value for a[i]
		counter = 0
		while guessing:
			if bounds[i][0] > a_new: 
				a_new = (bounds[i][0] - a_new) + bounds[i][0]
			elif bounds[i][1] < a_new:
				a_new = bounds[i][1] - (a_new - bounds[i][1])
			else: 
				guessing = False	
			if counter > 1000:
				a_new = a[i]
				guessing = False
			counter += 1
		temp[i] = a_new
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
			while a == i: a = rng.integers(0,pop_count-1)
			while b == i or b == a: b = rng.integers(0,pop_count-1)
			while c == i or c == b or c == a: c = rng.integers(0,pop_count-1)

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
	pro_count = np.array([np.sum(pro[cleave[i,0]:cleave[i+1,0]]) for i in range(len(cleave[:,0])-1)] + [np.sum(pro[cleave[-1,0]:-1])])
	# Define zerocheck function
	def zeroCheck(parameters:np.ndarray) -> bool:
		# Check intron pairs for divide by zero errors
		for x,y in function_pairs:
			if not x(parameters[y]):
				return False
		
		# Check pro-seq coverage for divide by zero errors
		p = parameters[-1]
		v_c = 0
		for i in range(len(cleave_idx)):
			v_c += parameters[cleave_idx[i]]
			if pro_count[i]*v_c*p >= 1:
				return False
			p = p / (1 - pro_count[i]*v_c*p)

		return True
	return zeroCheck

@njit(cache=True)
def tau(parameters:np.ndarray,pro:np.ndarray,cleave:np.ndarray) -> np.ndarray:
	tau = np.zeros(len(pro))
	cleave_start = min(cleave[:,0])
	p = parameters[-1] # time / polymerase
	tau[:cleave_start] = np.cumsum(pro[:cleave_start]*p)

	# Allocate values for iteration
	pro_count = 0 # number of polymerases passed so far
	v_c = 0 # Initial rate of cleavage
	for i in range(1,len(cleave[:,0])):
		# p = 1 / v_p
		# v_p_1 = v_p_0 * np.exp(-1*v_c*t)
		# t = (-1/v_c)*np.ln(1- pro_count * v_c / v_p_0)
		# v_p_1 = v_p_0 - pro_count * v_c
		# 1/p_1 = 1/p_0 - pro_count * v_C
		# p_1 = 1 / (1/p_0 - pro_count * v_c)
		# p_1 = p_0 / (1 - pro_count * v_c * p_0)
		p = p / (1 - pro_count*v_c*p)
		pro_count = 0
		v_c = np.sum(parameters[cleave[:i,1]+1])
		transition_time = max(tau)
		for n in range(cleave[i-1,0],cleave[i,0]):
			pro_count += pro[n]
			tau[n] = transition_time - (1/v_c)*np.log(1 - pro_count*v_c*p)
	p = p / (1 - pro_count * v_c * p)
	pro_count = 0
	v_c = np.sum(parameters[cleave[:,1]+1])
	transition_time = max(tau)
	for n in range(cleave[-1,0],len(pro)):
		pro_count += pro[n]
		tau[n] = transition_time - (1/v_c)*np.log(1 - pro_count*v_c*p)
	return tau

def rss(parameters:np.ndarray,cov:np.ndarray,intervals:tuple[Interval],calc_tau:Callable[[np.ndarray],np.ndarray],delay:float,label:float) -> float:
	# Calculate tau for each position
	tau = calc_tau(parameters)

	cov_rss = 0.0
	splice_rss = 0.0

	g = parameters[0]
	gj = 1/label
	for x in intervals:
		# Get local variables
		local_v = parameters[x.v]
		local_c = tau[x.critical]

		# Calculate precomputed variables
		vi = x.f_vi(local_v)
		dr = x.f_dr(local_v,local_c)
		
		# Iterate over windows in interval
		for s0,s1 in zip(x.start,x.stop):
			# Model coverage
			p = x.f_cov(np.arange(s0,s1),tau,x.critical,g,local_v,vi,dr,delay,label)

			# Add to coverage RSS
			cov_rss += np.sum((cov[s0:s1] - p)**2)

		# Iterate over junctions
		#for y in x.jct_list:
		#	if len(y.final) == 0: continue
		#	p = y.f_jct(y.final,tau,x.critical,gj,local_v,vi,dr,delay,label)
		#	splice_rss += np.sum((y.status - p)**2)

	return cov_rss + splice_rss

def convergeStatus(parameters:np.ndarray,param_converge_threshold:list[float]) -> str:
	"""
	convergeStatus returns a string if population is converged 

	Inputs:
	parameters : parameter population
	param_converg_threshold : threshold for convergance for each parameter

	Returns:
	String (T if congeverged, X if converged by wide threshold, F if not converged)	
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

def optimize(optimizer_population_path:Path,gene_prop:OptimizerSolution,bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rss:Callable[[np.ndarray],float],config:dict) -> tuple[OptimizerSolution,ParameterEvolution]:
	logger = logging.getLogger('__main__')

	# Check if previous round concluded
	if config['optimizer']['parallel']: pool = mp.Pool()
	try:
		with open(optimizer_population_path,'rb') as fb:
			optimizer_file:OptimizerPopulation = pickle.load(fb)
		seed:int = optimizer_file.seed
		init_gen:int = optimizer_file.generation
		scores:np.ndarray = optimizer_file.scores
		parameters:np.ndarray = optimizer_file.parameters
		rng:np.random.Generator = optimizer_file.rng
		logger.debug(f"load population at gen {init_gen}")
	except (FileNotFoundError, PermissionError, TimeoutError, EOFError, pickle.UnpicklingError, ImportError, TypeError, AttributeError):
		init_gen = 0

		# Get initial seed
		if isinstance(config['optimizer']['seed'],int) and not isinstance(config['optimizer']['seed'],bool): seed = config['optimizer']['seed']
		else: seed = np.random.SeedSequence().entropy
		logger.info(f"seed:\t{seed}")

		# Initalize random number generator
		rng = np.random.default_rng(seed)

		# Get first guess
		parameters = np.array([generateGuess(bounds,zeroCheck,rng) for _ in range(config['optimizer']['pop_size'])])
		logger.debug('built initial population')

		# Calculate first scores
		scores = np.ones(len(parameters))*np.inf
		if config['optimizer']['parallel']:
			for i,s in enumerate(pool.map(rss,parameters)):
				scores[i] = s
		else:
			for i in range(len(parameters)):
				scores[i] = rss(parameters[i])
		logger.debug('scored population')
		
	# Find best scores
	idx = np.argsort(scores)
	parameters_sorted = parameters[idx]
	scores_sorted = scores[idx]
	init_score = scores_sorted[0]

	if config['optimizer']['track_evolution']:
		parameter_tracker = ParameterEvolution(parameters_sorted,scores_sorted)

	# Generation Loop
	for i in range(init_gen,config['optimizer']['max_iter']):
		# Check for exit condition
		if (i > config['optimizer']['min_iter']) and ((max(scores_sorted) - min(scores_sorted)) < config['optimizer']['min_score']):
			break

		# Mutate based on scores
		f = rng.uniform(config['optimizer']['mutation'][0],config['optimizer']['mutation'][1])
		parameters = basicDiffEvo(parameters,f,config['optimizer']['cr'],bounds,zeroCheck,rng)
		
		# Calculate new RSS
		scores = np.ones(len(parameters))*np.inf
		if config['optimizer']['parallel']:
			for j,s in enumerate(pool.map(rss,parameters)):
				scores[j] = s
		else:
			for j in range(len(parameters)):
				scores[j] = rss(parameters[j])

		# Replace if new parameters are better
		for j in range(config['optimizer']['pop_size']):
			if np.isnan(scores[j]) or scores_sorted[j] < scores[j]:
				scores[j] = scores_sorted[j]
				parameters[j] = parameters_sorted[j]

		# Find best scores
		idx = np.argsort(scores)
		parameters_sorted = parameters[idx]
		scores_sorted = scores[idx]
		
		# Save Optimizer State
		if config['optimizer']['save_state'] != 0:
			if (i % config['optimizer']['save_state']) == 0:
				logger.debug(f"gen #{i}")
				optimizer_file = OptimizerPopulation(seed,i,scores_sorted,parameters_sorted,rng)
				with open(optimizer_population_path,'wb') as fb:
					pickle.dump(optimizer_file,fb)
		if config['optimizer']['track_evolution']:
			parameter_tracker.addGen(parameters_sorted,i,scores_sorted)
	
	logger.debug('optimizer done')
	if config['optimizer']['parallel']:
		pool.close()
		pool.join()
		logger.debug('Pool shutdown')
	logger.debug(f"{round(init_score,2)}\t->\t{round(scores_sorted[0],2)}")

	status = convergeStatus(parameters_sorted,config['optimizer']['param_converge_threshold'])

	# Return optimization
	gene_prop.gen = i
	gene_prop.seed = seed
	gene_prop.status = status
	gene_prop.scores = scores_sorted[0]
	gene_prop.parameters = parameters_sorted[0]

	if not config['optimizer']['track_evolution']:
		parameter_tracker = ParameterEvolution(parameters_sorted,scores_sorted)

	return gene_prop, parameter_tracker