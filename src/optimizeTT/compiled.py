import math
import numpy as np

from numba import njit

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

@njit(cache=True)
def tau(parameters:np.ndarray,pro:np.ndarray,cleave:np.ndarray) -> np.ndarray:
	tau = np.zeros(len(pro))
	cleave_start = min(cleave[:,0])

	# Calcualte time per polymerase
	p = cleave_start / (np.sum(pro[:cleave_start]) * parameters[-1])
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

@njit(cache=True)
def likelihood_fixed_component(cov:np.ndarray,pos:np.ndarray) -> float:
	fixed_component = 0
	for c in cov[pos]: 
		fixed_component += math.lgamma(c+1)
	return fixed_component