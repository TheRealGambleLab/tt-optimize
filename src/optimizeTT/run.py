import os
import time
import yaml
import pickle
import logging

from pathlib import Path

from formats import OptimizerSolution

from .optimize import optimize
from .initialize import initialize

def optimizeGene(config_path:Path,gene_name:str,run_name:int) -> OptimizerSolution:
	logger = logging.getLogger('__main__')

	logger.info(f"Job:\t{os.environ.get('SLURM_JOB_ID', None)}")
	logger.info(f"Gene:\t{gene_name}")
	logger.info(f"Run:\t{run_name}")

	start = time.time()
	
	# Parse config file
	with open(config_path,'r') as file:
		config = yaml.safe_load(file)

	# Get gene log file
	main_dir = Path(config['output']['directory'])
	temp_dir = main_dir/'temp'
	out_dir = main_dir/'out'
	out_dir.mkdir(exist_ok=True)
	optimizer_population_path = temp_dir/f"{gene_name}_{run_name}.obj"
	if config['output']['debug']: logger.setLevel('DEBUG')

	# Check if output of job already exists
	gene_out_path = out_dir / f"{gene_name}_{run_name}.obj"
	if gene_out_path.exists():
		# Check if all paths are done
		logger.info('Already solved')

		# Attempt to read output file
		with open(gene_out_path,'rb') as fb:
			solution:OptimizerSolution = pickle.load(fb)
	else:
		# Initialize gene
		gene_prop_dict,bounds,zeroCheck,rss_prop = initialize(temp_dir/f"{gene_name}.gene",config)

		# Run optimizer
		solution,parameter_tracker = optimize(optimizer_population_path,gene_prop_dict,bounds,zeroCheck,rss_prop,config)

		# Save output
		with open(gene_out_path,'wb') as fb: pickle.dump(solution,fb)
		logger.debug('Saved output')

		if config['output']['converge_plot'] and config['optimizer']['track_evolution']:
			from .plot import evolutionPlot

			plot_path = out_dir/f"{gene_name}_{run_name}"
			plot_path.mkdir(parents=True,exist_ok=True)

			evolutionPlot(parameter_tracker,plot_path,gene_name,len(solution.introns),len(solution.tes))
			logger.debug('Parameter Plot')
	if config['output']['fit_plot']:
		from .plot import junctional_plot, coverage_plot
		plot_path = out_dir/f"{gene_name}_{run_name}"
		plot_path.mkdir(parents=True,exist_ok=True)
		with open(temp_dir/f"{gene_name}.gene",'rb') as file:
			gene = pickle.load(file)
		junctional_plot(gene,plot_path/'jct.pdf',solution.parameters,Path(config['files']['function_directory']),config['experimental']['label'],config['parser']['spliceout_distance'])
		coverage_plot(gene,plot_path/'cov.pdf',solution.parameters,Path(config['files']['function_directory']),config['experimental']['label'],config['parser']['spliceout_distance'],config['experimental']['scale_factor'])

	# Delete Optimizer Save-states
	Path(optimizer_population_path).unlink(missing_ok=True)

	# Print total change in score
	logger.info(f"time spent:\t{time.time() - start}")
	
	# Return RSS
	return solution
