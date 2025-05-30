import logging
import argparse
import numpy as np

from pathlib import Path

from optimizeTT import optimizeGene

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--gene')
	parser.add_argument('--run',type=int)
	parser.add_argument('--config')
	args = parser.parse_args()
	
	config_path = Path(args.config)
	gene_name = str(args.gene)
	run_name = args.run

	logger = logging.getLogger(__name__)
	hdr = logging.StreamHandler()
	fmt = logging.Formatter('%(asctime)s\t%(message)s','%Y-%m-%d %H:%M:%S')
	hdr.setFormatter(fmt)
	logger.addHandler(hdr)
	logger.setLevel('INFO')

	solution = optimizeGene(config_path,gene_name,run_name) 
	print(f"Ran\t{np.sum(solution.scores)}")

if __name__ == '__main__':
	main()