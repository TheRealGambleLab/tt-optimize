import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from dataclasses import dataclass

from formats import GeneData

from .compiled import tau
from .optimize import ParameterEvolution
from .initialize import initialize_gene, assign_lambdas, initialize_junctions

matplotlib.use('Agg')  # Set the rendering backend to 'Agg'

def evolutionPlot(param:ParameterEvolution,path:Path,name:str) -> None:
	# Assume path is a pathlib Path.
	param.concat()
	if type(param.parameters) != np.ndarray:
		raise Exception('ParameterEvolution.parameters is not a numpy array after concatenation')
	parameter_names = ['g'] + [f'v{i}' for i in range(len(param.parameters[0,:])-2)] + ['p']
	counter = -1
	for i,x in enumerate(parameter_names):
		if i % 4 == 0:
			if counter >= 0:
				plt.legend()
				plt.savefig(path / f'parameters_{counter}.png',dpi=100)
				plt.close()
			counter += 1
			plt.figure()
			plt.xlabel('generation')
			plt.ylabel('log10(rate)')
			plt.title(f'{name} parameters {counter}')
		plt.plot(param.gen,np.log10(param.parameters[:,i]),'.',label=x,markersize=1)
	plt.legend()
	plt.savefig(path / f'parameters_{counter}.png',dpi=100)
	plt.close()

	# Plot Likelihood
	plt.figure()
	plt.ylim(min(param.scores),min(param.scores[param.gen == 0]))
	plt.plot(param.gen,param.scores,'.',markersize=1)
	plt.xlabel('generation')
	plt.ylabel('-log(likelihood)')
	plt.title(name+' Score')
	plt.savefig(path / f'{name}_rss.png',dpi=100)
	plt.close()

@dataclass
class ExonPositions:
	start: int
	stop: int
	type: str

def get_weight_intervals(introns:list[tuple[int,int]],txend:np.ndarray) -> list[ExonPositions]:
	# Get list of all intervals:
	point_coord = [0] # Coordinate
	point_opens = [ [] ] # Alternatively included intervals starts
	point_closes = [ [] ] # Alternatively inclued interval ends
	
	for i,x in enumerate(introns):
		# First handle 5' end of the intron
		if x[0] in point_coord:
			point_opens[point_coord.index(x[0])].append(i)
		else:
			point_coord.append(x[0])
			point_opens.append([i])
			point_closes.append([])
		# Then handle 3' end
		if x[1] in point_coord:
			point_closes[point_coord.index(x[1])].append(i)
		else:
			point_coord.append(x[1])
			point_opens.append([])
			point_closes.append([i])
	for i in range(len(txend)):
		point_coord.append(txend[i])
		point_opens.append([len(introns)+i])
		point_closes.append([])
		
	# Sort
	idx = np.argsort(point_coord)
	point_coord = [point_coord[i] for i in idx]
	point_opens = [point_opens[i] for i in idx]
	point_closes = [point_closes[i] for i in idx]

	# Find intervals:
	intervals_intronic = []
	intervals_alternative = []
	intervals_exonic = []
	open_intervals = []
	for i in range(len(point_coord)-1):
		# Update intervals:
		for k in point_opens[i]: open_intervals.append(k)
		for k in point_closes[i]: open_intervals.remove(k)

		# Check if interval is intronic:
		if any(x in point_opens[i] for x in point_closes[i+1]):
			intervals_intronic.append(ExonPositions(point_coord[i],point_coord[i+1],'I'))
		elif len(open_intervals) > 0:
			intervals_alternative.append(ExonPositions(point_coord[i],point_coord[i+1],'A'))
		else:
			intervals_exonic.append(ExonPositions(point_coord[i],point_coord[i+1],'C'))
	
	# Reorder to make plots nicer:
	output = intervals_intronic+intervals_alternative+intervals_exonic
	return output

def coverage_plot(gene:GeneData,out_path:Path,parameters:np.ndarray|dict[str,np.ndarray],function_path:Path,delay:int=0,offset:int=5,show_introns:bool=True,bin_size:int=100,resolution:int=400):
	# Create figure axis
	fig, axs = plt.subplots(3,1,sharex=True,figsize=(10,4))

	# Organize bins
	bin_count = len(gene.pro) // bin_size
	n = np.array_split(np.arange(len(gene.pro)),bin_count)
	x = np.array([np.min(i) for i in n])

	# Plot PROseq
	y_pro = np.array([np.sum(gene.pro[i]) for i in n])
	axs[0].bar(x,y_pro,bin_size, align='edge')
	axs[0].set_ylabel('total pro')

	# Plot TTseq
	if isinstance(gene.tt,list): y_tt = np.array([np.average(gene.tt[0][i]) for i in n])
	else :y_tt = np.array([np.average(gene.tt[i]) for i in n])
	axs[1].bar(x,y_tt,bin_size, align='edge')
	axs[1].set_ylabel('avg tt')

	# Remove spines and ticks
	for i in [0,1]:
		axs[i].spines['top'].set_visible(False)
		axs[i].spines['right'].set_visible(False)
		axs[i].tick_params(axis='both', which='both', length=0)

	# Model coverage
	if isinstance(parameters, dict): parameter_dict = parameters
	else: parameter_dict = {"": parameters}
	show_model_labels = len(parameter_dict) > 1
	default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
	if len(default_colors) > 1: model_colors = default_colors[1:]
	elif len(default_colors) == 1: model_colors = default_colors
	else: model_colors = ["k"]

	for idx,(ll,p) in enumerate(parameter_dict.items()):
		intervals,junctions,zero_checkers,cleave = initialize_gene(function_path,gene)
		
		# Calculate positional tau
		t = tau(p,gene.pro,cleave)		

		# Allocate array for model
		model = np.zeros(len(gene.pro))

		g = p[0]
		for x in intervals:
			# Get local variables
			local_v = p[x.v]
			local_c = t[x.critical]

			# Calculate precomputed variables
			vi = x.f_vi(local_v)
			dr = x.f_dr(local_v,vi,local_c)
			
			# Iterate over windows in interval
			for s0,s1 in zip(x.start,x.stop):
				# Model coverage
				model[s0:s1] = x.f_cov(np.arange(s0,s1),t,x.critical,g,local_v,vi,dr,delay,offset)
		plot_label = ll if show_model_labels else None
		axs[1].plot(np.arange(len(model)),model,linewidth=0.8,label=plot_label,color=model_colors[idx % len(model_colors)])
	if show_model_labels:
		axs[1].legend()
	
	# Create labels
	if isinstance(gene.introns,list): introns = [i for i in gene.introns[0].keys()]
	else: introns = [i for i in gene.introns.keys()]
	exon_weight_intervals = get_weight_intervals(introns,gene.cps)
	
	for x in exon_weight_intervals:
		if x.type == 'I':
			axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=1,color='black')
		elif x.type == 'A':
			axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=2,color='grey')
		elif x.type == 'C':
			axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=4,color='silver')
	# Find cleavage sites
	for x in gene.cps:
		axs[-1].plot([x],[0],'r|')
	y_min = -1
	if show_introns:
		# Show splice-sites
		for j in range(len(gene.introns)):
			axs[-1].plot(np.arange(start=introns[j][0],stop=introns[j][1]),(-1*j-2)*np.ones(introns[j][1]-introns[j][0]),color='darkgoldenrod')
		y_min = -2*j-3
	axs[-1].set_ylim(y_min,1)

	# Remove spines and ticks
	axs[-1].spines['top'].set_visible(False)
	axs[-1].spines['right'].set_visible(False)
	axs[-1].spines['left'].set_visible(False)
	axs[-1].tick_params(axis='y', which='both', length=0)
	axs[-1].get_yaxis().set_visible(False)

	# Add x-axis label to the last subplot
	axs[-1].set_xlabel("Distance from TSS")

	# Adjust layout
	plt.tight_layout()
	plt.subplots_adjust(hspace=0.2)

	# Show the plots
	plt.savefig(out_path,dpi=resolution)
	plt.close()

def junctional_plot(gene:GeneData,out_path:Path,parameters:np.ndarray|dict[str,np.ndarray],function_path:Path,delay:int,offset:int,pro_normalize:bool=False,resolution:int=400):
	if isinstance(gene.introns,list): introns = gene.introns[0]
	else: introns = gene.introns

	num_plots = len([i for i in introns.keys()])
	num_rows = 2
	num_cols = (num_plots + num_rows - 1) // num_rows

	# Calculate the figure size based on the number of columns
	fig_width = 4 * num_cols
	fig_height = 10
	fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(fig_width, fig_height))
	if num_cols == 1 or num_rows == 1:
		axes = axes.reshape((num_rows, num_cols))  # Convert to 2D array even if it's 1D

	# Plot state coverage
	for n_plot,(intron,(positions,status)) in enumerate(introns.items()):
		
		# Switch positions to proseq
		if pro_normalize: adjusted_positions = gene.pro[positions]
		else: adjusted_positions = positions
		
		# Gather reads by position.
		norm_positions = [i for i in np.unique(adjusted_positions)]
		counts = np.zeros(len(norm_positions))
		spliced = np.zeros(len(norm_positions))
		for i,j in zip(adjusted_positions,status):
			idx = norm_positions.index(i)
			counts[idx] += 1
			spliced[idx] += j
	
		# Create plots
		row = n_plot // num_cols
		col = n_plot % num_cols
		ax = axes[row, col]
		ax.scatter(norm_positions,spliced/counts,counts**0.5)
		ax.set_title(f'Intron ({intron[0]},{intron[1]})')
		if pro_normalize: ax.set_xlabel('Polymerases from TSS')
		else: ax.set_xlabel('Distance from TSS')
		ax.set_ylabel('Fractional Splicing Status')

	if isinstance(parameters, dict):
		parameter_dict = parameters
	else:
		parameter_dict = {"": parameters}
	show_model_labels = len(parameter_dict) > 1
	default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
	if len(default_colors) > 1: model_colors = default_colors[1:]
	elif len(default_colors) == 1: model_colors = default_colors
	else: model_colors = ["k"]

	# Set up shared parameters
	grouped_introns, basic, cleave = assign_lambdas(gene)

	# Import junctions
	for idx, (ll, param) in enumerate(parameter_dict.items()):
		time2nt = tau(param,gene.pro,np.array(cleave))
		for n_plot,(intron,(positions,_)) in enumerate(introns.items()):
			# Get positions to model
			pos = np.arange(intron[1],max(positions)+1)
			predicted = np.zeros(len(pos))*np.nan

			# Get equations used to solve for each position
			junctions,zerocheck = initialize_junctions(intron,pos,predicted,grouped_introns,basic,cleave)

			# Solve for status
			for jct in junctions:
				# Get local variables
				local_v = param[jct.v]
				local_c = time2nt[jct.critical]

				# Calculate precomputed variables
				vi = jct.f_vi(local_v)
				dr = jct.f_dr(local_v,vi,local_c)
				gj = 1/offset

				# Calculate predicted junctional coverage
				x = jct.f_jct(jct.final,time2nt,jct.critical,gj,local_v,vi,dr,delay,offset)

				# Assign to predicted
				predicted[jct.final-intron[1]] = x
			
			# Switch positions to proseq
			if pro_normalize: adjusted_positions = gene.pro[pos]
			else: adjusted_positions = pos

			# Add predictions to plot
			row = n_plot // num_cols
			col = n_plot % num_cols
			ax = axes[row, col]
			plot_label = ll if show_model_labels else None
			ax.plot(adjusted_positions,predicted,label=plot_label,color=model_colors[idx % len(model_colors)])
	if show_model_labels:
		for n_plot in range(num_plots):
			row = n_plot // num_cols
			col = n_plot % num_cols
			axes[row, col].legend()

	# Remove any empty subplots
	for i in range(num_plots, num_rows * num_cols):
		row = i // num_cols
		col = i % num_cols
		fig.delaxes(axes[row, col])

	plt.tight_layout()
	plt.savefig(out_path,dpi=resolution)
	plt.close()
