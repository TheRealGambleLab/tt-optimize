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

def evolutionPlot(param:ParameterEvolution,path:Path,name:str,n_introns:int,n_cps:int) -> None:
	# Assume path is a pathlib Path.
	param.concat()
	if type(param.parameters) != np.ndarray:
		raise Exception('ParameterEvolution.parameters is not a numpy array after concatenation')

	# Plot G, elongation rate, and cleavage rates separately from introns.
	plt.figure(figsize=(4,3))
	plt.plot(param.gen,param.parameters[:,0],'.',label='G',markersize=1,rasterized=True,markeredgecolor='none')
	for i in range(n_cps):
		parameter_idx = 1+n_introns+i
		plt.plot(param.gen,param.parameters[:,parameter_idx],'.',label=f'Cleavage {i+1}',markersize=1,rasterized=True,markeredgecolor='none')
	plt.plot(param.gen,param.parameters[:,-1],'.',label='Elongation Rate',markersize=2,rasterized=True,markeredgecolor='none')
	plt.yscale('log')
	plt.xlabel('Generation')
	plt.ylabel('Parameter Value')
	plt.title(f'{name} Parameters')
	plt.legend(loc='lower left',markerscale=5)
	plt.tight_layout()
	plt.savefig(path/'parameters.pdf',dpi=400)
	plt.close()

	# Plot up to five intron half-lives per figure.
	for figure_idx,intron_start in enumerate(range(0,n_introns,5),start=1):
		plt.figure(figsize=(4,3))
		for intron_idx in range(intron_start,min(intron_start+5,n_introns)):
			half_life = np.log(2)/param.parameters[:,intron_idx+1]
			plt.plot(param.gen,half_life,'.',label=f'Intron {intron_idx+1}',markersize=2,rasterized=True,markeredgecolor='none')
		plt.yscale('log')
		plt.ylim(10**-1,10**2)
		plt.xlabel('Generation')
		plt.ylabel('Intron Half-Life (minutes)')
		plt.title(f'{name} Introns')
		plt.legend(loc='lower right',markerscale=7)
		plt.tight_layout()
		plt.savefig(path/f'introns_{figure_idx}.pdf',dpi=400)
		plt.close()

	# Plot negative log-likelihood scores.
	plt.figure(figsize=(4,3))
	plt.plot(param.gen,param.scores,'.',markersize=2,rasterized=True,markeredgecolor='none')
	plt.yscale('log')
	minimum_score = np.min(param.scores)*0.9
	plt.ylim(minimum_score,10*minimum_score)
	plt.xlabel('Generation')
	plt.ylabel('Negative Log-Likelihood')
	plt.title(name+' Likelihood')
	plt.tight_layout()
	plt.savefig(path/f'likelihood.pdf',dpi=400)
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

def coverage_plot(gene:GeneData,out_path:Path,parameters:np.ndarray|dict[str,np.ndarray],function_path:Path,offset:float|list[float]=5,spliceout_distance:int=200,scale_factor:float|list[float]=1.0,show_introns:bool=False,bin_size:int=200,resolution:int=400):
	if isinstance(offset,list): offset = offset[0]
	if isinstance(scale_factor,list): scale_factor = scale_factor[0]
	if bin_size < 1:
		raise ValueError('bin_size must be positive')

	# Use model critical points as bin boundaries so that every exon, intron,
	# and alternative interval starts with a fresh bin.
	intervals,junctions,zero_checkers,cleave = initialize_gene(function_path,gene,spliceout_distance)
	critical_points = {0,len(gene.pro)}
	for interval in intervals:
		critical_points.update(int(point) for point in interval.critical if 0 < point < len(gene.pro))
	boundaries = sorted(critical_points)
	bins = []
	for start,stop in zip(boundaries[:-1],boundaries[1:]):
		for bin_start in range(start,stop,bin_size):
			bins.append(np.arange(bin_start,min(bin_start+bin_size,stop)))
	x = np.array([bin_values[0] for bin_values in bins])
	bin_widths = np.array([len(bin_values) for bin_values in bins])

	# Plot PROseq
	y_pro = np.array([np.average(gene.pro[bin_values]) for bin_values in bins])
	pro_peak = float(np.max(y_pro))
	# Set the lower range from coverage after the promoter-proximal window.
	downstream_pro = y_pro[x >= 200]
	pro_background = float(np.max(downstream_pro)) if len(downstream_pro) else 0.0
	show_pro_break = pro_peak > 2*pro_background and pro_background > 0

	if show_pro_break:
		fig = plt.figure(figsize=(8,2))
		grid = fig.add_gridspec(4,1,height_ratios=[1,1,2,0.5],hspace=0.15)
		pro_upper = fig.add_subplot(grid[0])
		pro_lower = fig.add_subplot(grid[1],sharex=pro_upper)
		tt_axis = fig.add_subplot(grid[2],sharex=pro_upper)
		structure_axis = fig.add_subplot(grid[3],sharex=pro_upper)
		for axis in (pro_upper,pro_lower):
			axis.bar(x,y_pro,bin_widths,align='edge')
		pro_lower.set_ylim(0,1.1*pro_background)
		pro_upper.set_ylim(max(1.2*pro_background,0.8*pro_peak),1.05*pro_peak)
		pro_upper.spines['bottom'].set_visible(False)
		pro_lower.spines['top'].set_visible(False)
		pro_upper.tick_params(axis='x',bottom=False,labelbottom=False)
		d = 0.012
		pro_upper.plot((-d,+d),(-d,+d),transform=pro_upper.transAxes,color='k',clip_on=False)
		pro_lower.plot((-d,+d),(1-d,1+d),transform=pro_lower.transAxes,color='k',clip_on=False)
	else:
		fig, (pro_lower,tt_axis,structure_axis) = plt.subplots(3,1,sharex=True,figsize=(10,4))
		pro_lower.bar(x,y_pro,bin_widths,align='edge')
		pro_lower.set_ylabel('PRO-seq\nfragments/nt')
		pro_upper = None

	# Plot TTseq
	if isinstance(gene.tt,list): y_tt = np.array([np.average(gene.tt[0][bin_values]) for bin_values in bins])
	else: y_tt = np.array([np.average(gene.tt[bin_values]) for bin_values in bins])
	tt_axis.bar(x,y_tt,bin_widths,align='edge')
	if pro_upper is None:
		tt_axis.set_ylabel('TT-seq\nfragments/nt',labelpad=0)

	# Remove spines and ticks
	for axis in (pro_lower,tt_axis):
		axis.spines['top'].set_visible(False)
		axis.spines['right'].set_visible(False)
		axis.tick_params(axis='both',which='both',length=0)
		axis.tick_params(axis='x',labelbottom=False)
	if pro_upper is not None:
		pro_upper.spines['top'].set_visible(False)
		pro_upper.spines['right'].set_visible(False)
		pro_upper.tick_params(axis='y',which='both',length=0)

	# Model coverage
	if isinstance(parameters, dict): parameter_dict = parameters
	else: parameter_dict = {"": parameters}
	show_model_labels = len(parameter_dict) > 1
	default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
	model_colors = ["black"] + default_colors

	for idx,(ll,p) in enumerate(parameter_dict.items()):
		# Calculate positional tau
		t = tau(p,gene.pro,cleave)		

		# Allocate array for model
		model = np.zeros(len(gene.pro))

		g = p[0]*scale_factor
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
				model[s0:s1] = x.f_cov(np.arange(s0,s1),t,x.critical,g,local_v,vi,dr,offset)
		plot_label = ll if show_model_labels else None
		tt_axis.plot(np.arange(len(model)),model,linewidth=1.5,label=plot_label,color=model_colors[idx % len(model_colors)])
	if show_model_labels:
		tt_axis.legend()
	
	# Create labels
	if isinstance(gene.introns,list): introns = [i for i in gene.introns[0].keys()]
	else: introns = [i for i in gene.introns.keys()]
	exon_weight_intervals = get_weight_intervals(introns,gene.cps)
	
	for x in exon_weight_intervals:
		if x.type == 'I':
			structure_axis.plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=1,color='black')
		elif x.type == 'A':
			structure_axis.plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=2,color='grey')
		elif x.type == 'C':
			structure_axis.plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=4,color='silver')
	# Find cleavage sites
	for x in gene.cps:
		structure_axis.plot([x],[0],'r|')
	y_min = -1
	if show_introns:
		# Show splice-sites
		for j in range(len(gene.introns)):
			structure_axis.plot(np.arange(start=introns[j][0],stop=introns[j][1]),(-1*j-2)*np.ones(introns[j][1]-introns[j][0]),color='darkgoldenrod')
		y_min = -2*j-3
	structure_axis.set_ylim(y_min,1)

	# Remove spines and ticks
	structure_axis.spines['top'].set_visible(False)
	structure_axis.spines['right'].set_visible(False)
	structure_axis.spines['left'].set_visible(False)
	structure_axis.tick_params(axis='y',which='both',length=0)
	structure_axis.get_yaxis().set_visible(False)

	# Add x-axis label to the last subplot
	structure_axis.set_xlabel("Distance from TSS")

	# The broken PRO axis shares x-limits across a GridSpec, which is not
	# compatible with tight_layout. Use fixed spacing to avoid layout warnings.
	fig.subplots_adjust(left=0.07,right=0.98,top=0.95,bottom=0.21,hspace=0.2)
	if pro_upper is not None:
		label_x = pro_lower.get_position().x0-0.035
		pro_label_y = (pro_lower.get_position().y0+pro_upper.get_position().y1)/2
		tt_label_y = (tt_axis.get_position().y0+tt_axis.get_position().y1)/2
		fig.text(label_x,pro_label_y,'PRO-seq',ha='center',va='center',rotation='vertical')
		fig.text(label_x,tt_label_y,'TT-seq',ha='center',va='center',rotation='vertical')

	# Show the plots
	plt.savefig(out_path,dpi=resolution)
	plt.close()

def junctional_plot(gene:GeneData,out_path:Path,parameters:np.ndarray|dict[str,np.ndarray],function_path:Path,offset:float|list[float],spliceout_distance:int,pro_normalize:bool=False,resolution:int=400):
	if isinstance(offset,list): offset = offset[0]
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
	model_colors = ["black"] + default_colors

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
			junctions,zerocheck = initialize_junctions(intron,pos,predicted,grouped_introns,basic,cleave,spliceout_distance)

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
				x = jct.f_jct(jct.final,time2nt,jct.critical,gj,local_v,vi,dr,offset,spliceout_distance)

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
