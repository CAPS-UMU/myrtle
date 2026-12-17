# myrtle graphing scripts

We document the current workflow for graphing timed and untimed (only analyzed) data together. It is messy. We document it as the first step in simplifying the graphing and tile curation process.

## current workflow

Two commands are entered manually:

```
python3 graph.py output="compare-mnk2"
python comparison_plot_w_latex.py 
```

However, `graph.py` calls a bunch of scripts which call functions...

### 1. `graph.py`

Invoke the script two ways:

````
python3 graph.py user="hoppip" fresh-ana output="hoodle"
python3 graph.py output="compare-mnk2"
````

- `user` defaults to "emily"
-  `fresh-ana` is absent by default
  - when present, it pulls analyzed search space files from myrtle's default output directory `myrtle/out`. fresh-ana does not actually query myrtle. It assumes myrtle was freshly queried and that its fresh analysis files are stored in its default output directory. 
  - Omitting `fresh-ana` pulls analyzed search space files from the corresponding `myrtle/sensitivity-analysis` directory 

The script does the following:

1. generates an input file `experiment-inputs.input` using the list of experiments hard-coded near the top of the file
   - search space files are ordered "timed", "pruned", "full"
   - **"pruned" and "full" both get the same path** to the full analyzed search space
   - **sets beta=0**
2. calls `graph-exp-data-beta.sh` with input file `experiment-inputs.input`

### 2. `graph-exp-data-beta.sh`

Invoke the script with

```
bash graph-exp-data-beta.sh experiment-inputs.input output-directory-path
```

The script does the following:

- calls `graph-full-timed-pruned.py` for each line of the input file (each line corresponds to one experiment)
- saves the html webpage for each experiment in `output-directory-path`
- generates a landing page `index.html` inside the `output-directory-path` with a table of contents linked to all experiments
- generates a dummy `overview.html` page inside the `output-directory-path`

### 3. `graph-full-timed-pruned.py`

Invoke the script with

```
python3 graph-full-timed-pruned.py timed.csv pruned.csv full.csv webpage-title outputFilenameNoHTMLExt
```

Note that it takes in search space CSVs in order "timed", "pruned", "full", despite the name of the function.

The script does the following:

- checks for a "timeout" row in the timed csv (checks for "FakeNN JSON Name" == "timeout"). If it finds it, sets the "Global Sim E2E_dma" and "dma" fields of rows currently set with -1 to the timeout value from the timeout row. Otherwise, timeout field in all rows is set to False.
- assigns an "absoluteRank" to each row of the "timed" search space. Rank \#1 is the fastest.
- adds derived features (`addExtras` from `addExtraMetrics.py`) to the "pruned" search space (these are old - do we still need these features?)
- adds all analytical columns to the "timed" search space (now "timed" and "pruned" both have the derived features from `addExtras`)
- generates an html webpage for the experiment using `visualizePruning` from `visualizer.py`

### 4. `visualizePruning` from `visualizer.py`

Invoke with

```
html = viz.visualizePruning(df_timed_ann, df_ann, df_full, titleOfWebpage)
```

The script does the following:

- annotates `df_timed_ann` and `df_ann` with even more derived features, this time from `TSA.TSA_C_Remainder.annotate_w_derived_features`
- gives the "full" search space fake timing information to facilitate graphing along with time points
- saves the "timed", "pruned", and "full" search spaces with their expanded annotations in `out/expandedAnns`
- calls `curate` from `curate.py` to get some graphs of intermediate steps and accompanying table visualization
- wraps the table from `curate` in html to produce a webpage

### 5. `curate` from `curate.py` 

Invoke with

```
TSS.curate(timed,analyzed,full)
```

The script does the following:

- Generates dataframes for the best or tied-for-best tiling schemes for multiple pruning/selection methods, including myrtle pruning/selection
- Provided they are all timed, saves the best or tied-for-best tiling schemes for all methods in a single csv in `myrtle/tile_selection/out` called `MxNxKw-sel-method-comparison`
- Exports methodology stats unused for graphing in `myrtle/tile_selection/out`
- includes logic for exporting untimed, tied points for each method separately, but this logic is commented out
- returns a dummy graph and empty table for the experiment webpage

### 6. `comparison_plot_w_latex.py`

Invoke with

```
python comparison_plot_w_latex.py 
```

- This script has the names of each MxNxK experiment hardcoded near the top of the file
- This script takes all graphing data directly from `myrtle/tile_selection/out`. It throws an error when a file it expects to find is missing.
- This script exports all graphs as overleaf-ready PDF files to `scripts/out`

## Problems to resolve

0. we have no regression tests anywhere. set up regression tests so as I implement the following changes, I can make sure I'm not breaking anything!

1. is `addExtras` annotation necessary? If not, remove. If yes, combine with `annotate_w_derived_features`.
2. change function `annotate_w_derived_features` to a method of myrtle's TileSizeAnalyzer
3. separate curation logic from graphing data logic - specifically, add toggles so 
   - curation by default just returns the selected tiling schemes (and save them as ties to its output directory) and does not worry about methodology stats, nor intermediate graphs
   - when pruning-steps is set, shows intermediate pruning steps as interactive graphs
   - when selection-viz is set, shows table with or without the toggles for pruning

4. don't set beta to zero by default!!!
5. the file paths inside sensitivity analysis are kind of unclear. what we really want is folders for timed, analyzed-pruned, analyzed-full-cached-local
6. the output of invoking myrtle should call `curate` from `curate.py`