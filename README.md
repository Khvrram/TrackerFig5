# 2D Reconstruction from TCluster pre-computed clusters

## To clone, git needs to be installed on your computer (verify with git --version)
git clone https://github.com/Khvrram/TrackerFig5.git

## Using pre-computed clusters from TCluster tree in ROOT file.

## Usage: python thit_reconstruction.py <rootfile> [tree_name]
  rootfile  - path to ROOT file
  tree_name - optional, defaults to TCluster;2

## To install dependencies, run
pip install uproot awkward numpy matplotlib scipy
