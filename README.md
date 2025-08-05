# CellStream (Dynamical Optimal Transport Informed Embeddings for Reconstructing Cellular Trajectories from Snapshots Data)
CellStream: a novel deep learning framework that jointly learns embedding and cellular dynamics from single-cell snapshot data by integrating an autoencoder with unbalanced dynamical optimal transport.

![brief introduction of CellStream](./CellStream.png)

## Description
CellStream is a deep learning framework that generates dynamics-informed embeddings based on unbalanced dynamical OT for time-series single-cell snapshot data. CellStream embeddings can robustly capture temporal developmental processes while maintaining high consistency with the underlying data manifold.

## Require
torch  
numpy  
matplotlib  
scikit-learn  
pot  
torchdiffeq  
umap-learn  
dcor  

## Contents

* `CellStream/` contains the python code for the package
* `data/` contains four real datasets, used in the paper, including the simulated data and 3 real time-series scRNA-seq data,Epithelial-to-mesenchymal Transition (EMT) dataset, Induced Pluripotent Stem Cells (iPSC) dataset and mouse organogenesis spatiotemporal transcriptomic atlas (MOSTA) dataset.
* `notebooks/` contains tutorial notebooks
* `params/` contains parameters obtained from previous training sessions

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.