# CellStream (Dynamical Optimal Transport Informed Embeddings for Reconstructing Cellular Trajectories from Snapshots Data)
CellStream: a novel deep learning framework that jointly learns embedding and cellular dynamics from single-cell snapshot data by integrating an autoencoder with unbalanced dynamical optimal transport.

![brief introduction of CellStream](./CellStream.png)

## Description
CellStream is a deep learning framework that generates dynamics-informed embeddings based on unbalanced dynamical OT for time-series single-cell snapshot data. CellStream embeddings can robustly capture temporal developmental processes while maintaining high consistency with the underlying data manifold.

## Requirements
The training framework is implemented in PyTorch and Neural ODEs. The required packages are listed:
* pytorch 2.3.1
* [torchdiffeq](https://github.com/rtqichen/torchdiffeq) 0.2.3
* scikit-learn 1.4.2
* umap-learn 0.5.7
* pot 0.9.4
* dcor 0.6
* numpy 1.26.4
* matplotlib 3.8.4


## Contents

* `CellStream/` contains the python code for the package.
* `data/` contains four preprocessed datasets used in the paper, including one simulated data and three real time-series scRNA-seq data: 
Epithelial-to-mesenchymal Transition (EMT) dataset ([Cook, David P., and Barbara C. Vanderhyden. "Context specificity of the EMT transcriptional response." Nature communications 11.1 (2020): 1-9.](https://www.nature.com/articles/s41467-020-16066-2)), 
Induced Pluripotent Stem Cells (iPSC) dataset ([Bargaje, Rhishikesh, et al. "Cell population structure prior to bifurcation predicts efficiency of directed differentiation in human induced pluripotent cells." Proceedings of the National Academy of Sciences 114.9 (2017): 2271-2276.](https://www.pnas.org/doi/abs/10.1073/pnas.1621412114)) and 
mouse organogenesis spatiotemporal transcriptomic atlas (MOSTA) dataset ([Chen, Ao, et al. "Spatiotemporal transcriptomic atlas of mouse organogenesis using DNA nanoball-patterned arrays." Cell 185.10 (2022): 1777-1792.](https://www.cell.com/cell/fulltext/S0092-86742200399-3)).
* `notebooks/` contains tutorial notebooks.
* `params/` contains parameters obtained from previous training sessions.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.