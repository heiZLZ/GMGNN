## Financial Time Series Prediction with Gated Multiplex Graph Neural Network

#### GMGNN Model Architecture

![GMGNN](./figure/modelfig1.jpg)

#### Directory Structure

- data: Dataset folder containing fundamental data, technical indicators, adjacency matrices, and news text data for different stock markets
    - olddata: Original/raw data
    - newdata: Processed data
    - dataprocess.ipynb: Data preprocessing notebook
- model: Implementation folder for the GMGNN model
    - layers.py: Implementation of core components of GAT-EI, specifically the GATConvWithEdgeInteraction class and related modules
    - models.py: Implementation of the GMGNN model, specifically the MultiGraphGAT class
- save_models: Folder for storing models and results, pre-trained models (`best` and `last`) are provided
- utils: Utility functions
- train.py: Training script
- test_all.py: Testing script
- trade.ipynb: Notebook for backtesting and performance evaluation

Model Training and Evaluation

- Training
```
python train.py
```

- Testing
```
python test_all.py
```

#### Required Third-Party Packages

```
pytorch
torch_geometric
pandas
numpy
scipy
sklearn
```




