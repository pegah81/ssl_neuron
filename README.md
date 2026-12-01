# Self-supervised Representation Learning for Neuronal Morphologies

This repository contains code to the paper [Self-Supervised Graph Representation Learning for Neuronal Morphologies](https://openreview.net/forum?id=ThhMzfrd6r) by M.A. Weis, L. Hansel, T. Lüddecke and A.S. Ecker (2023).


## System Requirements
### Hardware requirements
The training of GraphDINO requires a GPU. All trainings for the publication were performed on a NVIDIA Quadro RTX 5000 single GPU. Training on the neuronal BBP dataset ran for approximately 10 hours for 100,000 training iterations.

### Software requirements
#### OS Requirements
The code was developed and tested on Linux (Ubuntu 16.04).

#### Python Dependencies
The Python Dependencies are specified in [setup.py](https://github.com/marissaweis/ssl_neuron/blob/main/setup.py).


## Installation
```
python3 setup.py install
```


## Data

Extract data using the [Allen Software Development Kit](http://alleninstitute.github.io/AllenSDK/cell_types.html). See [demo notebook](http://alleninstitute.github.io/AllenSDK/_static/examples/nb/cell_types.html#Cell-Morphology-Reconstructions) on how to use the Allen Cell Types Database.

See [extract_allen_data.ipynb](https://github.com/marissaweis/ssl_neuron/blob/main/ssl_neuron/data/extract_allen_data.ipynb) for data preprocessing.

See [Data README](https://github.com/marissaweis/ssl_neuron/tree/main/ssl_neuron/data#readme) for instructions on how to use GraphDINO with your custom dataset.

## Training
Start training GraphDINO from scratch on ABA dataset:
```
python3 ssl_neuron/main.py --config=ssl_neuron/configs/config.json
```

The training code will write checkpoint files of the model weights to the checkpoint directory specified in the config file.

### Training on local structure

`ssl_neuron/configs/local.json` trains the same GraphDINO encoder on soma-centered XYZ crops. For each cell, the loader reads the stored XYZ node positions and selects nodes whose Euclidean distance from node 0 (the soma) is at most `local_crop_radius` microns. This makes a sphere centered on the soma. Edges are kept only when both endpoint nodes are in the crop, so the resulting graph is the part of the original graph inside that sphere.

The crop always includes the soma. If it contains more than `n_nodes` nodes, it first removes up to `n_drop_branch` terminal branches using the same branch-removal method as the global dataset. If it is still too large, it uses the same `subsample_graph` method, which removes leaves and contracts degree-two paths while protecting the soma. If the crop has fewer nodes, it pads the feature and adjacency arrays with zeros and marks those slots invalid; the model ignores them. Two crops are sampled independently for the self-supervised training views, then the existing position augmentations are applied. The current config uses 200 slots and `local_crop_radius: 100` (a 100-micron sphere radius).

The `mean_norm_train` and `std_norm_train` settings are the training-set mean and standard deviation for the fourth node feature (radius). They were carried over from `trial4s` so the local model receives radius values on the same scale as the global model. They do not control the XYZ crop. If `feat_dim` is 3, these radius settings are unused.

Set `center_z_on_soma` to `true` in the local config to subtract the soma's Z coordinate from every cropped node before it is returned to the model. The default `false` preserves the stored Z coordinates.

Start training with:

```
python3 ssl_neuron/main.py --config=ssl_neuron/configs/local.json
```

For a combined representation, pass the global and local encoder embeddings to `LocalGlobalFusion` in `ssl_neuron.graphdino`.


## Demos
For examples on how to load the data, train the model and perform inference with a pretrained model, see Jupyter notebooks in the [demos folder](https://github.com/marissaweis/ssl_neuron/tree/main/ssl_neuron/demos).


## Citation

If you use this repository in your research, please cite:
```
@article{Weis2023,
      title={Self-Supervised Graph Representation Learning for Neuronal Morphologies},
      author={Marissa A. Weis and Laura Hansel and Timo L{\"u}ddecke and Alexander S. Ecker},
      journal={Transactions on Machine Learning Research},
      issn={2835-8856},
      year={2023}
}
```


## License
This project is covered under the MIT License.
