import torch
import pickle
import json
import numpy as np
from tqdm import tqdm
from pathlib import Path
from torch.multiprocessing import Manager
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from ssl_neuron.utils import subsample_graph, rotate_graph, jitter_node_pos, translate_soma_pos, scale_hull, get_leaf_branch_nodes, compute_node_distances, drop_random_branch, remap_neighbors, neighbors_to_adjacency_torch, adjacency_to_neighbors, BalancedSampler
from torch.utils.data import WeightedRandomSampler, Sampler


def _input_feature_indices(data_config):
    """Return source columns in the order expected by the model."""
    if data_config.get('include_z', True):
        return list(range(data_config['feat_dim']))
    # Keep XY and the source radius column, skipping Z entirely.
    return [0, 1, 3]

class GraphDataset(Dataset):
    """ Dataset of neuronal graphs.

    Neuronal graphs are assumed to be soma-centered (i.e. soma node
    position is (0, 0, 0) and axons have been removed. Node positions
    are assumed to be in microns and y-axis is orthogonal to the pia.
    """
    def __init__(self, config, mode='train', inference=False):

        self.config = config
        self.mode = mode
        self.inference = inference
        data_path = config['data']['path']

        # Augmentation parameters.
        self.jitter_var = config['data']['jitter_var']
        self.rotation_axis = config['data']['rotation_axis']
        self.n_drop_branch = config['data']['n_drop_branch']
        self.translate_var = config['data']['translate_var']
        self.hull_scale_range = config['data'].get('hull_scale_range', (0.0, 0.0))
        self.n_nodes = config['data']['n_nodes']
        self.feature_indices = _input_feature_indices(config['data'])
        self.include_z = config['data'].get('include_z', True)
        self.radius_index = self.feature_indices.index(3) if 3 in self.feature_indices else None

        data_path = config['data']['path']

        cell_meta = pd.read_csv(Path(data_path, 'merged_features.csv'))

        subtype_by_cell_id = dict(
            zip(cell_meta['cell'].astype(np.str_), cell_meta['celltype_final'])
        )
        
        # Load cell ids.
        cell_ids = list(np.load(Path(data_path, f'{mode}_ids.npy')))

        feature_files = [
            Path(data_path, 'skeletons', str(cell_id), 'features.npy')
            for cell_id in cell_ids
        ]
        sample_file = next((path for path in feature_files if path.exists()), None)
        if sample_file is None:
            raise FileNotFoundError(f'No feature files found for {mode} split')

        self.feature_dim = config['data']['feat_dim']
        available_features = np.load(sample_file, mmap_mode='r').shape[1]
        if available_features < max(self.feature_indices) + 1:
            raise ValueError(
                f'Config asks for {self.feature_dim} features, but {sample_file} '
                f'has only {available_features}'
            )

        self.radius_mean = None
        self.radius_std = None
        if self.radius_index is not None:
            mean = config['data'].get('mean_norm_train')
            std = config['data'].get('std_norm_train')

            if mode == 'train' or mean is None or std is None:
                train_ids = np.load(Path(data_path, 'train_ids.npy')).astype(str)
                radius_sum = 0.0
                radius_sq_sum = 0.0
                radius_count = 0
                for cell_id in train_ids:
                    path = Path(data_path, 'skeletons', str(cell_id), 'features.npy')
                    if not path.exists():
                        continue
                    radii = np.asarray(np.load(path, mmap_mode='r')[:, 3], dtype=np.float64)
                    radius_sum += radii.sum()
                    radius_sq_sum += np.square(radii).sum()
                    radius_count += radii.size

                mean = radius_sum / radius_count
                variance = max(radius_sq_sum / radius_count - mean ** 2, 0.0)
                std = np.sqrt(variance)
                if std == 0:
                    std = 1.0

                config['data']['mean_norm_train'] = float(mean)
                config['data']['std_norm_train'] = float(std)

            self.radius_mean = float(mean)
            self.radius_std = float(std)


        # Load graphs.
        self.manager = Manager()
        self.cells = self.manager.dict()
        count = 0
        for cell_id in tqdm(cell_ids):
            # Adapt for datasets where this is not true.
            soma_id = 0

            source_features = np.load(Path(data_path, 'skeletons', str(cell_id), 'features.npy'))
            if source_features.ndim != 2 or source_features.shape[1] < max(self.feature_indices) + 1:
                raise ValueError(
                    f'Expected source feature columns {self.feature_indices} for cell {cell_id}, '
                    f'got shape {source_features.shape}'
                )
            features = source_features[:, self.feature_indices].copy()
            if self.radius_index is not None:
                features[:, self.radius_index] = (
                    features[:, self.radius_index] - self.radius_mean
                ) / self.radius_std
            original_n_nodes = len(features)
            with open(Path(data_path, 'skeletons', str(cell_id), 'neighbors.pkl'), 'rb') as f:
                neighbors = pickle.load(f)

            assert len(features) == len(neighbors)

            if len(features) >= self.n_nodes or self.inference:
                
                # Subsample graphs for faster processing during training.
                neighbors, not_deleted = subsample_graph(neighbors=neighbors, 
                                                         not_deleted=set(range(len(neighbors))), 
                                                         keep_nodes=config['data']['cache_nodes'], 
                                                         protected=[soma_id])
                # Remap neighbor indices to 0..999.
                neighbors, subsampled2new = remap_neighbors(neighbors)
                soma_id = subsampled2new[soma_id]

                # Keep all node features; positional encodings use the graph.
                features = features[
                    list(subsampled2new.keys()), :
                ]

                leaf_branch_nodes = get_leaf_branch_nodes(neighbors)
                # Using the distances we can infer the direction of an edge.
                distances = compute_node_distances(soma_id, neighbors)

                item = {
                    'cell_id': cell_id,
                    'subtype': subtype_by_cell_id[cell_id],
                    'features': features, 
                    'neighbors': neighbors,
                    'distances': distances,
                    'soma_id': soma_id,
                    'leaf_branch_nodes': leaf_branch_nodes,
                    'original_n_nodes': original_n_nodes
                }

                self.cells[count] = item
                count += 1

        # normalize cell counts
        original_counts = [
            item['original_n_nodes']
            for item in self.cells.values()
        ]

        self.log_n_min = np.log1p(min(original_counts))
        self.log_n_max = np.log1p(max(original_counts))

        self.num_samples = len(self.cells)
        self.sampling_labels = [
            self.cells[i]['subtype']
            for i in range(self.num_samples)
        ]

    def _normalize_node_count(self, n):
        log_n = np.log1p(n)

        return (log_n - self.log_n_min) / (
            self.log_n_max - self.log_n_min + 1e-8
        )

    def __len__(self):
        return self.num_samples

    def _delete_subbranch(self, neighbors, soma_id, distances, leaf_branch_nodes):

        leaf_branch_nodes = set(leaf_branch_nodes)
        not_deleted = set(range(len(neighbors))) 
        for i in range(self.n_drop_branch):
            neighbors, drop_nodes = drop_random_branch(leaf_branch_nodes, neighbors, distances, keep_nodes=self.n_nodes)
            not_deleted -= drop_nodes
            leaf_branch_nodes -= drop_nodes
            
            if len(leaf_branch_nodes) == 0:
                break

        return not_deleted

    def _reduce_nodes(self, neighbors, soma_id, distances, leaf_branch_nodes):
        neighbors2 = {k: set(v) for k, v in neighbors.items()}

        # Delete random branches.
        not_deleted = self._delete_subbranch(neighbors2, soma_id, distances, leaf_branch_nodes)

        # Subsample graphs to fixed number of nodes.
        protected = soma_id if isinstance(soma_id, (list, tuple, set)) else [soma_id]
        neighbors2, not_deleted = subsample_graph(neighbors=neighbors2, not_deleted=not_deleted, keep_nodes=self.n_nodes, protected=protected)

        # Compute new adjacency matrix.
        adj_matrix = neighbors_to_adjacency_torch(neighbors2, not_deleted)
        assert adj_matrix.shape == (self.n_nodes, self.n_nodes), '{} {}'.format(adj_matrix.shape)
        
        return neighbors2, adj_matrix, not_deleted
    
    
    def _augment_node_position(self, features):
        if not self.include_z:
            if self.rotation_axis == 'z':
                angle = np.random.uniform(0, 2 * np.pi)
                c, s = np.cos(angle), np.sin(angle)
                features[:, :2] = features[:, :2] @ np.array([[c, s], [-s, c]])
            features[:, :2] += np.random.randn(*features[:, :2].shape) * np.asarray(self.jitter_var[:2])
            features[:, :2] += np.random.randn(1, 2) * np.asarray(self.translate_var[:2])
            return features
        # Extract positional features (xyz-position).
        pos = features[:, :3]

        # Rotate (random 3D rotation or rotation around specific axis).
        rot_pos = rotate_graph(pos, axis=self.rotation_axis)

        # Randomly jitter node position.
        jittered_pos = jitter_node_pos(rot_pos, scale=self.jitter_var)
        
        # Translate neuron position as a whole.
        jittered_pos = translate_soma_pos(jittered_pos, scale=self.translate_var)

        # Randomly scale the XY hull slightly inward or outward.
        # jittered_pos = scale_hull(jittered_pos, scale_range=self.hull_scale_range)
        
        features[:, :3] = jittered_pos

        return features
    

    def _augment(self, cell):

        features = cell['features']
        neighbors = cell['neighbors']
        distances = cell['distances']

        # Reduce nodes to N == n_nodes via subgraph deletion and subsampling.
        neighbors2, adj_matrix, not_deleted = self._reduce_nodes(neighbors, [int(cell['soma_id'])], distances, cell['leaf_branch_nodes'])

        # Extract features of remaining nodes.
        new_features = features[not_deleted].copy()
       
        # Augment node position via rotation and jittering.
        new_features = self._augment_node_position(new_features)

        return new_features, adj_matrix
    
    def __getsingleitem__(self, index): 
        cell = self.cells[index]

        features = cell['features']
        neighbors = cell['neighbors']
        distances = cell['distances']
        neighbors2, adj_matrix, not_deleted = self._reduce_nodes(neighbors, [int(cell['soma_id'])], distances, cell['leaf_branch_nodes'])
        new_features = features[not_deleted].copy()

        return new_features, adj_matrix, cell['cell_id']
    
    
    def __getitem__(self, index): 
        cell = self.cells[index]

        # Compute two different views through augmentations.
        features1, adj_matrix1 = self._augment(cell)
        features2, adj_matrix2 = self._augment(cell)

        return features1, features2, adj_matrix1, adj_matrix2

    def get_cell_by_id(self, cell_id):
        for idx, cell in self.cells.items():
            if str(cell['cell_id']) == str(cell_id):
                return cell

        raise KeyError(f"Cell ID {cell_id} not found")

    def get_augmented_cell_by_id(self, cell_id):
        for idx, cell in self.cells.items():
            if str(cell['cell_id']) == str(cell_id):
                features, adj_matrix = self._augment(cell)
                cell['features'] = features
                cell['neighbors'] = adjacency_to_neighbors(adj_matrix.numpy())
                cell['adj_matrix'] = adj_matrix
                return cell

        raise KeyError(f"Cell ID {cell_id} not found")
    

class LocalGraphDataset(Dataset):
    """Soma-centered XYZ crops padded to a fixed number of nodes."""
    def __init__(self, config, mode='train', cell_ids=None):
        data = config['data']
        data_path = Path(data['path'])
        self.n_nodes = data.get('n_nodes', 200)
        self.n_drop_branch = data.get('n_drop_branch', 0)
        crop_radius = data['local_crop_radius']
        feature_dim = data['feat_dim']
        feature_indices = _input_feature_indices(data)
        self.feature_indices = feature_indices
        self.include_z = data.get('include_z', True)
        radius_index = feature_indices.index(3) if 3 in feature_indices else None
        self.jitter_var = data.get('jitter_var', [0, 0, 0])
        self.rotation_axis = data.get('rotation_axis')
        self.translate_var = data.get('translate_var', [0, 0, 0])
        self.center_z_on_soma = data.get('center_z_on_soma', False)

        split_ids = np.load(data_path / f'{mode}_ids.npy').astype(str)
        if cell_ids is not None:
            requested_ids = {str(cell_id) for cell_id in cell_ids}
            split_ids = [cell_id for cell_id in split_ids if cell_id in requested_ids]

        self.cells = []
        for cell_id in split_ids:
            cell_id = str(cell_id)
            folder = data_path / 'skeletons' / cell_id
            source_features = np.load(folder / 'features.npy')
            features = source_features[:, feature_indices].copy()
            if radius_index is not None and 'mean_norm_train' in data:
                features[:, radius_index] = (features[:, radius_index] - data['mean_norm_train']) / data['std_norm_train']
            with open(folder / 'neighbors.pkl', 'rb') as graph_file:
                neighbors = pickle.load(graph_file)
            # The stored graphs are soma-centered and use node zero for the soma.
            distance_from_soma = np.linalg.norm(features[:, :2] - features[0, :2], axis=1) if not data.get('include_z', True) else np.linalg.norm(features[:, :3] - features[0, :3], axis=1)
            inside = distance_from_soma <= crop_radius
            inside[0] = True
            nodes = np.flatnonzero(inside)
            self.cells.append((features, neighbors, nodes, cell_id))

    def __len__(self):
        return len(self.cells)

    def _crop(self, cell):
        features, neighbors, nodes, _ = cell
        old_to_crop = {old: new for new, old in enumerate(nodes)}
        crop_neighbors = {
            new: {old_to_crop[n] for n in neighbors[old] if n in old_to_crop}
            for new, old in enumerate(nodes)
        }

        # Keep the crop portion connected to the soma before distance-based pruning.
        soma_component = set()
        stack = [0]
        while stack:
            node = stack.pop()
            if node in soma_component:
                continue
            soma_component.add(node)
            stack.extend(crop_neighbors[node] - soma_component)

        kept_crop_nodes = sorted(soma_component)
        crop_to_kept = {old: new for new, old in enumerate(kept_crop_nodes)}
        crop_neighbors = {
            new: {crop_to_kept[n] for n in crop_neighbors[old] if n in crop_to_kept}
            for new, old in enumerate(kept_crop_nodes)
        }
        nodes = nodes[kept_crop_nodes]
        kept_nodes = set(crop_neighbors)

        if len(kept_nodes) > self.n_nodes:
            reduced_neighbors = {node: set(adjacent) for node, adjacent in crop_neighbors.items()}
            leaf_branch_nodes = set(get_leaf_branch_nodes(reduced_neighbors))
            distances = compute_node_distances(0, reduced_neighbors)
            # drop random branches
            for _ in range(self.n_drop_branch):
                if not leaf_branch_nodes:
                    break
                reduced_neighbors, dropped = drop_random_branch(
                    leaf_branch_nodes, reduced_neighbors, distances,
                    keep_nodes=self.n_nodes,
                )
                kept_nodes -= dropped
                leaf_branch_nodes -= dropped
            # subsample
            if len(kept_nodes) > self.n_nodes:
                reduced_neighbors, kept_nodes = subsample_graph(
                    neighbors=reduced_neighbors,
                    not_deleted=kept_nodes,
                    keep_nodes=self.n_nodes,
                    protected=[0],
                )
            crop_neighbors = reduced_neighbors

        kept_nodes = sorted(kept_nodes)
        count = len(kept_nodes)
        cropped = self._augment_node_position(features[nodes[kept_nodes]].copy())
        if self.center_z_on_soma and self.include_z:
            cropped[:, 2] -= cropped[0, 2]
        padded = np.zeros((self.n_nodes, features.shape[1]), dtype=np.float32)
        padded[:count] = cropped
        # True marks real nodes; False marks padding that attention must ignore.
        mask = torch.zeros(self.n_nodes, dtype=torch.bool)
        mask[:count] = True

        cropped_adjacency = neighbors_to_adjacency_torch(crop_neighbors, kept_nodes)
        adjacency = torch.zeros(self.n_nodes, self.n_nodes)
        adjacency[:count, :count] = cropped_adjacency

        return torch.from_numpy(padded), adjacency, mask

    def _augment_node_position(self, features):
        if self.include_z:
            features[:, :3] = rotate_graph(features[:, :3], axis=self.rotation_axis)
            features[:, :3] = jitter_node_pos(features[:, :3], scale=self.jitter_var)
            features[:, :3] = translate_soma_pos(features[:, :3], scale=self.translate_var)
        else:
            # With Z omitted, the third model feature is radius. Augment only XY.
            if self.rotation_axis == 'z':
                angle = np.random.uniform(0, 2 * np.pi)
                c, s = np.cos(angle), np.sin(angle)
                features[:, :2] = features[:, :2] @ np.array([[c, s], [-s, c]])
            features[:, :2] += np.random.randn(*features[:, :2].shape) * np.asarray(self.jitter_var[:2])
            features[:, :2] += np.random.randn(1, 2) * np.asarray(self.translate_var[:2])
        return features

    def __getitem__(self, index):
        cell = self.cells[index]
        features1, adj1, mask1 = self._crop(cell)
        features2, adj2, mask2 = self._crop(cell)
        return features1, features2, adj1, adj2, mask1, mask2

    def __getsingleitem__(self, index):
        features, adjacency, mask = self._crop(self.cells[index])
        return features.numpy(), adjacency, self.cells[index][3], mask


def build_dataloader(config, use_cuda=torch.cuda.is_available(), config_path=None):

    kwargs = {'num_workers':config['data']['num_workers'], 'pin_memory':True, 'persistent_workers': True} if use_cuda else {}

    dataset_class = LocalGraphDataset if config['data'].get('view') == 'local' else GraphDataset
    train_dataset = dataset_class(config, mode='train')
    train_loader = DataLoader(
            train_dataset,
            batch_size=config['data']['batch_size'], 
            shuffle=True,
            # sampler=sampler,
            # drop_last=False,
            drop_last=True,
            **kwargs)

    val_dataset = dataset_class(config, mode='val')
    batch_size = len(val_dataset) if len(val_dataset) < config['data']['batch_size'] else config['data']['batch_size']
    val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
            **kwargs)

    # Persist the training-fitted radius statistics for later evaluation runs.
    if (
        config_path is not None
        and (config['data'].get('feat_dim') == 4 or not config['data'].get('include_z', True))
        and 'mean_norm_train' in config['data']
        and 'std_norm_train' in config['data']
    ):
        with open(config_path, 'w') as config_file:
            json.dump(config, config_file, indent=4)
            config_file.write('\n')

    return train_loader, val_loader
