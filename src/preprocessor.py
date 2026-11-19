import numpy as np

def _dist_center(X):
    lat = X['latitude'].values
    lon = X['longitude'].values
    return np.sqrt((lat - 51.5085) ** 2 + (lon - 0.1257) ** 2).reshape(-1, 1)

def _dist_center_names(transformer, input_features):
    return ['dist_center']

def _parse_property_type(X):
    s = X['property_type'].astype(str)
    return np.column_stack([
        s.str.startswith('Private').astype(int),
        s.str.startswith('Shared').astype(int),
        s.str.startswith('Entire').astype(int),
    ])

def _parse_property_type_names(transformer, input_features):
    return ['is_private', 'is_shared', 'is_entire']