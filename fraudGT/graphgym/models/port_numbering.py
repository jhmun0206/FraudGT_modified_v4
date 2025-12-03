"""
Port Numbering for Heterogeneous Graphs
Computes structural features based on neighbor node types.
"""
import torch
from torch_geometric.data import HeteroData
from typing import Dict, Tuple
from collections import defaultdict


def compute_port_numbering_hetero(data: HeteroData) -> Dict[str, torch.Tensor]:
    """
    Compute Port Numbering for heterogeneous graphs.
    
    Port Numbering assigns a unique port number to each (node_type, edge_type) pair
    that connects to a given node. This provides structural information about
    the connectivity patterns.
    
    Args:
        data: HeteroData object
        
    Returns:
        Dictionary mapping node_type to port numbering features (num_nodes, num_ports)
    """
    port_features = {}
    
    for node_type in data.node_types:
        # Collect all edge types that connect to this node type
        incoming_edges = []  # (src_type, edge_type, dst_type)
        outgoing_edges = []  # (src_type, edge_type, dst_type)
        
        for edge_type in data.edge_types:
            src_type, rel_type, dst_type = edge_type
            if dst_type == node_type:
                incoming_edges.append((src_type, rel_type, dst_type))
            if src_type == node_type:
                outgoing_edges.append((src_type, rel_type, dst_type))
        
        # Create port mapping: (src_type, rel_type) -> port_id
        port_map = {}
        port_id = 0
        
        # Incoming edges: port based on (src_type, rel_type)
        for src_type, rel_type, dst_type in incoming_edges:
            key = (src_type, rel_type)
            if key not in port_map:
                port_map[key] = port_id
                port_id += 1
        
        # Outgoing edges: port based on (dst_type, rel_type)
        for src_type, rel_type, dst_type in outgoing_edges:
            key = (dst_type, rel_type)
            if key not in port_map:
                port_map[key] = port_id
                port_id += 1
        
        num_ports = len(port_map)
        num_nodes = data[node_type].num_nodes
        
        # Initialize port features: (num_nodes, num_ports) with zeros
        port_feat = torch.zeros(num_nodes, num_ports, dtype=torch.float)
        
        # Fill port features based on actual edges
        # For each incoming edge, set the corresponding port to 1
        for src_type, rel_type, dst_type in incoming_edges:
            edge_index = data[(src_type, rel_type, dst_type)].edge_index
            port_key = (src_type, rel_type)
            if port_key in port_map:
                port_idx = port_map[port_key]
                dst_nodes = edge_index[1]  # destination nodes (of node_type)
                port_feat[dst_nodes, port_idx] = 1.0
        
        # For each outgoing edge, set the corresponding port to 1
        for src_type, rel_type, dst_type in outgoing_edges:
            edge_index = data[(src_type, rel_type, dst_type)].edge_index
            port_key = (dst_type, rel_type)
            if port_key in port_map:
                port_idx = port_map[port_key]
                src_nodes = edge_index[0]  # source nodes (of node_type)
                port_feat[src_nodes, port_idx] = 1.0
        
        port_features[node_type] = port_feat
    
    return port_features


def add_port_numbering_to_data(data: HeteroData) -> HeteroData:
    """
    Add Port Numbering features to HeteroData node features.
    
    Args:
        data: HeteroData object
        
    Returns:
        Modified HeteroData with port numbering concatenated to node features
    """
    port_features = compute_port_numbering_hetero(data)
    
    for node_type in data.node_types:
        if node_type in port_features:
            port_feat = port_features[node_type]
            if hasattr(data[node_type], 'x') and data[node_type].x is not None:
                # Concatenate port features to existing node features
                data[node_type].x = torch.cat([data[node_type].x, port_feat], dim=1)
            else:
                # If no features exist, use port features as node features
                data[node_type].x = port_feat
    
    return data

