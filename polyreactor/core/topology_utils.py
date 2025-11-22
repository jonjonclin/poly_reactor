"""
Topology utilities: extract bonds, angles, dihedrals from RDKit Mol.
"""

from typing import List, Tuple
from rdkit import Chem

def get_bonds(mol: Chem.Mol) -> List[Tuple[int,int]]:
    bonds = []
    for b in mol.GetBonds():
        bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
    return bonds

def get_unique_angles(mol: Chem.Mol) -> List[Tuple[int,int,int]]:
    angles = set()
    for j in range(mol.GetNumAtoms()):
        nbrs = [a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors()]
        for i in range(len(nbrs)):
            for k in range(i+1, len(nbrs)):
                a = nbrs[i]; c = nbrs[k]
                if a < c:
                    angles.add((a, j, c))
                else:
                    angles.add((c, j, a))
    return sorted(list(angles))

def get_unique_dihedrals(mol: Chem.Mol) -> List[Tuple[int,int,int,int]]:
    dihedrals = set()
    for bond in mol.GetBonds():
        j = bond.GetBeginAtomIdx(); k = bond.GetEndAtomIdx()
        neigh_j = [a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors() if a.GetIdx() != k]
        neigh_k = [a.GetIdx() for a in mol.GetAtomWithIdx(k).GetNeighbors() if a.GetIdx() != j]
        for i in neigh_j:
            for l in neigh_k:
                if i < l:
                    dihedrals.add((i, j, k, l))
                else:
                    dihedrals.add((l, k, j, i))
    return sorted(list(dihedrals))

def get_unique_impropers(mol: Chem.Mol) -> List[Tuple[int,int,int,int]]:
    """
    Identify improper dihedrals.
    Definition: An atom is central if it has exactly 3 neighbors.
    Improper is (central, neighbor_1, neighbor_2, neighbor_3).
    We sort the neighbors to ensure uniqueness.
    """
    impropers = set()
    for atom in mol.GetAtoms():
        # Check for degree 3
        if atom.GetDegree() == 3:
            center_idx = atom.GetIdx()
            neighbors = [nbr.GetIdx() for nbr in atom.GetNeighbors()]
            neighbors.sort()
            # Store as (center, n1, n2, n3)
            impropers.add((center_idx, neighbors[0], neighbors[1], neighbors[2]))
    return sorted(list(impropers))

def extract_all_topology_terms(mol):
    return {
        "bonds": get_bonds(mol),
        "angles": get_unique_angles(mol),
        "dihedrals": get_unique_dihedrals(mol),
        "impropers": get_unique_impropers(mol)
    }
