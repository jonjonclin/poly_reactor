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

def extract_all_topology_terms(mol):
    return {
        "bonds": get_bonds(mol),
        "angles": get_unique_angles(mol),
        "dihedrals": get_unique_dihedrals(mol)
    }
