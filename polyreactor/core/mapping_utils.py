"""
Mapping utilities: build equivalences between pre/post templates using atom-map numbers,
structure matching, or force field type matching.
Also helper to return element symbols from RDKit mol.
"""

import logging
from rdkit import Chem
from typing import List, Tuple, Optional, Dict, Any

logger = logging.getLogger("polyreactor.mapping_utils")

def rdkit_atom_map(mol: Chem.Mol):
    mapping = {}
    for atom in mol.GetAtoms():
        mapnum = atom.GetAtomMapNum()
        if mapnum:
            mapping[mapnum] = atom.GetIdx()
    return mapping

def build_equivalences_from_maps(pre: Chem.Mol, post: Chem.Mol) -> List[Tuple[int,int]]:
    """
    Build atom equivalences from atom map numbers in molecules.
    Returns empty list if no map numbers found.
    """
    pre_map = rdkit_atom_map(pre)
    post_map = rdkit_atom_map(post)
    eq = []
    for mnum, pre_idx in pre_map.items():
        if mnum in post_map:
            eq.append((pre_idx+1, post_map[mnum]+1))  # 1-based for LAMMPS map file
    return eq


def build_equivalences_from_structure(pre: Chem.Mol, post: Chem.Mol) -> List[Tuple[int,int]]:
    """
    Build atom equivalences using maximum common substructure (MCS) matching.
    This attempts to match atoms based on their structural connectivity and element types.
    """
    try:
        from rdkit.Chem import rdFMCS
        
        # Find maximum common substructure
        mcs = rdFMCS.FindMCS([pre, post], matchValences=True, ringMatchesRingOnly=False)
        if mcs.numAtoms == 0:
            logger.warning("No common substructure found for structure-based matching")
            return []
        
        # Get the MCS pattern
        mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
        if mcs_mol is None:
            logger.warning("Failed to create MCS molecule")
            return []
        
        # Match atoms using the MCS pattern
        pre_matches = pre.GetSubstructMatches(mcs_mol)
        post_matches = post.GetSubstructMatches(mcs_mol)
        
        if not pre_matches or not post_matches:
            logger.warning("Failed to find MCS matches in molecules")
            return []
        
        # Use first match (could be extended to find best match)
        pre_match = pre_matches[0]
        post_match = post_matches[0]
        
        eq = []
        for i, pre_idx in enumerate(pre_match):
            if i < len(post_match):
                post_idx = post_match[i]
                # Verify element match
                if pre.GetAtomWithIdx(pre_idx).GetSymbol() == post.GetAtomWithIdx(post_idx).GetSymbol():
                    eq.append((pre_idx+1, post_idx+1))  # 1-based
        
        logger.info(f"Structure-based matching found {len(eq)} atom equivalences")
        return eq
    except Exception as e:
        logger.warning(f"Structure-based matching failed: {e}")
        return []


def build_equivalences_from_ff_types(pre_atom_types: List[str], post_atom_types: List[str],
                                     pre_elements: Optional[List[str]] = None,
                                     post_elements: Optional[List[str]] = None) -> List[Tuple[int,int]]:
    """
    Build atom equivalences using force field atom type matching.
    Matches atoms with identical force field types, optionally also checking element consistency.
    
    Args:
        pre_atom_types: List of force field atom type strings for pre-template
        post_atom_types: List of force field atom type strings for post-template
        pre_elements: Optional list of element symbols for pre-template (for validation)
        post_elements: Optional list of element symbols for post-template (for validation)
    
    Returns:
        List of (pre_idx, post_idx) tuples (1-based indices)
    """
    eq = []
    
    # Build mapping: (ff_type, element) -> list of indices
    pre_type_map = {}  # (ff_type, element) -> [indices]
    for i, ff_type in enumerate(pre_atom_types):
        elem = pre_elements[i] if pre_elements and i < len(pre_elements) else None
        key = (ff_type, elem)
        if key not in pre_type_map:
            pre_type_map[key] = []
        pre_type_map[key].append(i)
    
    post_type_map = {}  # (ff_type, element) -> [indices]
    for i, ff_type in enumerate(post_atom_types):
        elem = post_elements[i] if post_elements and i < len(post_elements) else None
        key = (ff_type, elem)
        if key not in post_type_map:
            post_type_map[key] = []
        post_type_map[key].append(i)
    
    # Match atoms with same (ff_type, element) combinations
    matched_pre = set()
    matched_post = set()
    
    for key, pre_indices in pre_type_map.items():
        if key in post_type_map:
            post_indices = post_type_map[key]
            # Match indices in order (assumes similar ordering)
            min_len = min(len(pre_indices), len(post_indices))
            for i in range(min_len):
                pre_idx = pre_indices[i]
                post_idx = post_indices[i]
                if pre_idx not in matched_pre and post_idx not in matched_post:
                    eq.append((pre_idx+1, post_idx+1))  # 1-based
                    matched_pre.add(pre_idx)
                    matched_post.add(post_idx)
    
    logger.info(f"Force field type-based matching found {len(eq)} atom equivalences")
    return eq


def build_equivalences(pre_mol: Chem.Mol, post_mol: Chem.Mol,
                       pre_param: Optional[Dict[str, Any]] = None,
                       post_param: Optional[Dict[str, Any]] = None,
                       use_ff_types: bool = True,
                       use_structure: bool = True) -> List[Tuple[int,int]]:
    """
    Build atom equivalences using multiple strategies in order of priority:
    1. Atom map numbers (if present)
    2. Force field type matching (if use_ff_types=True and types available)
    3. Structure-based matching (if use_structure=True)
    
    Args:
        pre_mol: Pre-reaction RDKit molecule
        post_mol: Post-reaction RDKit molecule
        pre_param: Optional parameterization dict for pre-template (for FF types)
        post_param: Optional parameterization dict for post-template (for FF types)
        use_ff_types: Whether to use force field type matching
        use_structure: Whether to use structure-based matching as fallback
    
    Returns:
        List of (pre_idx, post_idx) tuples (1-based indices for LAMMPS map file)
    """
    # Strategy 1: Try atom map numbers first (highest priority)
    eq = build_equivalences_from_maps(pre_mol, post_mol)
    if eq:
        logger.info(f"Found {len(eq)} atom equivalences from atom map numbers")
        return eq
    
    # Strategy 2: Try force field type matching
    if use_ff_types and pre_param and post_param:
        pre_atom_types = pre_param.get("atom_type_keys")
        post_atom_types = post_param.get("atom_type_keys")
        
        if pre_atom_types and post_atom_types:
            pre_elements = get_element_symbols_from_rdkit(pre_mol)
            post_elements = get_element_symbols_from_rdkit(post_mol)
            
            eq = build_equivalences_from_ff_types(
                pre_atom_types, post_atom_types,
                pre_elements, post_elements
            )
            if eq:
                logger.info(f"Found {len(eq)} atom equivalences from force field types")
                return eq
    
    # Strategy 3: Fall back to structure-based matching
    if use_structure:
        eq = build_equivalences_from_structure(pre_mol, post_mol)
        if eq:
            logger.info(f"Found {len(eq)} atom equivalences from structure matching")
            return eq
    
    logger.warning("No atom equivalences found using any strategy")
    return []

def get_element_symbols_from_rdkit(mol: Chem.Mol) -> List[str]:
    return [atom.GetSymbol() for atom in mol.GetAtoms()]
