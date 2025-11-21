import pytest
from rdkit import Chem
from polyreactor.core.mapping_utils import (
    build_equivalences_from_maps,
    build_equivalences_from_structure,
    build_equivalences_from_ff_types,
    build_equivalences
)

def test_mapping_from_map_numbers():
    # C[O:1] -> C[O:1]
    pre = Chem.MolFromSmiles("C[O:1]")
    post = Chem.MolFromSmiles("C[O:1]")
    eq = build_equivalences_from_maps(pre, post)
    # Oxygen is atom 1 (0-indexed) in both.
    # Map number 1 matches.
    # eq returns 1-based indices.
    # pre atom 1 -> post atom 1.
    assert (2, 2) in eq # O is 2nd atom (index 1), so 1-based index is 2

def test_mapping_from_structure():
    pre = Chem.MolFromSmiles("CCO")
    post = Chem.MolFromSmiles("CCO")
    eq = build_equivalences_from_structure(pre, post)
    assert len(eq) == 3
    # Should map 1-to-1
    assert (1, 1) in eq
    assert (2, 2) in eq
    assert (3, 3) in eq

def test_mapping_from_ff_types():
    pre_types = ["c3", "c3", "os"]
    post_types = ["c3", "c3", "os"]
    pre_elems = ["C", "C", "O"]
    post_elems = ["C", "C", "O"]
    
    eq = build_equivalences_from_ff_types(pre_types, post_types, pre_elems, post_elems)
    assert len(eq) == 3
    assert (1, 1) in eq
    assert (2, 2) in eq
    assert (3, 3) in eq

def test_mapping_priority():
    # Map numbers should take precedence
    pre = Chem.MolFromSmiles("[C:1]")
    post = Chem.MolFromSmiles("[C:1]")
    
    # Even if we pass flags for other strategies, map numbers should win
    eq = build_equivalences(pre, post, use_ff_types=True, use_structure=True)
    assert len(eq) == 1
    assert eq[0] == (1, 1)
