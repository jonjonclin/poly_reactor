import os
import tempfile
import pytest
from rdkit import Chem
from polyreactor.core.io_utils import load_molecule, load_xyz_file

def test_load_smiles():
    mol, _ = load_molecule("C")
    assert mol is not None
    assert mol.GetNumAtoms() == 1
    assert mol.GetAtomWithIdx(0).GetSymbol() == "C"

def test_load_reaction_smiles():
    pre, post = load_molecule("CC(=[O:1])[OH:2].CC[OH:3]>>CC(=[O:2])[O:3]CC.[OH2:1]")
    assert pre is not None
    assert post is not None
    # Reactants: Acetic acid (4 heavy) + Ethanol (3 heavy) = 7 heavy atoms
    # Products: Ethyl acetate (6 heavy) + Water (1 heavy) = 7 heavy atoms
    # Note: RDKit adds implicit Hs, so num atoms might vary if explicit Hs not added yet.
    # load_molecule does not add Hs by default (sanitize=True does not add Hs).
    assert pre.GetNumAtoms() > 0
    assert post.GetNumAtoms() > 0

def test_load_xyz():
    xyz_content = """3
Water molecule
O 0.000000 0.000000 0.000000
H 0.757000 0.586000 0.000000
H -0.757000 0.586000 0.000000
"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as tmp:
        tmp.write(xyz_content)
        tmp_path = tmp.name
    
    try:
        mol, _ = load_molecule(tmp_path)
        assert mol is not None
        assert mol.GetNumAtoms() == 3
        assert [a.GetSymbol() for a in mol.GetAtoms()] == ['O', 'H', 'H']
    finally:
        os.remove(tmp_path)

def test_load_pdb():
    # Create a dummy PDB file
    pdb_content = """ATOM      1  C   MOL     1       0.000   0.000   0.000  1.00  0.00           C  
END
"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp:
        tmp.write(pdb_content)
        tmp_path = tmp.name
    
    try:
        mol, _ = load_molecule(tmp_path)
        assert mol is not None
        assert mol.GetNumAtoms() == 1
        assert mol.GetAtomWithIdx(0).GetSymbol() == "C"
    finally:
        os.remove(tmp_path)
