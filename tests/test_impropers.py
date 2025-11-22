
import os
import shutil
import tempfile
import pytest
from rdkit import Chem
from polyreactor.core import topology_utils, template_writer

def test_improper_detection():
    # Create a molecule with a central atom bonded to 3 others (planar)
    # Formaldehyde: C=O, C-H, C-H. C is central.
    mol = Chem.MolFromSmiles("C=O")
    # Add hydrogens to make it explicit
    mol = Chem.AddHs(mol)
    # C is atom 0. O is 1. H are 2, 3.
    # C (0) is bonded to 1, 2, 3. Degree 3.
    
    impropers = topology_utils.get_unique_impropers(mol)
    assert len(impropers) == 1
    # Expected: (0, 1, 2, 3) sorted neighbors
    center, n1, n2, n3 = impropers[0]
    assert center == 0
    assert sorted([n1, n2, n3]) == [1, 2, 3]

def test_template_writing_with_impropers():
    # Create a dummy molecule with improper
    mol = Chem.MolFromSmiles("C=O")
    mol = Chem.AddHs(mol)
    
    # Dummy charges
    charges = [0.0] * mol.GetNumAtoms()
    
    # Topology
    topo = topology_utils.extract_all_topology_terms(mol)
    assert "impropers" in topo
    assert len(topo["impropers"]) == 1
    
    # Create a temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        # Dummy params
        pre_param = {
            "rdkit_mol": mol,
            "charges": charges,
            "atom_type_keys": ["C", "O", "H", "H"]
        }
        # We use the same mol for post for simplicity
        post_param = pre_param.copy()
        
        # Equivalences (identity)
        equivs = [(i+1, i+1) for i in range(mol.GetNumAtoms())]
        
        report = template_writer.write_templates_and_map(
            pre_param, post_param, topo, topo, equivs, tmpdir
        )
        
        pre_mol_path = report["pre_molecule"]
        assert os.path.exists(pre_mol_path)
        
        with open(pre_mol_path, "r") as f:
            content = f.read()
            
        assert "1 impropers" in content
        assert "Impropers" in content
        # Check for improper line format: idx type i j k l
        # We expect 1 improper.
        # "1 1 1 2 3 4" (assuming 1-based indexing and sorted neighbors)
        # Note: atom indices in file are 1-based.
        # Center 0 -> 1. Neighbors 1,2,3 -> 2,3,4.
        # Line should look like "1 1 1 2 3 4"
        assert "1 1 1 2 3 4" in content

if __name__ == "__main__":
    test_improper_detection()
    test_template_writing_with_impropers()
    print("All tests passed!")
