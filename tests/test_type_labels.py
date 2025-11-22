
import os
import shutil
import tempfile
import pytest
from rdkit import Chem
from polyreactor.core import topology_utils, template_writer

def test_type_labels():
    # Create a simple molecule: Methanol (CH3OH)
    mol = Chem.MolFromSmiles("CO")
    mol = Chem.AddHs(mol)
    # C:0, O:1, H:2,3,4,5
    
    charges = [0.0] * mol.GetNumAtoms()
    topo = topology_utils.extract_all_topology_terms(mol)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        pre_param = {
            "rdkit_mol": mol,
            "charges": charges,
            # Explicit keys to verify label usage
            "atom_type_keys": ["C_type", "O_type", "H_type", "H_type", "H_type", "H_type"]
        }
        post_param = pre_param.copy()
        equivs = [(i+1, i+1) for i in range(mol.GetNumAtoms())]
        
        # Run with use_type_labels=True
        report = template_writer.write_templates_and_map(
            pre_param, post_param, topo, topo, equivs, tmpdir, use_type_labels=True
        )
        
        pre_mol_path = report["pre_molecule"]
        with open(pre_mol_path, "r") as f:
            content = f.read()
            
        # Verify atom types are labels
        assert "C_type" in content
        assert "O_type" in content
        assert "H_type" in content
        
        # Verify bond types are labels
        # C-O bond -> b_C_type_O_type or b_O_type_C_type
        assert "b_C_type_O_type" in content or "b_O_type_C_type" in content
        
        # Verify angle types are labels
        # H-C-H -> a_H_type_C_type_H_type
        assert "a_H_type_C_type_H_type" in content
        
        # Verify types_map.json
        types_map_path = report["types_map"]
        import json
        with open(types_map_path, "r") as f:
            types_map = json.load(f)
            
        # Check pre atom map: key should map to key
        assert types_map["pre"]["atom_type_map"]["C_type"] == "C_type"
        
        # Check bond map
        bond_map = types_map["pre"]["bond_type_map"]
        # Find key for C-O bond
        # It should map to itself
        for k, v in bond_map.items():
            assert k == v

if __name__ == "__main__":
    test_type_labels()
    print("All tests passed!")
