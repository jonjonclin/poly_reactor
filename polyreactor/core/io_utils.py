"""
I/O utilities: load molecule from labeled SMILES or structure files.
Uses RDKit for parsing.
"""

import os
from typing import Tuple, Optional
from rdkit import Chem
from rdkit.Chem import AllChem

def load_xyz_file(xyz_path: str) -> Chem.Mol:
    """
    Load molecule from XYZ file format.
    XYZ format: First line is number of atoms, second is title/comment, then atom lines.
    """
    atoms = []
    coords = []
    with open(xyz_path, 'r') as fh:
        lines = [line.strip() for line in fh if line.strip()]
        if not lines:
            raise ValueError(f"Empty XYZ file: {xyz_path}")
        
        try:
            n_atoms = int(lines[0])
        except ValueError:
            raise ValueError(f"First line of XYZ file must be number of atoms: {xyz_path}")
        
        if len(lines) < n_atoms + 2:
            raise ValueError(f"XYZ file has fewer lines than expected ({n_atoms} atoms): {xyz_path}")
        
        # Parse atom lines (skip first two lines: count and title)
        for i in range(2, 2 + n_atoms):
            parts = lines[i].split()
            if len(parts) < 4:
                raise ValueError(f"Invalid atom line in XYZ file (line {i+1}): {lines[i]}")
            element = parts[0]
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            atoms.append(element)
            coords.append((x, y, z))
    
    # Create molecule from atoms and coordinates
    try:
        mol = Chem.RWMol()
        # Add atoms
        for elem in atoms:
            atom = Chem.Atom(elem)
            mol.AddAtom(atom)
        
        # Convert to regular Mol
        mol = mol.GetMol()
        
        # Add conformer with coordinates
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(i, (x, y, z))
        mol.AddConformer(conf)
        
        # Try to sanitize (may fail if structure is incomplete)
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            # If sanitization fails, still return the mol (user might need to add bonds)
            pass
        
        return mol
    except Exception as e:
        raise ValueError(f"Failed to create molecule from XYZ file '{xyz_path}': {e}") from e


def load_molecule(path_or_smiles: str, sanitize: bool = True) -> Tuple[Chem.Mol, Optional[Chem.Mol]]:
    """
    If string contains '>>' treat as reaction SMILES and return (pre_mol, post_mol).
    Otherwise attempt to read as file or single SMILES (returns (mol, None)).
    """
    if ">>" in path_or_smiles:
        pre_smiles, post_smiles = path_or_smiles.split(">>")
        pre_mols = []
        post_mols = []
        
        # Parse reactants
        for s in pre_smiles.split("."):
            m = Chem.MolFromSmiles(s.strip(), sanitize=sanitize)
            if m is None:
                raise ValueError(f"Failed to parse reactant SMILES: {s}")
            pre_mols.append(m)
        
        # Parse products
        for s in post_smiles.split("."):
            m = Chem.MolFromSmiles(s.strip(), sanitize=sanitize)
            if m is None:
                raise ValueError(f"Failed to parse product SMILES: {s}")
            post_mols.append(m)
        
        def combine_list(mlist):
            if not mlist:
                return None
            cm = mlist[0]
            for m in mlist[1:]:
                cm = Chem.CombineMols(cm, m)
            if sanitize:
                try:
                    Chem.SanitizeMol(cm)
                except Exception:
                    pass
            return cm
        return combine_list(pre_mols), combine_list(post_mols)
    else:
        if os.path.exists(path_or_smiles):
            ext = os.path.splitext(path_or_smiles)[1].lower()
            if ext == ".sdf":
                suppl = Chem.SDMolSupplier(path_or_smiles, sanitize=sanitize)
                ms = [m for m in suppl if m is not None]
                if not ms:
                    raise ValueError(f"No valid molecules found in SDF file: {path_or_smiles}")
                return ms[0], None
            elif ext in (".mol2", ".mol", ".pdb", ".xyz"):
                try:
                    if ext == ".mol2":
                        m = Chem.MolFromMol2File(path_or_smiles, sanitize=sanitize)
                    elif ext == ".pdb":
                        m = Chem.MolFromPDBFile(path_or_smiles, sanitize=sanitize)
                    elif ext == ".xyz":
                        m = load_xyz_file(path_or_smiles)
                    else:
                        m = Chem.MolFromMolFile(path_or_smiles, sanitize=sanitize)
                    if m is None:
                        raise ValueError(f"Failed to parse {ext.upper()} file: {path_or_smiles}")
                    return m, None
                except Exception as e:
                    raise ValueError(f"Error reading {ext.upper()} file '{path_or_smiles}': {e}") from e
            else:
                # Unrecognized file extension - try as SMILES but warn
                import warnings
                warnings.warn(f"Unrecognized file extension '{ext}' for file '{path_or_smiles}'. Attempting to parse as SMILES.", UserWarning)
                m = Chem.MolFromSmiles(path_or_smiles, sanitize=sanitize)
                if m is None:
                    raise ValueError(f"Failed to parse as SMILES or unknown file format: {path_or_smiles}")
                return m, None
        else:
            # Not a file path, try as SMILES
            m = Chem.MolFromSmiles(path_or_smiles, sanitize=sanitize)
            if m is None:
                raise ValueError(f"Failed to parse SMILES string: {path_or_smiles}")
            return m, None
