polyreactor
===========

This package generates LAMMPS pre/post molecule templates and map files for reacter-style reactions.
It supports OpenFF and GAFF parameterization backends and allows custom force fields via FFManager.

**Features:**
- Support for SMILES reaction strings or molecular file formats (PDB, MOL2, MOL, SDF, XYZ)
- Automatic atom mapping using multiple strategies:
  - Atom map numbers (if present in input)
  - Force field type labels (ensures consistency with system FF types)
  - Structure-based matching (maximum common substructure)
- Force field type consistency: Uses atom-labeled force field types for mapping
- Support for improper dihedrals
- Support for LAMMPS type labels (string labels instead of numeric IDs)

**Usage:**

```bash
# From reaction SMILES with atom map numbers
polyreactor --reaction "CC(=[O:1])[OH:2].CC[OH:3]>>CC(=[O:2])[O:3]CC.[OH2:1]" --outdir output

# From molecular files
polyreactor --reactants reactant.pdb --products product.pdb --ff openff --outdir output

# Multiple molecules (separated by comma or semicolon)
polyreactor --reactants "mol1.pdb,mol2.pdb" --products "prod1.pdb,prod2.pdb" --outdir output

# Use force field type-based mapping (default)
polyreactor --reactants reactant.xyz --products product.xyz --mapping-strategy ff_types --outdir output

# Use LAMMPS type labels (for newer LAMMPS versions)
polyreactor --reaction "C=C.C=C>>C-C-C-C" --use-type-labels --outdir output
```

**Requirements:**
- RDKit
- OpenFF Toolkit
- (optional) AmberTools for GAFF (antechamber, parmchk2)

**Testing:**

To run the test suite:
```bash
pytest tests
```

**Custom Force Fields:**

- **OpenFF**: Provide a `.offxml` file path to the `FFManager` or via CLI (if supported).
- **GAFF**: Provide a custom `.frcmod` file. The package will use it during parameterization.

