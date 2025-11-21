"""
OpenFF backend. Wraps OpenFF Toolkit to:
 - convert RDKit Mol -> OpenFF Molecule
 - assign partial charges (AM1-BCC) via OpenFF Toolkit
 - label SMIRKS parameter assignments optionally (we will record parameter labels)
Return a dict with keys:
  - rdkit_mol: RDKit Mol with Hs and conformer (used for template writing)
  - openff_mol: OpenFF Molecule
  - charges: list of floats (per atom, order matches rdkit_mol atoms)
  - atom_type_keys: list of textual type keys derived from ForceField.label_molecules (if forcefield available)
"""

import logging
from typing import Dict, Any, List
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from openff.toolkit.topology import Molecule
from openff.toolkit.typing.engines.smirnoff import ForceField
from openff.units import unit

logger = logging.getLogger("polyreactor.ff_openff")

class OpenFFBackend:
    def __init__(self, offxml_path: str = None):
        # If offxml_path is None, try to load default force field
        if offxml_path is None:
            # Try common versions from newest to oldest
            default_versions = ["openff-2.1.0.offxml", "openff-2.0.0.offxml", "openff-1.3.0.offxml"]
            loaded = False
            for version in default_versions:
                try:
                    self.forcefield = ForceField(version)
                    self.offxml_path = version
                    loaded = True
                    logger.info("Loaded OpenFF force field: %s", version)
                    break
                except Exception:
                    continue
            if not loaded:
                logger.warning("Could not load any default OpenFF force field. Attempting to use OpenFF Molecule without force field.")
                self.forcefield = None
                self.offxml_path = None
        else:
            self.offxml_path = offxml_path
            try:
                self.forcefield = ForceField(self.offxml_path)
                logger.info("Loaded OpenFF force field: %s", self.offxml_path)
            except Exception as e:
                logger.warning("Could not load OpenFF force field '%s': %s", self.offxml_path, e)
                # Keep forcefield None but still allow charge assignment via OpenFF Molecule
                self.forcefield = None

    def _prepare_rdkit(self, rdkit_mol: Chem.Mol) -> Chem.Mol:
        if rdkit_mol is None:
            raise ValueError("rdkit_mol cannot be None")
        try:
            mol = Chem.AddHs(rdkit_mol)
            if mol is None:
                raise ValueError("Failed to add hydrogens to molecule")
            if mol.GetNumConformers() == 0:
                embed_result = AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                if embed_result != 0:
                    logger.warning(f"Conformer embedding returned code {embed_result}, molecule may have issues")
                try:
                    AllChem.MMFFOptimizeMolecule(mol)
                except Exception as e:
                    logger.debug("MMFF optimization failed: %s", e)
            return mol
        except Exception as e:
            raise RuntimeError(f"Failed to prepare RDKit molecule: {e}") from e

    def parameterize(self, rdkit_mol: Chem.Mol) -> Dict[str, Any]:
        if rdkit_mol is None:
            raise ValueError("rdkit_mol cannot be None")
        rdkit_prepared = self._prepare_rdkit(rdkit_mol)
        try:
            off = Molecule.from_rdkit(rdkit_prepared, allow_undefined_stereo=True)
        except Exception as e:
            raise RuntimeError(f"Failed to convert RDKit molecule to OpenFF Molecule: {e}") from e
        
        # Assign AM1-BCC charges via OpenFF toolkit
        try:
            off.assign_partial_charges(partial_charge_method="am1bcc")
            if off.partial_charges is None:
                raise RuntimeError("OpenFF partial charge assignment returned None")
            qlist = [float(q.m_as(unit=None)) if hasattr(q, "m_as") else float(q) for q in off.partial_charges]
        except Exception as e:
            logger.exception("OpenFF AM1-BCC assignment failed: %s", e)
            raise RuntimeError(f"Failed to assign partial charges: {e}") from e
        # atom type keys using ForceField.label_molecules if available
        atom_type_keys = None
        if self.forcefield is not None:
            try:
                # label_molecules returns dict of labels per parameter handler
                labels = self.forcefield.label_molecules([off])
                # Build simple atom-centric keys using the vdW/bond labels where possible
                atom_type_keys = []
                vdw_labels = labels.get("vdW", [{}])[0]
                for i in range(off.n_atoms):
                    key = vdw_labels.get(i, f"{off.atoms[i].element.symbol}")
                    atom_type_keys.append(str(key))
            except Exception:
                atom_type_keys = [a.element.symbol for a in off.atoms]

        assert rdkit_prepared.GetNumAtoms() == off.n_atoms
        return {"rdkit_mol": rdkit_prepared, "openff_mol": off, "charges": qlist, "atom_type_keys": atom_type_keys}
