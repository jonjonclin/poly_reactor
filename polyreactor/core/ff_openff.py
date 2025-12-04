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
from openff.toolkit.topology import Molecule, Topology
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
        # Capping strategy: Cap radicals with Hydrogens to allow OpenFF parameterization
        # Then sum the charge of the capping H back into the parent atom.
        mol_capped = Chem.RWMol(rdkit_prepared)
        caps_map = {} # atom_idx -> list of cap_h_indices
        
        num_original_atoms = mol_capped.GetNumAtoms()
        for i in range(num_original_atoms):
            atom = mol_capped.GetAtomWithIdx(i)
            n_radicals = atom.GetNumRadicalElectrons()
            if n_radicals > 0:
                caps_map[i] = []
                for _ in range(n_radicals):
                    # Add H
                    new_idx = mol_capped.AddAtom(Chem.Atom(1))
                    mol_capped.AddBond(i, new_idx, Chem.BondType.SINGLE)
                    caps_map[i].append(new_idx)
                # Remove radical info from the atom in the capped molecule
                atom.SetNumRadicalElectrons(0)
        
        mol_capped_mol = mol_capped.GetMol()
        Chem.SanitizeMol(mol_capped_mol)
        
        # We need to generate a conformer for the capped molecule for AM1-BCC
        if len(caps_map) > 0 or mol_capped_mol.GetNumConformers() == 0:
            embed_res = AllChem.EmbedMolecule(mol_capped_mol, AllChem.ETKDG())
            if embed_res != 0:
                # Fallback if embedding fails, though unlikely for simple capping
                logger.warning("Embedding capped molecule failed, attempting to proceed without new coords")

        try:
            off = Molecule.from_rdkit(mol_capped_mol, allow_undefined_stereo=True)
        except Exception as e:
            raise RuntimeError(f"Failed to convert RDKit molecule to OpenFF Molecule: {e}") from e
        
        # Assign AM1-BCC charges via OpenFF toolkit
        try:
            off.assign_partial_charges(partial_charge_method="am1bcc")
            if off.partial_charges is None:
                raise RuntimeError("OpenFF partial charge assignment returned None")
            
            raw_charges = [float(q.m_as(unit.elementary_charge)) if hasattr(q, "m_as") else float(q) for q in off.partial_charges]
            
            # Map charges back to original atoms
            qlist = []
            for i in range(rdkit_prepared.GetNumAtoms()):
                q = raw_charges[i]
                if i in caps_map:
                    for h_idx in caps_map[i]:
                        q += raw_charges[h_idx]
                qlist.append(q)
                
        except Exception as e:
            logger.exception("OpenFF AM1-BCC assignment failed: %s", e)
            raise RuntimeError(f"Failed to assign partial charges: {e}") from e
        # atom type keys using ForceField.label_molecules if available
        atom_type_keys = None
        ff_parameters = {} # Store extracted parameters
        
        if self.forcefield is not None:
            try:
                # label_molecules returns list of dicts (one per molecule)
                topology = Topology.from_molecules([off])
                labels_list = self.forcefield.label_molecules(topology)
                labels = labels_list[0]
                
                # Extract Atom Types (vdW)
                atom_type_keys = []
                vdw_labels = labels.get("vdW", {})
                
                # Note: vdW labels keys are tuples of (atom_index,)
                # We need to map atom index -> parameter
                atom_idx_to_param = {}
                for atoms, param in vdw_labels.items():
                    idx = atoms[0]
                    atom_idx_to_param[idx] = param
                
                for i in range(rdkit_prepared.GetNumAtoms()):
                    if i in atom_idx_to_param:
                        param = atom_idx_to_param[i]
                        # Use ID if available, else SMIRKS
                        key = param.id if hasattr(param, "id") and param.id else param.smirks
                        atom_type_keys.append(str(key))
                        
                        # Save vdW parameters
                        if "vdW" not in ff_parameters: ff_parameters["vdW"] = {}
                        if str(key) not in ff_parameters["vdW"]:
                            # Extract sigma/epsilon. Units usually Angstrom/kcal/mol in OpenFF but we want to be explicit
                            # We'll store them as strings with units for now or convert to LAMMPS units (real: kcal/mol, Angstrom)
                            # OpenFF units: sigma in length, epsilon in energy
                            sigma = param.sigma.m_as(unit.angstrom)
                            epsilon = param.epsilon.m_as(unit.kilocalorie / unit.mole)
                            ff_parameters["vdW"][str(key)] = {"sigma": sigma, "epsilon": epsilon, "smirks": param.smirks}
                    else:
                        # Fallback
                        atom_type_keys.append(off.atoms[i].symbol)

                # Extract Bond Parameters
                if "Bonds" in labels:
                    ff_parameters["Bonds"] = {}
                    for atoms, param in labels["Bonds"].items():
                        # atoms is tuple (i, j)
                        # We use the SMIRKS/ID as the key for the parameter set
                        pid = param.id if hasattr(param, "id") and param.id else param.smirks
                        if pid not in ff_parameters["Bonds"]:
                            length = param.length.m_as(unit.angstrom)
                            k = param.k.m_as(unit.kilocalorie / unit.mole / unit.angstrom**2)
                            ff_parameters["Bonds"][pid] = {"k": k, "length": length, "smirks": param.smirks}

                # Extract Angle Parameters
                if "Angles" in labels:
                    ff_parameters["Angles"] = {}
                    for atoms, param in labels["Angles"].items():
                        pid = param.id if hasattr(param, "id") and param.id else param.smirks
                        if pid not in ff_parameters["Angles"]:
                            angle = param.angle.m_as(unit.degree)
                            k = param.k.m_as(unit.kilocalorie / unit.mole / unit.degree**2)
                            ff_parameters["Angles"][pid] = {"k": k, "angle": angle, "smirks": param.smirks}

                # Extract Dihedral Parameters (Proper)
                if "ProperTorsions" in labels:
                    ff_parameters["ProperTorsions"] = {}
                    for atoms, param in labels["ProperTorsions"].items():
                        pid = param.id if hasattr(param, "id") and param.id else param.smirks
                        if pid not in ff_parameters["ProperTorsions"]:
                            # Torsions can have multiple terms (periodicity)
                            # OpenFF stores them in lists usually, or we access k1, k2 etc?
                            # Actually param has k, periodicity, phase as lists if multiple terms?
                            # Or label_molecules returns a specific parameter object for the match.
                            # For ProperTorsions, it might be a list of terms.
                            # Let's just store the raw attributes we can find for now.
                            # Assuming standard ProperTorsionHandler parameters
                            # It usually has k, periodicity, phase.
                            # We will store them as list of dicts if possible, or just raw values.
                            # For simplicity, let's store the smirks and let user check details if needed, 
                            # or try to extract k/periodicity/phase.
                            terms = []
                            # Check for k1, k2... or just k list
                            # OpenFF >= 0.10 uses k, periodicity, phase as lists
                            try:
                                ks = [k.m_as(unit.kilocalorie / unit.mole) for k in param.k]
                                pers = [p for p in param.periodicity]
                                phases = [p.m_as(unit.degree) for p in param.phase]
                                ff_parameters["ProperTorsions"][pid] = {"k": ks, "periodicity": pers, "phase": phases, "smirks": param.smirks}
                            except Exception:
                                ff_parameters["ProperTorsions"][pid] = {"error": "Could not parse torsion params", "smirks": param.smirks}

                # Extract Improper Parameters
                if "ImproperTorsions" in labels:
                    ff_parameters["ImproperTorsions"] = {}
                    for atoms, param in labels["ImproperTorsions"].items():
                        pid = param.id if hasattr(param, "id") and param.id else param.smirks
                        if pid not in ff_parameters["ImproperTorsions"]:
                            try:
                                ks = [k.m_as(unit.kilocalorie / unit.mole) for k in param.k]
                                pers = [p for p in param.periodicity]
                                phases = [p.m_as(unit.degree) for p in param.phase]
                                ff_parameters["ImproperTorsions"][pid] = {"k": ks, "periodicity": pers, "phase": phases, "smirks": param.smirks}
                            except Exception:
                                ff_parameters["ImproperTorsions"][pid] = {"error": "Could not parse improper params", "smirks": param.smirks}

            except Exception as e:
                logger.warning("Failed to label molecules with ForceField: %s", e)
                atom_type_keys = [off.atoms[i].symbol for i in range(rdkit_prepared.GetNumAtoms())]

        assert rdkit_prepared.GetNumAtoms() == len(qlist)
        # Note: off object here is the CAPPED molecule, but we return it as 'openff_mol' 
        # The caller might expect 'openff_mol' to match 'rdkit_mol' in atom count.
        # However, OpenFFBackend docstring says "openff_mol: OpenFF Molecule".
        # If downstream code expects 1:1 mapping, returning the capped 'off' might be confusing if they iterate it.
        # But 'charges' and 'atom_type_keys' are correctly mapped to 'rdkit_mol'.
        # For safety, we should probably NOT return the capped 'off' if it has extra atoms, 
        # OR we accept that 'openff_mol' is the parameterized object (which is capped).
        # Given the context, 'charges' and 'atom_type_keys' are the primary outputs used.
        # Let's return the capped molecule but ensure other lists match rdkit_mol.
        return {
            "rdkit_mol": rdkit_prepared, 
            "openff_mol": off, 
            "charges": qlist, 
            "atom_type_keys": atom_type_keys,
            "ff_parameters": ff_parameters
        }
