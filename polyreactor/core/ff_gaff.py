"""
GAFF backend using AmberTools antechamber + parmchk2.
Generates a GAFF-typed mol2 with BCC charges and parses atom types & charges.
"""

import logging
import os
import subprocess
import shutil
from typing import Dict, Any, List
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger("polyreactor.ff_gaff")

def which_program(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"{name} not found on PATH - please install AmberTools and ensure {name} is available.")
    return path

class GAFFBackend:
    def __init__(self, frcmod_path: str = None):
        self.frcmod_path = frcmod_path  # optional user-provided frcmod

    def _prepare_rdkit(self, rdkit_mol: Chem.Mol) -> Chem.Mol:
        if rdkit_mol is None:
            raise ValueError("rdkit_mol cannot be None")
        try:
            m = Chem.AddHs(rdkit_mol)
            if m is None:
                raise ValueError("Failed to add hydrogens to molecule")
            if m.GetNumConformers() == 0:
                embed_result = AllChem.EmbedMolecule(m, AllChem.ETKDG())
                if embed_result != 0:
                    logger.warning(f"Conformer embedding returned code {embed_result}, molecule may have issues")
                try:
                    AllChem.MMFFOptimizeMolecule(m)
                except Exception as e:
                    logger.debug("MMFF optimization failed: %s", e)
            return m
        except Exception as e:
            raise RuntimeError(f"Failed to prepare RDKit molecule: {e}") from e

    def _run_antechamber(self, input_path: str, out_prefix: str, net_charge: int = 0) -> str:
        antechamber = which_program("antechamber")
        out_mol2 = f"{out_prefix}.mol2"
        cmd = [antechamber, "-i", input_path, "-fi", "mdl", "-o", out_mol2, "-fo", "mol2", "-c", "bcc", "-nc", str(net_charge), "-s", "2"]
        logger.info("Running antechamber: %s", " ".join(cmd))
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            if not os.path.exists(out_mol2):
                error_msg = result.stderr if result.stderr else "Unknown error"
                raise RuntimeError(f"antechamber failed to generate {out_mol2}. Error: {error_msg}")
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr if e.stderr else (e.stdout if e.stdout else str(e))
            raise RuntimeError(f"antechamber command failed: {error_msg}") from e
        return out_mol2

    def _run_parmchk2(self, mol2_path: str, out_prefix: str) -> str:
        parmchk2 = which_program("parmchk2")
        frcmod = f"{out_prefix}.frcmod"
        cmd = [parmchk2, "-i", mol2_path, "-f", "mol2", "-o", frcmod]
        logger.info("Running parmchk2: %s", " ".join(cmd))
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            if not os.path.exists(frcmod):
                error_msg = result.stderr if result.stderr else "Unknown error"
                raise RuntimeError(f"parmchk2 failed to generate {frcmod}. Error: {error_msg}")
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr if e.stderr else (e.stdout if e.stdout else str(e))
            raise RuntimeError(f"parmchk2 command failed: {error_msg}") from e
        return frcmod

    def _parse_mol2_atoms(self, mol2_path: str) -> List[Dict[str, Any]]:
        atoms = []
        with open(mol2_path) as fh:
            in_atom = False
            for ln in fh:
                if ln.strip().startswith("@<TRIPOS>ATOM"):
                    in_atom = True
                    continue
                if ln.strip().startswith("@<TRIPOS>BOND"):
                    break
                if in_atom:
                    parts = ln.split()
                    if len(parts) >= 6:
                        idx = int(parts[0]); name = parts[1]
                        x = float(parts[2]); y = float(parts[3]); z = float(parts[4])
                        a_type = parts[5]
                        try:
                            charge = float(parts[-1])
                        except:
                            charge = 0.0
                        atoms.append({"index": idx, "name": name, "x": x, "y": y, "z": z, "atom_type": a_type, "charge": charge})
        return atoms

    def _calculate_net_charge(self, rdkit_mol: Chem.Mol) -> int:
        """Calculate net charge from formal charges on atoms."""
        total_charge = 0
        for atom in rdkit_mol.GetAtoms():
            total_charge += atom.GetFormalCharge()
        return int(round(total_charge))

    def parameterize(self, rdkit_mol: Chem.Mol) -> Dict[str, Any]:
        # write temp mol2 block
        m_prep = self._prepare_rdkit(rdkit_mol)
        if m_prep.GetNumConformers() == 0:
            AllChem.EmbedMolecule(m_prep, AllChem.ETKDG())
            try:
                AllChem.MMFFOptimizeMolecule(m_prep)
            except Exception:
                pass
        
        # Calculate net charge from formal charges
        net_charge = self._calculate_net_charge(m_prep)
        logger.info("Detected net charge: %d", net_charge)
        
        try:
            mol_block = Chem.MolToMolBlock(m_prep)
            if not mol_block:
                raise ValueError("RDKit failed to generate MOL block")
        except Exception as e:
            raise RuntimeError(f"Failed to convert molecule to MOL format: {e}") from e
        temp_prefix = "polyreactor_temp_" + str(os.getpid())
        mol_in = f"{temp_prefix}_in.mol"
        out_prefix = temp_prefix + "_gaff"
        frcmod_path = temp_prefix + "_frc.frcmod"
        mol2_out = None
        
        temp_files = [mol_in]  # Track files for cleanup
        
        try:
            with open(mol_in, "w") as fh:
                fh.write(mol_block)
            
            mol2_out = self._run_antechamber(mol_in, out_prefix, net_charge=net_charge)
            temp_files.append(mol2_out)
            
            # parmchk2 to produce frcmod
            final_frcmod = None
            if self.frcmod_path and os.path.exists(self.frcmod_path):
                logger.info("Using user-provided frcmod: %s", self.frcmod_path)
                final_frcmod = self.frcmod_path
            else:
                try:
                    frcmod_out = self._run_parmchk2(mol2_out, temp_prefix + "_frc")
                    temp_files.append(frcmod_out)
                    final_frcmod = frcmod_out
                except Exception as e:
                    logger.warning("parmchk2 failed or not available: %s; continuing without frcmod.", e)
            
            parsed_atoms = self._parse_mol2_atoms(mol2_out)
            parsed_sorted = sorted(parsed_atoms, key=lambda x: x["index"])
            charges = [a["charge"] for a in parsed_sorted]
            atom_type_keys = [a["atom_type"] for a in parsed_sorted]
            
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                        logger.debug("Cleaned up temporary file: %s", temp_file)
                except Exception as e:
                    logger.warning("Failed to clean up temporary file %s: %s", temp_file, e)
            
            return {
                "rdkit_mol": m_prep, 
                "charges": charges, 
                "atom_type_keys": atom_type_keys,
                "frcmod": final_frcmod
            }
        except Exception as e:
            # Clean up on error
            for temp_file in temp_files:
                try:
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                except Exception:
                    pass
            raise RuntimeError(f"GAFF parameterization failed: {e}") from e
