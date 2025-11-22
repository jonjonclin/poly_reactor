"""
High-level force-field manager abstraction.
Dispatches to OpenFF (offxml/custom offxml) or GAFF (antechamber) backends.
Provides the unified API `build_reaction_templates` used by CLI.
"""

import os
import logging
from typing import Optional, Dict, Any
from .ff_openff import OpenFFBackend
from .ff_gaff import GAFFBackend
from .io_utils import load_molecule
from .topology_utils import extract_all_topology_terms
from .template_writer import write_templates_and_map
from .mapping_utils import build_equivalences_from_maps, build_equivalences
from .charge_utils import check_integer_charge_and_fix

logger = logging.getLogger("polyreactor.ff_manager")

class FFManager:
    def __init__(self, ff_name: str = "openff", ff_path: Optional[str] = None):
        self.ff_name = ff_name.lower()
        self.ff_path = ff_path
        # Backend instances may be lazily created
        self.backend = None

    def _ensure_backend(self):
        if self.backend is not None:
            return
        if self.ff_name in ("openff", "custom_openff"):
            # ff_path can be a user-supplied .offxml; otherwise uses default openff release name
            self.backend = OpenFFBackend(offxml_path=self.ff_path)
        elif self.ff_name in ("gaff","custom_gaff"):
            self.backend = GAFFBackend(frcmod_path=self.ff_path)
        else:
            raise ValueError(f"Unsupported force field backend: {self.ff_name}")

    def parameterize_molecule(self, rdkit_mol):
        self._ensure_backend()
        return self.backend.parameterize(rdkit_mol)

    def build_reaction_templates(self,
                                reaction_smiles: str,
                                outdir: str = "polyreactor_out",
                                expand_radius: int = 2,
                                auto_fix_charge: bool = True,
                                fix_strategy: str = "even_non_h",
                                fix_max_per_atom: float = 0.05,
                                use_ff_type_mapping: bool = True,
                                use_structure_mapping: bool = True,
                                use_map_numbers: bool = True,
                                use_type_labels: bool = False) -> Dict[str, str]:
        """
        High-level pipeline: parse reaction (RDKit), parameterize both sides (OpenFF/GAFF/custom),
        check/fix charges, extract topology terms and write templates + map file.
        Returns paths to outputs.
        
        Args:
            reaction_smiles: Labeled reaction SMILES with atom map numbers (reactants>>products)
            outdir: Output directory for generated files
            expand_radius: Number of bond hops used to expand the reactive fragment when
                generating templates (0 keeps only reactive atoms).
            auto_fix_charge: Automatically fix integer charge mismatches
            fix_strategy: Strategy for charge correction (currently only "even_non_h" supported)
            fix_max_per_atom: Maximum per-atom charge correction allowed (in elementary charge units)
            use_ff_type_mapping: Use force field type labels for atom mapping
            use_structure_mapping: Use structure-based matching as fallback
            use_map_numbers: Use atom map numbers if present
            use_type_labels: Use string labels for atom/bond/angle/dihedral/improper types instead of numeric IDs
        """
        os.makedirs(outdir, exist_ok=True)
        pre_rd, post_rd = load_molecule(reaction_smiles)
        if pre_rd is None or post_rd is None:
            raise ValueError("reaction_smiles must contain '>>' with reactants and products.")

        # Parameterize
        self._ensure_backend()
        logger.info("Parameterizing pre template with %s", self.ff_name)
        pre_param = self.backend.parameterize(pre_rd)
        logger.info("Parameterizing post template with %s", self.ff_name)
        post_param = self.backend.parameterize(post_rd)

        # Charge check & fix (this modifies charges in-place in the parameterized structures)
        check_integer_charge_and_fix(pre_param, post_param,
                                     auto_fix=auto_fix_charge,
                                     strategy=fix_strategy,
                                     max_per_atom=fix_max_per_atom)

        # Extract topology terms
        pre_top = extract_all_topology_terms(pre_param['rdkit_mol'])
        post_top = extract_all_topology_terms(post_param['rdkit_mol'])

        # Build equivalences using selected strategies
        equivalences = []
        if use_map_numbers:
            # Try map numbers first
            equivalences = build_equivalences_from_maps(pre_param['rdkit_mol'], post_param['rdkit_mol'])
            if equivalences:
                logger.info("Using atom map numbers for atom mapping")
        
        if not equivalences:
            # Use advanced mapping strategies
            equivalences = build_equivalences(
                pre_param['rdkit_mol'], post_param['rdkit_mol'],
                pre_param, post_param,
                use_ff_types=use_ff_type_mapping,
                use_structure=use_structure_mapping
            )

        # Write templates
        outputs = write_templates_and_map(
            pre_param, post_param, pre_top, post_top, equivalences, outdir, expand_radius=expand_radius,
            use_type_labels=use_type_labels
        )
        return outputs
    
    def build_reaction_templates_from_files(self,
                                           reactants_path: str,
                                           products_path: str,
                                           outdir: str = "polyreactor_out",
                                           expand_radius: int = 2,
                                           auto_fix_charge: bool = True,
                                           fix_strategy: str = "even_non_h",
                                           fix_max_per_atom: float = 0.05,
                                           use_ff_type_mapping: bool = True,
                                           use_structure_mapping: bool = True,
                                           use_map_numbers: bool = True,
                                           use_type_labels: bool = False) -> Dict[str, str]:
        """
        High-level pipeline for building templates from separate reactant and product files.
        Supports file formats: .pdb, .mol2, .mol, .sdf, .xyz, or SMILES strings.
        Multiple molecules can be specified separated by '.' or ';'.
        
        Args:
            reactants_path: Path to reactant file(s) or SMILES string
            products_path: Path to product file(s) or SMILES string
            outdir: Output directory for generated files
            expand_radius: Number of bond hops used to expand the reactive fragment when generating templates
            auto_fix_charge: Automatically fix integer charge mismatches
            fix_strategy: Strategy for charge correction (currently only "even_non_h" supported)
            fix_max_per_atom: Maximum per-atom charge correction allowed (in elementary charge units)
            use_ff_type_mapping: Use force field type labels for atom mapping
            use_structure_mapping: Use structure-based matching as fallback
            use_map_numbers: Use atom map numbers if present in files
            use_type_labels: Use string labels for atom/bond/angle/dihedral/improper types instead of numeric IDs
        """
        from .io_utils import load_molecule
        
        os.makedirs(outdir, exist_ok=True)
        
        # Load reactant molecules (can be multiple)
        pre_mols = []
        for reactant_str in reactants_path.replace(';', ',').split(','):
            reactant_str = reactant_str.strip()
            if not reactant_str:
                continue
            mol, _ = load_molecule(reactant_str, sanitize=True)
            if mol is None:
                raise ValueError(f"Failed to load reactant: {reactant_str}")
            pre_mols.append(mol)
        
        # Load product molecules (can be multiple)
        post_mols = []
        for product_str in products_path.replace(';', ',').split(','):
            product_str = product_str.strip()
            if not product_str:
                continue
            mol, _ = load_molecule(product_str, sanitize=True)
            if mol is None:
                raise ValueError(f"Failed to load product: {product_str}")
            post_mols.append(mol)
        
        # Combine multiple molecules if needed
        def combine_list(mlist):
            if not mlist:
                return None
            from rdkit import Chem
            cm = mlist[0]
            for m in mlist[1:]:
                cm = Chem.CombineMols(cm, m)
            return cm
        
        pre_rd = combine_list(pre_mols)
        post_rd = combine_list(post_mols)
        
        if pre_rd is None or post_rd is None:
            raise ValueError("Failed to load reactants or products")

        # Parameterize
        self._ensure_backend()
        logger.info("Parameterizing pre template with %s", self.ff_name)
        pre_param = self.backend.parameterize(pre_rd)
        logger.info("Parameterizing post template with %s", self.ff_name)
        post_param = self.backend.parameterize(post_rd)

        # Charge check & fix
        check_integer_charge_and_fix(pre_param, post_param,
                                     auto_fix=auto_fix_charge,
                                     strategy=fix_strategy,
                                     max_per_atom=fix_max_per_atom)

        # Extract topology terms
        pre_top = extract_all_topology_terms(pre_param['rdkit_mol'])
        post_top = extract_all_topology_terms(post_param['rdkit_mol'])

        # Build equivalences using selected strategies
        equivalences = []
        if use_map_numbers:
            # Try map numbers first
            equivalences = build_equivalences_from_maps(pre_param['rdkit_mol'], post_param['rdkit_mol'])
            if equivalences:
                logger.info("Using atom map numbers for atom mapping")
        
        if not equivalences:
            # Use advanced mapping strategies
            equivalences = build_equivalences(
                pre_param['rdkit_mol'], post_param['rdkit_mol'],
                pre_param, post_param,
                use_ff_types=use_ff_type_mapping,
                use_structure=use_structure_mapping
            )

        # Write templates
        outputs = write_templates_and_map(
            pre_param, post_param, pre_top, post_top, equivalences, outdir, expand_radius=expand_radius,
            use_type_labels=use_type_labels
        )
        return outputs
