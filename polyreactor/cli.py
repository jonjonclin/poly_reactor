#!/usr/bin/env python3
"""
Command-line interface for polyreactor
Simple entrypoint to build REACTER/LAMMPS pre/post templates from atom-labeled SMILES or structure files.
"""
import argparse
import logging
import os
from polyreactor.core.ff_manager import FFManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("polyreactor.cli")

def main():
    p = argparse.ArgumentParser(prog="polyreactor",
                                description="Build REACTER/LAMMPS pre/post templates from atom-labeled SMILES or structure files.")
    
    # Input options: either --reaction (SMILES) or --reactants + --products (files/SMILES)
    p.add_argument("--reaction", "-r",
                    help="Labeled reaction SMILES: reactants>>products (include atom map numbers). Mutually exclusive with --reactants/--products.")
    p.add_argument("--reactants", 
                    help="Reactant molecule(s): file path (.pdb, .mol2, .mol, .sdf, .xyz) or SMILES. Multiple molecules separated by '.' or ';'. Requires --products.")
    p.add_argument("--products",
                    help="Product molecule(s): file path (.pdb, .mol2, .mol, .sdf, .xyz) or SMILES. Multiple molecules separated by '.' or ';'. Requires --reactants.")
    
    p.add_argument("--ff", choices=["openff","gaff","custom_openff","custom_gaff"], default="openff",
                help="Force field backend to use.")
    p.add_argument("--ff-path", default=None, help="Path to custom FF definition (.offxml or .frcmod) when using custom_... option.")
    p.add_argument("--outdir", "-o", default="polyreactor_out", help="Output directory.")
    p.add_argument("--expand-radius", type=int, default=2,
                   help="Size of the fragments (in bond hops) used when generating pre/post-reaction templates.")
    p.add_argument("--use-antechamber", action="store_true", help="Force use of antechamber/GAFF (if available).")
    p.add_argument("--auto-fix-charge", action="store_true", help="Automatically apply integer-charge correction if needed.")
    p.add_argument("--fix-max-per-atom", type=float, default=0.05, help="Max per-atom charge correction allowed (e).")
    p.add_argument("--mapping-strategy", choices=["all", "maps", "ff_types", "structure"], default="all",
                help="Atom mapping strategy: 'all' (try all), 'maps' (atom map numbers only), 'ff_types' (force field types only), 'structure' (MCS only).")
    p.add_argument("--use-ff-type-mapping", action="store_true", default=True,
                help="Use force field type labels for atom mapping (ensures consistency with system FF types). Default: True.")
    p.add_argument("--use-type-labels", action="store_true",
                help="Use string labels for atom/bond/angle/dihedral/improper types instead of numeric IDs.")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    
    # Determine input method
    if args.reaction:
        if args.reactants or args.products:
            p.error("--reaction cannot be used together with --reactants or --products.")
        logger.info("Loading reaction from SMILES: %s", args.reaction)
        reaction_input = args.reaction
        reactants_input = None
        products_input = None
    elif args.reactants and args.products:
        logger.info("Loading reactants from: %s", args.reactants)
        logger.info("Loading products from: %s", args.products)
        reaction_input = None
        reactants_input = args.reactants
        products_input = args.products
    else:
        p.error("Either --reaction or both --reactants and --products must be provided.")

    ffm = FFManager(args.ff, ff_path=args.ff_path)
    
    # Determine mapping strategy flags
    use_ff_types = args.use_ff_type_mapping and args.mapping_strategy in ("all", "ff_types")
    use_structure = args.mapping_strategy in ("all", "structure")
    use_maps = args.mapping_strategy in ("all", "maps")
    
    # call high-level pipeline
    if reaction_input:
        result = ffm.build_reaction_templates(
            reaction_smiles=reaction_input,
            outdir=args.outdir,
            expand_radius=args.expand_radius,
            auto_fix_charge=args.auto_fix_charge,
            fix_max_per_atom=args.fix_max_per_atom,
            use_ff_type_mapping=use_ff_types,
            use_structure_mapping=use_structure,
            use_map_numbers=use_maps,
            use_type_labels=args.use_type_labels
        )
    else:
        result = ffm.build_reaction_templates_from_files(
            reactants_path=reactants_input,
            products_path=products_input,
            outdir=args.outdir,
            expand_radius=args.expand_radius,
            auto_fix_charge=args.auto_fix_charge,
            fix_max_per_atom=args.fix_max_per_atom,
            use_ff_type_mapping=use_ff_types,
            use_structure_mapping=use_structure,
            use_map_numbers=use_maps,
            use_type_labels=args.use_type_labels
        )
    logger.info("Done. Outputs: %s", result)

if __name__ == "__main__":
    main()
