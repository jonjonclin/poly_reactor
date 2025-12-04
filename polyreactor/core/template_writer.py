"""
Write LAMMPS pre/post molecule templates and map file.
This file uses the parameterized dicts returned by FF backends.
"""

import os
import json
from typing import Dict, List, Tuple, Any, Set
from rdkit import Chem
from .mapping_utils import get_element_symbols_from_rdkit

CHARGE_TOLERANCE = 5e-4

def _build_adjacency(mol: Chem.Mol) -> Dict[int, Dict[int, Tuple[Chem.rdchem.BondType, bool]]]:
    adjacency: Dict[int, Dict[int, Tuple[Chem.rdchem.BondType, bool]]] = {
        idx: {} for idx in range(mol.GetNumAtoms())
    }
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        signature = (bond.GetBondType(), bond.GetIsAromatic())
        adjacency[i][j] = signature
        adjacency[j][i] = signature
    return adjacency

def _identify_reactive_atoms(pre_mol: Chem.Mol,
                             post_mol: Chem.Mol,
                             adj_pre: Dict[int, Dict[int, Tuple[Chem.rdchem.BondType, bool]]],
                             adj_post: Dict[int, Dict[int, Tuple[Chem.rdchem.BondType, bool]]],
                             pre_to_post: Dict[int, int],
                             post_to_pre: Dict[int, int]) -> Tuple[Set[int], Set[int]]:
    if not pre_to_post:
        return set(range(pre_mol.GetNumAtoms())), set(range(post_mol.GetNumAtoms()))

    reactive_pre: Set[int] = {idx for idx in range(pre_mol.GetNumAtoms()) if idx not in pre_to_post}
    reactive_post: Set[int] = {idx for idx in range(post_mol.GetNumAtoms()) if idx not in post_to_pre}

    for pre_idx, post_idx in pre_to_post.items():
        pre_atom = pre_mol.GetAtomWithIdx(pre_idx)
        post_atom = post_mol.GetAtomWithIdx(post_idx)

        if pre_atom.GetFormalCharge() != post_atom.GetFormalCharge():
            reactive_pre.add(pre_idx)
            reactive_post.add(post_idx)

        pre_neighbors = adj_pre.get(pre_idx, {})
        post_neighbors = adj_post.get(post_idx, {})

        for nbr_idx, bond_sig in pre_neighbors.items():
            mapped_post_neighbor = pre_to_post.get(nbr_idx)
            if mapped_post_neighbor is None:
                reactive_pre.update({pre_idx, nbr_idx})
                reactive_post.add(post_idx)
                continue

            post_bond_sig = post_neighbors.get(mapped_post_neighbor)
            if post_bond_sig is None or post_bond_sig != bond_sig:
                reactive_pre.update({pre_idx, nbr_idx})
                reactive_post.update({post_idx, mapped_post_neighbor})

        for nbr_idx, bond_sig in post_neighbors.items():
            mapped_pre_neighbor = post_to_pre.get(nbr_idx)
            if mapped_pre_neighbor is None:
                reactive_post.update({post_idx, nbr_idx})
                reactive_pre.add(pre_idx)
                continue

            pre_bond_sig = pre_neighbors.get(mapped_pre_neighbor)
            if pre_bond_sig is None or pre_bond_sig != bond_sig:
                reactive_post.update({post_idx, nbr_idx})
                reactive_pre.update({pre_idx, mapped_pre_neighbor})

    if not reactive_pre:
        reactive_pre = set(range(pre_mol.GetNumAtoms()))
    if not reactive_post:
        reactive_post = set(range(post_mol.GetNumAtoms()))

    return reactive_pre, reactive_post

def _expand_atoms(num_atoms: int,
                  adjacency: Dict[int, Dict[int, Tuple[Chem.rdchem.BondType, bool]]],
                  seed_atoms: Set[int],
                  radius: int) -> Set[int]:
    if num_atoms == 0:
        return set()
    if not seed_atoms:
        seed_atoms = set(range(num_atoms))
    radius = max(0, radius)
    selected = set(seed_atoms)
    frontier = set(seed_atoms)
    for _ in range(radius):
        if not frontier:
            break
        next_frontier: Set[int] = set()
        for idx in frontier:
            for neighbor in adjacency.get(idx, {}):
                if neighbor not in selected:
                    selected.add(neighbor)
                    next_frontier.add(neighbor)
        frontier = next_frontier
    return selected

def _filter_and_remap_terms(terms: List[Tuple[int, ...]],
                            idx_map: Dict[int, int]) -> List[Tuple[int, ...]]:
    remapped: List[Tuple[int, ...]] = []
    for term in terms:
        if all(idx in idx_map for idx in term):
            remapped.append(tuple(idx_map[idx] for idx in term))
    return remapped

def _build_fragment_data(mol: Chem.Mol,
                         charges: List[float],
                         atom_keys: List[str],
                         topology: Dict[str, List[Tuple[int, ...]]],
                         selected_indices: Set[int]) -> Dict[str, Any]:
    if not selected_indices:
        raise ValueError("No atoms selected for fragment generation.")
    total_atoms = mol.GetNumAtoms()
    if len(charges) < total_atoms:
        raise ValueError("Charges array length is smaller than the number of atoms.")
    sorted_indices = sorted(selected_indices)
    idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}
    conf = mol.GetConformer() if mol.GetNumConformers() else None
    coords: List[Tuple[float, float, float]] = []
    for old_idx in sorted_indices:
        if conf:
            pos = conf.GetAtomPosition(old_idx)
            coords.append((pos.x, pos.y, pos.z))
        else:
            coords.append((0.0, 0.0, 0.0))
    if not atom_keys or len(atom_keys) < total_atoms:
        keys_source = get_element_symbols_from_rdkit(mol)
    else:
        keys_source = atom_keys
    fragment_atom_keys = [
        keys_source[idx] if idx < len(keys_source) else mol.GetAtomWithIdx(idx).GetSymbol()
        for idx in sorted_indices
    ]
    fragment_charges = [charges[idx] for idx in sorted_indices]
    fragment_topology = {
        "bonds": _filter_and_remap_terms(topology["bonds"], idx_map),
        "angles": _filter_and_remap_terms(topology["angles"], idx_map),
        "dihedrals": _filter_and_remap_terms(topology["dihedrals"], idx_map),
        "impropers": _filter_and_remap_terms(topology.get("impropers", []), idx_map),
    }
    return {
        "n_atoms": len(sorted_indices),
        "coords": coords,
        "atom_keys": fragment_atom_keys,
        "charges": fragment_charges,
        "topology": fragment_topology,
        "index_map": idx_map,
        "original_indices": sorted_indices,
    }

def write_templates_and_map(pre_param: Dict[str,Any],
                            post_param: Dict[str,Any],
                            pre_top: Dict[str,Any],
                            post_top: Dict[str,Any],
                            equivalences: List[Tuple[int,int]],
                            outdir: str,
                            expand_radius: int = 2,
                            use_type_labels: bool = False) -> Dict[str,str]:
    os.makedirs(outdir, exist_ok=True)
    
    # Validate required keys
    if "rdkit_mol" not in pre_param or "rdkit_mol" not in post_param:
        raise ValueError("Missing 'rdkit_mol' in parameter dictionaries")
    if "charges" not in pre_param or "charges" not in post_param:
        raise ValueError("Missing 'charges' in parameter dictionaries")
    
    pre_mol = pre_param["rdkit_mol"]
    post_mol = post_param["rdkit_mol"]
    pre_charges = pre_param["charges"]
    post_charges = post_param["charges"]
    
    if pre_mol is None or post_mol is None:
        raise ValueError("rdkit_mol cannot be None")
    if pre_charges is None or post_charges is None:
        raise ValueError("charges cannot be None")

    # assign atom type keys lists
    pre_atom_keys_full = pre_param.get("atom_type_keys") or get_element_symbols_from_rdkit(pre_mol)
    post_atom_keys_full = post_param.get("atom_type_keys") or get_element_symbols_from_rdkit(post_mol)

    # Build adjacency and determine fragments around reaction center
    adj_pre = _build_adjacency(pre_mol)
    adj_post = _build_adjacency(post_mol)

    pre_to_post: Dict[int, int] = {}
    post_to_pre: Dict[int, int] = {}
    for pre_idx, post_idx in equivalences:
        pre_zero = pre_idx - 1
        post_zero = post_idx - 1
        if pre_zero < 0 or post_zero < 0:
            continue
        if pre_zero >= pre_mol.GetNumAtoms() or post_zero >= post_mol.GetNumAtoms():
            continue
        pre_to_post[pre_zero] = post_zero
        post_to_pre[post_zero] = pre_zero

    reactive_pre, reactive_post = _identify_reactive_atoms(
        pre_mol, post_mol, adj_pre, adj_post, pre_to_post, post_to_pre
    )
    radius = max(0, expand_radius)
    pre_selected = _expand_atoms(pre_mol.GetNumAtoms(), adj_pre, reactive_pre, radius)
    post_selected = _expand_atoms(post_mol.GetNumAtoms(), adj_post, reactive_post, radius)

    pre_fragment = _build_fragment_data(pre_mol, pre_charges, pre_atom_keys_full, pre_top, pre_selected)
    post_fragment = _build_fragment_data(post_mol, post_charges, post_atom_keys_full, post_top, post_selected)

    pre_total_charge = sum(pre_fragment["charges"])
    post_total_charge = sum(post_fragment["charges"])
    if abs(pre_total_charge - post_total_charge) > CHARGE_TOLERANCE:
        raise ValueError(
            f"Fragment charges differ between pre ({pre_total_charge:.6f}) and post ({post_total_charge:.6f})."
        )

    pre_atom_keys = pre_fragment["atom_keys"]
    post_atom_keys = post_fragment["atom_keys"]

    # create numeric atom type mapping (unique textual keys -> numeric IDs or labels)
    def assign_type_ids(atom_keys, use_labels):
        unique = []
        for k in atom_keys:
            if k not in unique:
                unique.append(k)
        
        if use_labels:
            mapping = {k: k for k in unique}
        else:
            mapping = {k: i+1 for i,k in enumerate(unique)}
            
        type_ids = [mapping[k] for k in atom_keys]
        return mapping, type_ids

    pre_atom_map, pre_atom_ids = assign_type_ids(pre_atom_keys, use_type_labels)
    post_atom_map, post_atom_ids = assign_type_ids(post_atom_keys, use_type_labels)

    # Build bond/angle/dihedral type ids from atom types in template
    def build_topo_ids(atom_ids, bonds, angles, dihedrals, impropers, use_labels):
        bond_map = {}; angle_map = {}; dihedral_map = {}; improper_map = {}
        bond_ids = []; angle_ids = []; dihedral_ids = []; improper_ids = []
        
        def get_id(map_dict, key_s):
            if key_s not in map_dict:
                if use_labels:
                    map_dict[key_s] = key_s
                else:
                    map_dict[key_s] = len(map_dict) + 1
            return map_dict[key_s]

        for (i,j) in bonds:
            # If using labels, atom_ids are strings. If not, they are ints.
            # We sort to canonicalize.
            # If strings, sorted() works alphabetically.
            # If ints, sorted() works numerically.
            # We convert to str for the key construction to be safe/consistent.
            a1 = atom_ids[i]
            a2 = atom_ids[j]
            # Sort to ensure canonical order (e.g. 1-2 vs 2-1, or C-O vs O-C)
            # If mixed types (shouldn't happen), str() ensures comparison works? 
            # Actually a1, a2 are either both int or both str.
            if a1 < a2:
                key = (a1, a2)
            else:
                key = (a2, a1)
            
            key_s = f"b_{key[0]}_{key[1]}"
            bond_ids.append(get_id(bond_map, key_s))

        for (i,j,k) in angles:
            a1, a2, a3 = atom_ids[i], atom_ids[j], atom_ids[k]
            # Angle center is j. i and k can be swapped.
            if a1 < a3:
                key = (a1, a2, a3)
            else:
                key = (a3, a2, a1)
            key_s = f"a_{key[0]}_{key[1]}_{key[2]}"
            angle_ids.append(get_id(angle_map, key_s))

        for (i,j,k,l) in dihedrals:
            a1, a2, a3, a4 = atom_ids[i], atom_ids[j], atom_ids[k], atom_ids[l]
            # Dihedral i-j-k-l. Can be swapped to l-k-j-i.
            if a1 < a4:
                key = (a1, a2, a3, a4)
            elif a1 > a4:
                key = (a4, a3, a2, a1)
            else:
                # a1 == a4, check a2 vs a3
                if a2 < a3:
                    key = (a1, a2, a3, a4)
                else:
                    key = (a4, a3, a2, a1)
            key_s = f"d_{key[0]}_{key[1]}_{key[2]}_{key[3]}"
            dihedral_ids.append(get_id(dihedral_map, key_s))

        for (i,j,k,l) in impropers:
            # Impropers: i is center, j,k,l are neighbors.
            # Neighbors should be sorted.
            neighbors = sorted([atom_ids[j], atom_ids[k], atom_ids[l]])
            key_s = f"i_{atom_ids[i]}_{neighbors[0]}_{neighbors[1]}_{neighbors[2]}"
            improper_ids.append(get_id(improper_map, key_s))
            
        return bond_map, angle_map, dihedral_map, improper_map, bond_ids, angle_ids, dihedral_ids, improper_ids

    pre_top_fragment = pre_fragment["topology"]
    post_top_fragment = post_fragment["topology"]

    pre_bmap, pre_amap, pre_dmap, pre_imap, pre_bids, pre_aids, pre_dids, pre_iids = build_topo_ids(
        pre_atom_ids, pre_top_fragment["bonds"], pre_top_fragment["angles"], pre_top_fragment["dihedrals"], pre_top_fragment.get("impropers", []), use_type_labels
    )
    post_bmap, post_amap, post_dmap, post_imap, post_bids, post_aids, post_dids, post_iids = build_topo_ids(
        post_atom_ids, post_top_fragment["bonds"], post_top_fragment["angles"], post_top_fragment["dihedrals"], post_top_fragment.get("impropers", []), use_type_labels
    )

    # Write strict LAMMPS molecule files
    def write_molecule_file(fragment, atom_ids, bonds, bond_ids, angles, angle_ids, dihedrals, dihedral_ids, impropers, improper_ids, path, name):
        n_atoms = fragment["n_atoms"]
        coords = fragment["coords"]
        charges = fragment["charges"]
        lines = []
        lines.append(f"# LAMMPS molecule template {name}")
        lines.append(f"{n_atoms} atoms")
        lines.append(f"{len(bonds)} bonds")
        lines.append(f"{len(angles)} angles")
        lines.append(f"{len(dihedrals)} dihedrals")
        lines.append(f"{len(impropers)} impropers")
        lines.append("")
        lines.append("Atoms")
        for i in range(n_atoms):
            t = atom_ids[i]
            q = charges[i]
            x,y,z = coords[i]
            lines.append(f"{i+1} {t} {q:.6f} {x:.6f} {y:.6f} {z:.6f}")
        lines.append("")
        lines.append("Bonds")
        for idx,(a1,a2) in enumerate(bonds, start=1):
            bt = bond_ids[idx-1] if idx-1 < len(bond_ids) else 1
            lines.append(f"{idx} {bt} {a1+1} {a2+1}")
        lines.append("")
        lines.append("Angles")
        for idx,(i,j,k) in enumerate(angles, start=1):
            at = angle_ids[idx-1] if idx-1 < len(angle_ids) else 1
            lines.append(f"{idx} {at} {i+1} {j+1} {k+1}")
        lines.append("")
        lines.append("Dihedrals")
        for idx,(i,j,k,l) in enumerate(dihedrals, start=1):
            dt = dihedral_ids[idx-1] if idx-1 < len(dihedral_ids) else 1
            lines.append(f"{idx} {dt} {i+1} {j+1} {k+1} {l+1}")
        lines.append("")
        lines.append("Impropers")
        for idx,(i,j,k,l) in enumerate(impropers, start=1):
            it = improper_ids[idx-1] if idx-1 < len(improper_ids) else 1
            lines.append(f"{idx} {it} {i+1} {j+1} {k+1} {l+1}")
        lines.append("")
        lines.append("Coords")
        for x,y,z in coords:
            lines.append(f"{x:.6f} {y:.6f} {z:.6f}")
        with open(path, "w") as fh:
            fh.write("\n".join(lines))

    pre_path = os.path.join(outdir, "pre.molecule")
    post_path = os.path.join(outdir, "post.molecule")
    write_molecule_file(
        pre_fragment,
        pre_atom_ids,
        pre_top_fragment["bonds"],
        pre_bids,
        pre_top_fragment["angles"],
        pre_aids,
        pre_top_fragment["dihedrals"],
        pre_dids,
        pre_top_fragment.get("impropers", []),
        pre_iids,
        pre_path,
        "pre",
    )
    write_molecule_file(
        post_fragment,
        post_atom_ids,
        post_top_fragment["bonds"],
        post_bids,
        post_top_fragment["angles"],
        post_aids,
        post_top_fragment["dihedrals"],
        post_dids,
        post_top_fragment.get("impropers", []),
        post_iids,
        post_path,
        "post",
    )

    # Map file
    map_path = os.path.join(outdir, "map_file.txt")
    filtered_equivalences: List[Tuple[int, int]] = []
    pre_idx_map = pre_fragment["index_map"]
    post_idx_map = post_fragment["index_map"]
    for pre_idx, post_idx in equivalences:
        pre_zero = pre_idx - 1
        post_zero = post_idx - 1
        if pre_zero in pre_idx_map and post_zero in post_idx_map:
            filtered_equivalences.append((pre_idx_map[pre_zero] + 1, post_idx_map[post_zero] + 1))

    with open(map_path, "w") as fh:
        fh.write("# pre_index post_index (1-based)\n")
        for a,b in filtered_equivalences:
            fh.write(f"{a} {b}\n")
    # Types map JSON
    types = {
        "pre": {"atom_type_map": pre_atom_map, "bond_type_map": pre_bmap, "angle_type_map": pre_amap, "dihedral_type_map": pre_dmap, "improper_type_map": pre_imap},
        "post": {"atom_type_map": post_atom_map, "bond_type_map": post_bmap, "angle_type_map": post_amap, "dihedral_type_map": post_dmap, "improper_type_map": post_imap}
    }
    types_path = os.path.join(outdir, "types_map.json")
    with open(types_path, "w") as fh:
        json.dump(types, fh, indent=2)

    # Report JSON
    report = {
        "pre_molecule": pre_path,
        "post_molecule": post_path,
        "map_file": map_path,
        "types_map": types_path
    }
    
    # Save Force Field Parameters (if available)
    ff_params = {
        "pre": pre_param.get("ff_parameters", {}),
        "post": post_param.get("ff_parameters", {})
    }
    if ff_params["pre"] or ff_params["post"]:
        params_path = os.path.join(outdir, "ff_parameters.json")
        with open(params_path, "w") as fh:
            json.dump(ff_params, fh, indent=2)
        report["ff_parameters"] = params_path
        
    # Save Intermediate Info (Charges, Atom Types) for debugging
    debug_info = {
        "pre": {
            "atom_keys": pre_atom_keys,
            "charges": pre_fragment["charges"],
            "original_indices": pre_fragment["original_indices"]
        },
        "post": {
            "atom_keys": post_atom_keys,
            "charges": post_fragment["charges"],
            "original_indices": post_fragment["original_indices"]
        }
    }
    debug_path = os.path.join(outdir, "debug_intermediates.json")
    with open(debug_path, "w") as fh:
        json.dump(debug_info, fh, indent=2)
    report["debug_info"] = debug_path

    report_path = os.path.join(outdir, "report.json")
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2)

    return report
