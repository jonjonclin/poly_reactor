"""
Charge utilities: sum, integer-check, and automatic integer-charge correction.
"""

import logging
from typing import List, Dict, Any
from .mapping_utils import get_element_symbols_from_rdkit
logger = logging.getLogger("polyreactor.charge_utils")

def sum_charges(charges: List[float]) -> float:
    return float(sum(charges))

def integer_total_from_charges(charges: List[float], tol: float = 1e-6):
    s = sum_charges(charges); nearest = int(round(s)); remainder = s - nearest
    if abs(remainder) > tol:
        return nearest, remainder
    else:
        return nearest, 0.0

def fix_total_charge(charges: List[float], atoms: List[str], strategy: str = "even_non_h", max_per_atom: float = 0.05) -> List[float]:
    """
    Adjust charges to ensure their sum is exactly the nearest integer.
    Distributes the residual error according to the strategy.
    """
    s = sum(charges)
    nearest = int(round(s))
    remainder = nearest - s # We want to ADD this to the charges to reach nearest
    
    if abs(remainder) < 1e-12:
        return charges

    logger.info("Fixing total charge: sum=%.6f, target=%d, correction=%.6f", s, nearest, remainder)
    
    # Identify targets
    if strategy == "even_non_h":
        targets = [i for i, e in enumerate(atoms) if e.lower() != "h"]
        if not targets:
            targets = list(range(len(charges)))
    else:
        # Default fallback
        targets = [i for i, e in enumerate(atoms) if e.lower() != "h"]
        if not targets:
            targets = list(range(len(charges)))
            
    per_atom = remainder / float(len(targets))
    
    if abs(per_atom) > max_per_atom:
        logger.warning("Charge correction per atom (%.6f) exceeds limit (%.6f). Skipping fix.", per_atom, max_per_atom)
        return charges
        
    new_charges = list(charges)
    for idx in targets:
        new_charges[idx] += per_atom
        
    return new_charges

def check_integer_charge_and_fix(pre_param: Dict[str,Any], post_param: Dict[str,Any],
                                auto_fix: bool = True, strategy: str = "even_non_h", max_per_atom: float = 0.05):
    """
    Ensure integer total-charge consistency between pre and post; if mismatch and auto_fix True,
    attempt to distribute the integer correction across post_param atoms according to strategy.
    Modifies post_param['charges'] in-place if fix applied.
    
    Args:
        strategy: Charge distribution strategy. Currently only "even_non_h" is supported
                 (distribute evenly across non-hydrogen atoms).
    """
    # Extract charges with proper fallback logic
    def _extract_charges(param_dict):
        if "charges" in param_dict and param_dict["charges"] is not None:
            return param_dict["charges"]
        elif "openff_mol" in param_dict and param_dict["openff_mol"] is not None:
            off_mol = param_dict["openff_mol"]
            if hasattr(off_mol, "partial_charges") and off_mol.partial_charges is not None:
                return off_mol.partial_charges
        raise ValueError("Could not extract charges from parameterized molecule. Missing 'charges' key or openff_mol.partial_charges.")
    
    pre_charges_raw = _extract_charges(pre_param)
    post_charges_raw = _extract_charges(post_param)
    
    # convert to float lists if necessary
    pre_charges = [float(c.m_as(unit=None)) if hasattr(c, "m_as") else float(c) for c in pre_charges_raw]
    post_charges = [float(c.m_as(unit=None)) if hasattr(c, "m_as") else float(c) for c in post_charges_raw]

    # 1. Fix individual molecule total charges (precision issues)
    if auto_fix:
        pre_elems = get_element_symbols_from_rdkit(pre_param["rdkit_mol"])
        post_elems = get_element_symbols_from_rdkit(post_param["rdkit_mol"])
        
        pre_charges = fix_total_charge(pre_charges, pre_elems, strategy, max_per_atom)
        post_charges = fix_total_charge(post_charges, post_elems, strategy, max_per_atom)
        
        # Update params with fixed charges
        pre_param['charges'] = pre_charges
        post_param['charges'] = post_charges

    pre_int, pre_rem = integer_total_from_charges(pre_charges)
    post_int, post_rem = integer_total_from_charges(post_charges)
    
    if pre_rem != 0.0 or post_rem != 0.0:
        logger.warning("Non-integer total charge remainders found even after fix attempt: pre=%s post=%s", pre_rem, post_rem)
        
    diff = post_int - pre_int
    if diff == 0:
        logger.info("Integer total charges are consistent: %d", pre_int)
        return True
    else:
        logger.warning("Integer charge mismatch: pre=%d post=%d diff=%d", pre_int, post_int, diff)
        if not auto_fix:
            return False
            
        correction_int = pre_int - post_int
        post_elems = get_element_symbols_from_rdkit(post_param["rdkit_mol"])
        
        # Apply strategy for selecting target atoms
        if strategy == "even_non_h":
            targets = [i for i, e in enumerate(post_elems) if e.lower() != "h"]
            if not targets:
                targets = list(range(len(post_charges)))
        else:
            logger.warning("Unknown strategy '%s', defaulting to 'even_non_h'", strategy)
            targets = [i for i, e in enumerate(post_elems) if e.lower() != "h"]
            if not targets:
                targets = list(range(len(post_charges)))
                
        per_atom = float(correction_int) / float(len(targets))
        if abs(per_atom) > max_per_atom:
            logger.warning("Per-atom correction (%.4f e) exceeds max_per_atom %.4f — not auto-applying.", per_atom, max_per_atom)
            return False
            
        for idx in targets:
            post_charges[idx] += per_atom
            
        post_param['charges'] = post_charges
        # pre_param['charges'] is already updated from step 1
        
        logger.info("Applied integer correction of %d e distributed by %s (per atom %.4f e).", correction_int, strategy, per_atom)
        return True
