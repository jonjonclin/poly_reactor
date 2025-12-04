import os
import shutil
import pytest
from polyreactor.core.ff_manager import FFManager

def test_full_workflow_openff():
    # Simple reaction: C -> C (dummy identity reaction for testing flow)
    # Using [C:1]>>[C:1]
    
    # Ensure OpenFF is available, otherwise skip
    try:
        import openff.toolkit
    except ImportError:
        pytest.skip("OpenFF Toolkit not installed")

    manager = FFManager(ff_name="openff")
    
    outdir = "tests/test_output_openff"
    if os.path.exists(outdir):
        shutil.rmtree(outdir)
        
    try:
        outputs = manager.build_reaction_templates(
            reaction_smiles="[H][C:1]([H])([H])[H]>>[H][C:1]([H])([H])[H]",
            outdir=outdir,
            expand_radius=0
        )
        
        assert os.path.exists(outputs["pre_molecule"])
        assert os.path.exists(outputs["post_molecule"])
        assert os.path.exists(outputs["map_file"])
        assert os.path.exists(outputs["types_map"])
        
    finally:
        if os.path.exists(outdir):
            shutil.rmtree(outdir)
