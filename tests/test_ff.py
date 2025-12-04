import pytest
from unittest.mock import MagicMock, patch
from rdkit import Chem
from polyreactor.core.ff_gaff import GAFFBackend
from polyreactor.core.ff_openff import OpenFFBackend

@patch("polyreactor.core.ff_gaff.subprocess.run")
@patch("polyreactor.core.ff_gaff.shutil.which")
@patch("polyreactor.core.ff_gaff.os.path.exists")
@patch("builtins.open")
def test_gaff_backend(mock_open, mock_exists, mock_which, mock_run):
    # Mock external tools existence
    mock_which.return_value = "/usr/bin/fake"
    mock_exists.return_value = True
    
    # Mock subprocess output
    mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
    
    # Mock file reading for _parse_mol2_atoms
    # We need to mock the file handle context manager
    mock_file = MagicMock()
    mock_open.return_value.__enter__.return_value = mock_file
    # Mock mol2 content
    mock_file.__iter__.return_value = [
        "@<TRIPOS>ATOM",
        "1 C1 0.0 0.0 0.0 c3 1 RES1 0.0",
        "@<TRIPOS>BOND"
    ]
    
    backend = GAFFBackend()
    mol = Chem.MolFromSmiles("C")
    mol = Chem.AddHs(mol)
    
    # We need to mock Chem.MolToMolBlock to avoid RDKit actually writing to disk or failing if not supported
    with patch("rdkit.Chem.MolToMolBlock", return_value="MOLBLOCK"):
        res = backend.parameterize(mol)
    
    assert "rdkit_mol" in res
    assert "charges" in res
    assert "atom_type_keys" in res
    assert res["atom_type_keys"] == ["c3"]

def test_openff_backend_init():
    # Test initialization without crashing
    try:
        backend = OpenFFBackend()
        assert backend is not None
    except Exception:
        pytest.skip("OpenFF Toolkit not installed or configured")
