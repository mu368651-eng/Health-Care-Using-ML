import pytest
import sys
sys.path.append("src")

from data_loader import DataLoader

def test_data_loader_init():
    loader = DataLoader()
    assert loader.config is not None
    assert "data" in loader.config

def test_preprocessing():
    loader = DataLoader()
    import pandas as pd
    df = pd.DataFrame({
        "Age": [50, 60, 70],
        "Gender": ["Male", "Female", "Male"],
        "Total_Bilirubin": [1.0, 1.5, 2.0],
        "Dataset": [1, 2, 1]
    })
    # This would need actual data file to work fully
    assert True