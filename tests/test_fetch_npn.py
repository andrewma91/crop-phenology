import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fetch_npn import NpnClient

def test_list_species_finds_match_when_a_column_is_missing():
    client = NpnClient("test")
    fake_data = [{"genus": "Malus", "species": "domestica", "species_id": 1}, {"genus": "Prunus", "species": "avium", "species_id": 2}]
    with patch.object(client, "_get") as mock_get:
        mock_get.return_value = MagicMock(json=lambda: fake_data)
        result = client.list_species("malus")
    assert len(result) == 1, f"expected 1 match, got {len(result)}"
    assert result.iloc[0]["genus"] == "Malus"
  
def test_list_species_matches_across_all_three_fields():
    client = NpnClient("test")
    fake_data = [{"genus": "Malus", "species": "domestica", "common_name": "Apple", "species_id": 1}, {"genus": "Prunus", "species": "avium", "common_name": "Sweet cherry", "species_id": 2}, {"genus": "Zea", "species": "mays", "common_name": "Corn", "species_id": 3}]
    with patch.object(client, "_get") as mock_get:
        mock_get.return_value = MagicMock(json=lambda: fake_data)
        by_common_name = client.list_species("apple")
        by_genus = client.list_species("prunus")
        by_species = client.list_species("mays")

    assert len(by_common_name) == 1 and by_common_name.iloc[0]["species_id"] == 1
    assert len(by_genus) == 1 and by_genus.iloc[0]["species_id"] == 2
    assert len(by_species) == 1 and by_species.iloc[0]["species_id"] == 3

def test_list_species_no_filter_returns_everything():
    client = NpnClient("test")
    fake_data = [{"genus": "Malus", "species": "domestica", "species_id": 1}]
    with patch.object(client, "_get") as mock_get:
        mock_get.return_value = MagicMock(json=lambda: fake_data)
        result = client.list_species()
    assert len(result) == 1

if __name__ == "__main__":
    test_list_species_finds_match_when_a_column_is_missing()
    test_list_species_matches_across_all_three_fields()
    test_list_species_no_filter_returns_everything()
    print("all tests passed")
