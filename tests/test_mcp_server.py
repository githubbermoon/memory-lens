import pytest
import os
import json
from mcp_server.server import MCPServer

TEST_DB = "test_storage.json"

@pytest.fixture
def mcp():
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    server = MCPServer(storage_file=TEST_DB)
    yield server
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)

def test_save_contact(mcp):
    contact = mcp.save_contact("Alice", "Friend", ["work"])
    assert contact["name"] == "Alice"
    assert contact["tags"] == ["work"]
    
    with open(TEST_DB, "r") as f:
        data = json.load(f)
        assert len(data["contacts"]) == 1
        assert data["contacts"][0]["name"] == "Alice"

def test_save_note(mcp):
    note = mcp.save_note("Wifi", "123456")
    assert note["title"] == "Wifi"
    
    with open(TEST_DB, "r") as f:
        data = json.load(f)
        assert len(data["notes"]) == 1
