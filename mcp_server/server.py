import json
import os
import time

class MCPServer:
    def __init__(self, storage_file="local_storage.json"):
        self.storage_file = storage_file
        self._ensure_storage()

    def _ensure_storage(self):
        if not os.path.exists(self.storage_file):
            with open(self.storage_file, "w") as f:
                json.dump({"contacts": [], "notes": []}, f)

    def _load(self):
        with open(self.storage_file, "r") as f:
            return json.load(f)

    def _save(self, data):
        with open(self.storage_file, "w") as f:
            json.dump(data, f, indent=2)

    def save_contact(self, name, description, tags):
        data = self._load()
        contact = {
            "id": len(data["contacts"]) + 1,
            "name": name,
            "description": description,
            "tags": tags,
            "created_at": time.time()
        }
        data["contacts"].append(contact)
        self._save(data)
        print(f"[MCP] Saved contact: {name}")
        return contact

    def save_note(self, title, body):
        data = self._load()
        note = {
            "id": len(data["notes"]) + 1,
            "title": title,
            "body": body,
            "created_at": time.time()
        }
        data["notes"].append(note)
        self._save(data)
        print(f"[MCP] Saved note: {title}")
        return note

