#!/usr/bin/env python3
"""
Script to count the number of items that are "unknown" in JSON files
under the directory output/gpt_inference/tosca.
"""

import json
import os
from pathlib import Path


# Get the project root directory
script_dir = Path(__file__).parent
project_root = script_dir.parent
tosca_dir = project_root / "output" / "gpt_inference" / "tosca_p20"


def count_unknown_in_json(json_path: str) -> int:
    """Count the number of values that are 'unknown' in a JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        return sum(1 for v in data.values() if v == "unknown")
    elif isinstance(data, list):
        return sum(1 for item in data if item == "unknown")
    return 0


def main():
    if not tosca_dir.exists():
        print(f"Directory not found: {tosca_dir}")
        return
    
    # Get all JSON files
    json_files = sorted(tosca_dir.glob("*.json"))
    
    if not json_files:
        print(f"No JSON files found in {tosca_dir}")
        return
    
    total_unknown = 0
    total_items = 0
    files_with_unknown = 0
    
    print(f"Scanning JSON files in: {tosca_dir}\n")
    print("-" * 60)
    
    for json_file in json_files:
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            num_items = len(data)
            num_unknown = sum(1 for v in data.values() if v == "unknown")
        elif isinstance(data, list):
            num_items = len(data)
            num_unknown = sum(1 for item in data if item == "unknown")
        else:
            num_items = 0
            num_unknown = 0
        
        total_items += num_items
        total_unknown += num_unknown
        
        if num_unknown > 0:
            files_with_unknown += 1
            print(f"{json_file.name}: {num_unknown} unknown out of {num_items} items")
    
    print("-" * 60)
    print(f"\nSummary:")
    print(f"  Total JSON files: {len(json_files)}")
    print(f"  Files with 'unknown' values: {files_with_unknown}")
    print(f"  Total items across all files: {total_items}")
    print(f"  Total 'unknown' items: {total_unknown}")
    print(f"  Unknown ratio: {total_unknown / total_items * 100:.2f}%" if total_items > 0 else "  Unknown ratio: N/A")


if __name__ == "__main__":
    main()
