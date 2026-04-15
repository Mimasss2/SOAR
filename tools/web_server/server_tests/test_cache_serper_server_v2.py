#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The OPPO Inc. Personal AI team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""
Simple test for Wiki RAG server
Demonstrates basic input/output usage
"""

import requests
import json
import argparse


parser = argparse.ArgumentParser(description='Serper test script.')
parser.add_argument('endpoint_url', type=str, help='The endpoint URL to test against (e.g., http://127.0.0.1:9000/search)')

args = parser.parse_args()
url = args.endpoint_url
print(f"using url: {url}")

def test_serper_search_simple():
    """Simple test for Wiki RAG server"""
        
    query = "machine learning algorithms"
    payload = {
        "q": query,
        "num": 10,
    }
    
    print("=== Request ===")
    print(f"Query: {query}")
    print(f"Param: {json.dumps(payload, indent=2, ensure_ascii=False)}")
    
    try:
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        
        result = response.json()
        
        print("\n=== Result ===")
        print(f"Status: {response.status_code}")
        print(f"Result: {result}")


        # try cache
        response = requests.post(url, json=payload)
        response.raise_for_status()
        
        result = response.json()
        
        print("\n=== Result ===")
        print(f"Status: {response.status_code}")
        print(f"Result: {result}")

        return True
        
    except requests.exceptions.RequestException as e:
        print(f"Fail: {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    print("Serper Search Test")
    print("=" * 40)
    
    success = test_serper_search_simple()
    
    if success:
        print("\nTest Seccessful!")
    else:
        print("\nTest Fail!")
