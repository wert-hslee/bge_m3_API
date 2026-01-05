#!/usr/bin/env python3
"""
Simple test script for the BGE-M3 Embedding API.

This script tests the API endpoints to ensure they're working correctly.
Run this after starting the API server.
"""

import requests
import time
from typing import Dict, Any


def test_endpoint(name: str, method: str, url: str, **kwargs) -> Dict[str, Any]:
    """Test an API endpoint and print the results."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")
    
    try:
        start_time = time.time()
        
        if method.upper() == "GET":
            response = requests.get(url, **kwargs)
        elif method.upper() == "POST":
            response = requests.post(url, **kwargs)
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        elapsed_time = (time.time() - start_time) * 1000
        
        print(f"Status Code: {response.status_code}")
        print(f"Response Time: {elapsed_time:.2f}ms")
        
        if response.status_code == 200:
            print("✓ SUCCESS")
            result = response.json()
            print(f"Response: {result}")
            return result
        else:
            print("✗ FAILED")
            print(f"Error: {response.text}")
            return None
            
    except Exception as e:
        print(f"✗ ERROR: {str(e)}")
        return None


def main():
    """Run all API tests."""
    base_url = "http://localhost:8000"
    
    print("\n" + "="*60)
    print("BGE-M3 Embedding API Test Suite")
    print("="*60)
    
    # Test 1: Root endpoint
    test_endpoint(
        "Root Endpoint",
        "GET",
        f"{base_url}/"
    )
    
    # Test 2: Health check
    test_endpoint(
        "Health Check",
        "GET",
        f"{base_url}/health"
    )
    
    # Test 3: Generate embedding - short text
    result = test_endpoint(
        "Generate Embedding - Short Text",
        "POST",
        f"{base_url}/embed",
        json={"sentence": "This is a test sentence."},
        headers={"Content-Type": "application/json"}
    )
    
    if result:
        print(f"\nEmbedding Details:")
        print(f"  - Dimension: {result.get('dimension')}")
        print(f"  - Model: {result.get('model')}")
        print(f"  - Processing Time: {result.get('processing_time_ms')}ms")
        print(f"  - First 5 values: {result.get('embedding', [])[:5]}")
    
    # Test 4: Generate embedding - longer text
    long_text = (
        "Machine learning is transforming the world by enabling computers "
        "to learn from data and make intelligent decisions. The BGE-M3 model "
        "is a powerful embedding model that can process long texts up to 8192 tokens, "
        "making it ideal for various natural language processing tasks including "
        "semantic search, document retrieval, and text similarity analysis."
    )
    
    result = test_endpoint(
        "Generate Embedding - Long Text",
        "POST",
        f"{base_url}/embed",
        json={"sentence": long_text},
        headers={"Content-Type": "application/json"}
    )
    
    if result:
        print(f"\nEmbedding Details:")
        print(f"  - Text Length: {len(long_text)} characters")
        print(f"  - Dimension: {result.get('dimension')}")
        print(f"  - Processing Time: {result.get('processing_time_ms')}ms")
    
    # Test 5: Test validation - empty string (should fail)
    test_endpoint(
        "Validation Test - Empty String (Expected to Fail)",
        "POST",
        f"{base_url}/embed",
        json={"sentence": ""},
        headers={"Content-Type": "application/json"}
    )
    
    # Test 6: Test validation - whitespace only (should fail)
    test_endpoint(
        "Validation Test - Whitespace Only (Expected to Fail)",
        "POST",
        f"{base_url}/embed",
        json={"sentence": "   "},
        headers={"Content-Type": "application/json"}
    )
    
    # Test 7: Alternative endpoint
    test_endpoint(
        "Alternative Endpoint (/embedding)",
        "POST",
        f"{base_url}/embedding",
        json={"sentence": "Testing alternative endpoint."},
        headers={"Content-Type": "application/json"}
    )
    
    print("\n" + "="*60)
    print("Test Suite Completed")
    print("="*60 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
    except Exception as e:
        print(f"\n\nUnexpected error: {str(e)}")
