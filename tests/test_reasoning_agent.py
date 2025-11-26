"""
Test script for the reasoning agent architecture.
Run this locally to test the agent's JSON output.
"""

import sys
sys.path.insert(0, '/Users/pranjal/hugging/assistant')

from backend.reasoning_agent import ReasoningAgent
from backend.executor import ToolExecutor, parse_agent_output
import json

def test_agent():
    """Test the reasoning agent with various scenarios"""
    
    agent = ReasoningAgent()
    
    print("=" * 80)
    print("REASONING AGENT TESTS")
    print("=" * 80)
    
    # Test 1: OCR Request
    print("\n📝 Test 1: OCR Request")
    print("-" * 80)
    query = "Read the text in this image"
    response = agent.reason(query, has_image=True)
    print(f"Query: {query}")
    print(f"Response:\n{response}")
    
    try:
        parsed = parse_agent_output(response)
        print(f"\n✅ Valid JSON: {json.dumps(parsed, indent=2)}")
    except Exception as e:
        print(f"\n❌ JSON Parse Error: {e}")
    
    # Test 2: Person Identification
    print("\n\n👤 Test 2: Person Identification")
    print("-" * 80)
    query = "Who is this person?"
    response = agent.reason(query, has_image=True)
    print(f"Query: {query}")
    print(f"Response:\n{response}")
    
    try:
        parsed = parse_agent_output(response)
        print(f"\n✅ Valid JSON: {json.dumps(parsed, indent=2)}")
    except Exception as e:
        print(f"\n❌ JSON Parse Error: {e}")
    
    # Test 3: Save Memory
    print("\n\n💾 Test 3: Save Memory")
    print("-" * 80)
    query = "Remember this person as my colleague Sarah from the marketing team"
    response = agent.reason(query, has_image=True)
    print(f"Query: {query}")
    print(f"Response:\n{response}")
    
    try:
        parsed = parse_agent_output(response)
        print(f"\n✅ Valid JSON: {json.dumps(parsed, indent=2)}")
    except Exception as e:
        print(f"\n❌ JSON Parse Error: {e}")
    
    # Test 4: Text Query
    print("\n\n🔍 Test 4: Text Query (No Image)")
    print("-" * 80)
    query = "When did I meet John?"
    response = agent.reason(query, has_image=False)
    print(f"Query: {query}")
    print(f"Response:\n{response}")
    
    try:
        parsed = parse_agent_output(response)
        print(f"\n✅ Valid JSON: {json.dumps(parsed, indent=2)}")
    except Exception as e:
        print(f"\n❌ JSON Parse Error: {e}")
    
    # Test 5: Unclear Request
    print("\n\n❓ Test 5: Unclear Request")
    print("-" * 80)
    query = "Do something"
    response = agent.reason(query, has_image=False)
    print(f"Query: {query}")
    print(f"Response:\n{response}")
    
    try:
        parsed = parse_agent_output(response)
        print(f"\n✅ Valid JSON: {json.dumps(parsed, indent=2)}")
    except Exception as e:
        print(f"\n❌ JSON Parse Error: {e}")
    
    print("\n" + "=" * 80)
    print("TESTS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    print("\n⚠️  Note: This test requires GOOGLE_GEMINI_API_KEY to be set")
    print("⚠️  It will make actual API calls to Gemini\n")
    
    try:
        test_agent()
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
