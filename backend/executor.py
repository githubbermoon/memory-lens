"""
Tool Executor for MemoryLens Reasoning Agent

Parses JSON plans from the agent and executes tools sequentially.
Handles variable substitution and error recovery.
"""

import json
import re
from typing import Dict, Any, List
from backend.tools import ToolRegistry

class ToolExecutor:
    """Executes tool plans from the reasoning agent"""
    
    def __init__(self, user_id: str):
        self.registry = ToolRegistry()
        self.context = {}  # Stores tool outputs for variable substitution
        self.user_id = user_id
    
    def execute_plan(self, plan_json: Dict[str, Any], user_image: bytes = None) -> Dict[str, Any]:
        """
        Execute a tool plan from the agent.
        
        Args:
            plan_json: JSON output from reasoning agent
            user_image: Optional image bytes from user
        
        Returns:
            Dict with execution results
        """
        self.context = {"user_image": user_image}  # Reset context
        
        try:
            # Handle single action
            if "action" in plan_json:
                result = self._execute_single_action(plan_json)
                return {"success": True, "result": result}
            
            # Handle multi-step plan
            elif "plan" in plan_json:
                results = self._execute_multi_step_plan(plan_json["plan"])
                return {"success": True, "results": results}
            
            # Handle final answer
            elif "final" in plan_json:
                return {
                    "success": True,
                    "final": plan_json["final"],
                    "tts": plan_json.get("tts", plan_json["final"])
                }
            
            else:
                return {
                    "success": False,
                    "error": "Invalid plan format. Must contain 'action', 'plan', or 'final'"
                }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def _execute_single_action(self, action_json: Dict[str, Any]) -> Any:
        """Execute a single tool action"""
        action_name = action_json["action"]
        params = action_json.get("params", {})
        
        # Substitute variables in params
        params = self._substitute_variables(params)
        
        # Execute tool
        print(f"Executing: {action_name} with params: {list(params.keys())}")
        result = self.registry.execute_tool(action_name, params, user_id=self.user_id)
        
        # Store result in context
        self.context[action_name] = {"output": result}
        
        return result
    
    def _execute_multi_step_plan(self, plan: List[Dict[str, Any]]) -> List[Any]:
        """Execute a multi-step plan sequentially"""
        results = []
        
        for i, step in enumerate(plan):
            print(f"Step {i+1}/{len(plan)}: {step['action']}")
            
            try:
                result = self._execute_single_action(step)
                results.append({
                    "step": i + 1,
                    "action": step["action"],
                    "success": True,
                    "result": result
                })
            except Exception as e:
                print(f"Error in step {i+1}: {e}")
                results.append({
                    "step": i + 1,
                    "action": step["action"],
                    "success": False,
                    "error": str(e)
                })
                # Continue execution even if one step fails
        
        return results
    
    def _substitute_variables(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Substitute variables in parameters.
        
        Supports:
        - $TOOL_NAME.output -> result from previous tool
        - "user_image" -> user's uploaded image
        """
        substituted = {}
        
        for key, value in params.items():
            if isinstance(value, str):
                # Check for variable reference
                if value == "user_image":
                    substituted[key] = self.context.get("user_image")
                elif value.startswith("$") and ".output" in value:
                    # Extract tool name from $TOOL_NAME.output
                    tool_name = value.split(".")[0][1:]  # Remove $ and .output
                    if tool_name in self.context:
                        substituted[key] = self.context[tool_name]["output"]
                    else:
                        raise ValueError(f"Variable '{value}' not found in context")
                else:
                    # Check for inline variable substitution
                    substituted[key] = self._substitute_inline_variables(value)
            elif isinstance(value, dict):
                # Recursively substitute in nested dicts
                substituted[key] = self._substitute_variables(value)
            elif isinstance(value, list):
                # Substitute in lists
                substituted[key] = [
                    self._substitute_variables({"item": item})["item"] if isinstance(item, dict)
                    else self._substitute_inline_variables(item) if isinstance(item, str)
                    else item
                    for item in value
                ]
            else:
                substituted[key] = value
        
        return substituted
    
    def _substitute_inline_variables(self, text: str) -> str:
        """
        Substitute variables within a string.
        
        Example: "Caption: $IMAGE_CAPTION.output" -> "Caption: A photo of a dog"
        """
        pattern = r'\$([A-Z_]+)\.output'
        
        def replace_var(match):
            tool_name = match.group(1)
            if tool_name in self.context:
                result = self.context[tool_name]["output"]
                # Convert to string if not already
                return str(result) if not isinstance(result, (list, dict)) else str(result)
            else:
                return match.group(0)  # Keep original if not found
        
        return re.sub(pattern, replace_var, text)
    
    def get_context(self) -> Dict[str, Any]:
        """Get current execution context (for debugging)"""
        return self.context
    
    def clear_context(self):
        """Clear execution context"""
        self.context = {}


def parse_agent_output(output: str) -> Dict[str, Any]:
    """
    Parse JSON output from the reasoning agent.
    
    Handles:
    - Clean JSON
    - JSON wrapped in markdown code blocks
    - Malformed JSON with recovery attempts
    """
    output = output.strip()
    
    # Remove markdown code blocks if present
    if output.startswith("```"):
        lines = output.split("\n")
        # Remove first and last lines (``` markers)
        output = "\n".join(lines[1:-1])
        # Remove language identifier if present
        if output.startswith("json"):
            output = output[4:].strip()
    
    try:
        return json.loads(output)
    except json.JSONDecodeError as e:
        # Attempt recovery: find JSON object in text
        json_match = re.search(r'\{.*\}', output, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except:
                pass
        
        raise ValueError(f"Failed to parse agent output as JSON: {e}")
