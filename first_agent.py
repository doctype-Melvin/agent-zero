import ast
import operator
from dotenv import load_dotenv
from google import genai 
from google.genai import types

load_dotenv()
client = genai.Client()

# Define deterministic Python tool with type hints
# SDK reads signature and docstring to generate tool schema for LLM
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

def calculate(expression: str) -> dict:
    """Safely evaluate basic arithmetic expression (+, -, *, /) 
    with two numbers. 
    Args: 
        expression: simple math expression like "144 / 12" or "12 * 5" 
    """
    node = ast.parse(expression, mode="eval").body
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left = ast.literal_eval(node.left)
        right = ast.literal_eval(node.right)
        return {"result": _OPERATORS[type(node.op)](left, right)}
    raise ValueError(f"Unsupported expression format: {expression}")

# Map tool names
TOOL_REG = {
    "calculate": calculate,
}

def run_agent(user_prompt: str, max_steps: int = 6) -> str:
    config = types.GenerateContentConfig(
        system_instruction=(
            "You are a precise assistant. Always use the calculate tool for arithmetic "
            "instead of doing math in your head. Break complex problems into single"
            " two-number tool calls."
        ),
        tools=[calculate],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
    )

    # Conversation state
    # Starting with user prompt
    contents: list[types.Content | str] = [user_prompt]

    for step in range(1, max_steps + 1):
        print(f"\n--- Step {step} ---")
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=config,
        )

        # Create history of model's turns
        model_content = response.candidates[0].content
        contents.append(model_content)

        if not response.function_calls:
            print("[Agent] Final answer reached.")
            return response.text or ""

        tool_response_parts = []
        for call in response.function_calls:
            print(f"[Tool Call] {call.name}{call.args}")

            tool_fn = TOOL_REG.get(call.name)
            if not tool_fn:
                tool_output = {"error": f"Unknown tool: {call.name}"}
            else:
                try:
                    tool_output = tool_fn(**call.args)
                except Exception as exc:
                    tool_output = {"error": str(exc)}

            print(f"[Tool Result] {tool_output}")

            tool_response_parts.append(
                types.Part.from_function_response(
                    name=call.name,
                    response=tool_output,
                )
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    return "Stopped: reached maximum step limit before finishing"

if __name__ == "__main__":
    prompt = "Compute (48 * 12) + (12 * 5), and explain each step"
    final_answer = run_agent(prompt)
    print(f"\n=== Output === \n{final_answer}")