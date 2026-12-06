# Day 2 - AN AI AGENT FROM SCRATCH (no framework)  --  FILL IN THE BLANKS
#
# The agent loop:
#   1. send the conversation + tool list to the LLM
#   2. LLM answers with EITHER  a) final text  -> we are done
#                          OR   b) "please call tool X with inputs Y"
#   3. if (b): WE run the tool, add the result to the conversation, go back to 1
#
# Run:  python agent.py

import json
from openai import OpenAI
import os

from tools import TOOL_SCHEMAS, TOOL_FUNCTIONS , search_docs ,get_today_date,calculator

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INSTRUCTIONS = (
    "You are a helpful assistant. Use the tools when needed. "
    "For facts about Sam Altman, always use search_docs - never guess. "
    "For math, always use calculator. Answer in simple plain English."
)

MAX_STEPS = 5   # safety: stop if the agent loops too many times (costs money!)


def run_agent(messages):

    # the conversation so far (the agent's short-term MEMORY)
    # messages = [{"role": "user", "content": question}]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- step {step} ---")

        # 1. ask the LLM, and show it the tools it may use
        response = client.responses.create(
            model="gpt-6-luna",
            instructions=INSTRUCTIONS,
            input=messages,
            tools=TOOL_SCHEMAS,
        )

        # remember everything the LLM said (including its tool requests)
        messages += response.output

        # find the tool requests in the LLM's output
        tool_calls = [item for item in response.output if item.type == "function_call"]

        # 2a. no tool requests = the LLM gave its final answer
        # BLANK 2: if tool_calls is empty, return the final text.
        #          (Hint: in query.py you printed  response.output_text )
        if len(tool_calls)==0:
            return response.output_text

        # 2b. run each tool the LLM asked for
        for call in tool_calls:
            # call.name      -> e.g. "calculator"
            # call.arguments -> a JSON STRING, e.g. '{"expression": "2026 - 1985"}'
            # call.call_id   -> an id, so the LLM knows which result belongs to which request

            # BLANK 3: turn the JSON string into a Python dict  (Hint: json.loads)
            args = json.loads(call.arguments)

            # BLANK 4: find the real function by its name and run it with the args.
            #          Hint: TOOL_FUNCTIONS[...] gives the function.
            #          f(**args) runs it, e.g. f(**{"expression": "1+1"}) == f(expression="1+1")
            result = TOOL_FUNCTIONS[call.name](**args)

            print(f"🔧 tool: {call.name}({args})  ->  {str(result)[:80]!r}")

            # 3. give the result back to the LLM
            messages.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": str(result),
            })

    return "Stopped: too many steps."


if __name__ == "__main__":
    question = "How old is Sam Altman today?"
    answer = run_agent([{"role": "user", "content": question}])
    print("\n=== FINAL ANSWER ===")
    print(answer)
