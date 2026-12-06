# Day 3 - PART A: MEMORY  --  a chat agent that remembers the conversation
#
# KEY IDEA: the LLM has NO memory. Every API call starts from zero.
# "Memory" = WE keep a list of all messages and send the WHOLE list every time.
#
# BEFORE this file works, do BLANK 0 in agent.py (see the lesson):
#   change run_agent(question)  ->  run_agent(messages)
#
# Run:  python chat.py      (type "exit" to stop)

from agent import run_agent

# the memory: lives OUTSIDE the loop, so it survives between questions
messages = []

print("Chat with the agent! Type 'exit' to stop.\n")

while True:
    question = input("You: ")

    # BLANK 1: if the user typed "exit", stop the loop
    #          Hint: Python has a keyword that jumps out of a while loop
    if question == "exit":
        break

    # BLANK 2: add the user's question to the memory.
    #          Same format as the first message in agent.py:  {"role": "user", "content": ...}
    messages.append({"role": "user", "content": question})
    

    # BLANK 3: run the agent with the WHOLE memory, get the answer
    answer = run_agent(messages)

    print(f"\nAgent: {answer}")

    # see the memory grow (tool calls + results are inside it too!)
    print(f"   [memory: {len(messages)} items]\n")
