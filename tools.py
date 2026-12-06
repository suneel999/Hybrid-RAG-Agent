# Day 2 - TOOLS for our agent
#
# A "tool" has 2 parts:
#   1. the PYTHON FUNCTION   -> what really runs (on YOUR computer)
#   2. the SCHEMA (a dict)   -> a description the LLM reads, so it knows
#                               the tool exists, what it does, and what inputs it needs
# The LLM never runs code. It only says: "please call tool X with inputs Y".
# OUR code runs it and sends the result back.

import re
from datetime import date

from createembeddings import createembedings
from retrievechunks import retrieve_chunks
from bm25search import bm25_search
from rrf import rrf
from buildContext import buildContext


# =========================== 1. PYTHON FUNCTIONS ===========================

def search_docs(query):
    # your hybrid RAG from Day 1: dense + BM25 -> RRF -> top 3 -> one text
    [embedding] = createembedings([query])
    dense_results = retrieve_chunks(embedding, limit=10)
    bm25_results = bm25_search(query, limit=10)
    top_chunks = rrf(dense_results, bm25_results, limit=3)
    return buildContext(top_chunks)


def get_today_date():
    # LLMs don't know today's date! (they only know their training data)
    return date.today().isoformat()          # e.g. "2026-12-06"


def calculator(expression):
    # LLMs are bad at exact math, so we give them a calculator.
    # SAFETY: only allow numbers and + - * / ( ) . before running eval()
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
        return "Error: only numbers and + - * / ( ) are allowed"
    return str(eval(expression))


# =========================== 2. SCHEMAS (what the LLM sees) ===========================
# The "description" is VERY important: the LLM decides WHEN to use a tool by reading it.

TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "search_docs",
        "description": "Search the knowledge base about Sam Altman. Use this for any question about his life, career, companies or events.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what to search for, e.g. 'Sam Altman birth date'"}
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "get_today_date",
        "description": "Get today's date in YYYY-MM-DD format. Use it when the question needs the current date, e.g. someone's age.",
        "parameters": {"type": "object", "properties": {}, "required": []},   # no inputs
    },

    # BLANK 1 (tools.py): write the schema for the calculator tool.
    # Copy the search_docs schema above and change: name, description, and the input
    # (the calculator function takes ONE input called "expression", a string like "2026 - 1985")
    {"type" : "function",
     "name" : "calculator",
     "description" : "get some ones age to calculate, like subtartcting from the born year with current to get age any marth operation involving +,-,*,/",

     "parameters" : {
           "type" : "object",
           "properties" : {
               "expression" : {"type": "string",
               "description": "Calculate any math expression exactly, using + - * / and brackets. Use it for every calculation, e.g. '17 * 23' or '2026 - 1985'"}
               
           },
         "required" : ["expression"]
        
     }
    }
    
]


# name (string the LLM gives us) -> real Python function
# Remember Day 1? This is the same "dict lookup" idea as chunks[id] in rrf.py
TOOL_FUNCTIONS = {
    "search_docs": search_docs,
    "get_today_date": get_today_date,
    "calculator": calculator,
}
