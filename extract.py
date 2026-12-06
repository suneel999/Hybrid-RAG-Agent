# Day 3 - PART B: STRUCTURED OUTPUT  --  make the LLM return clean data, not free text
#
# Problem: LLM text like "Sam was born in Chicago in 1985..." is for HUMANS.
#          Your CODE can't easily use it (save to a DB, filter, count...).
# Fix:     tell the LLM the EXACT shape you want, and the API forces it to follow it.
#
# We describe the shape with Pydantic: a class where each line = one field + its type.
# Run:  python extract.py

import os
from openai import OpenAI
from pydantic import BaseModel, Field

from tools import search_docs

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ---- the SHAPE we want back ----
# each line:   field_name: type
#   str        = text           e.g. "Chicago"
#   int        = whole number   e.g. 1985
#   list[str]  = list of texts  e.g. ["Loopt", "OpenAI"]
class PersonInfo(BaseModel):
    name: str
    birth_year: int
    birth_place : str
    companies : list[str] 
    founded_companies: list[str] = Field(
        description="ONLY companies he founded or co-founded. NOT companies he invested in, worked at, or that bought his company."
    )

    # BLANK 1: add 2 more fields:
    #   birth_place  -> text
    #   companies    -> a list of texts (companies he founded or co-founded)
    


# ---- get some text from our docs (your hybrid RAG tool from Day 2) ----
text = search_docs("Sam Altman early life birth and companies he founded")


# ---- ask the LLM, and force the answer into our shape ----
response = client.responses.parse(
    model="gpt-6-luna",
    instructions="Extract the person's information from the text. Use only the text.",
    input=text,
    text_format=PersonInfo,      # <- THIS is the magic: "answer must look like PersonInfo"
)

# BLANK 2: get the parsed object from the response.
#          Hint: before we used response.output_text (text).
#          The parsed version is called  response.output_parsed
info = response.output_parsed


# ---- now it's a normal Python object: use it like real data ----
print("Raw object :", info)
print("Name       :", info.name)

# BLANK 3: print the birth place, and HOW MANY companies he founded
#          Hint: info.companies is a list... what gives the length of a list?
print("Birth place :" ,info.birth_place)
print("founded companies :", len(info.founded_companies))

# this only works because birth_year is a REAL int, not text:
print("Age in 2026:", 2026 - info.birth_year)
