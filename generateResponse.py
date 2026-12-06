from openai import OpenAI

import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generateResponse(userquery, context):

    response = client.responses.create(
        model="gpt-6-luna",
        instructions="you are helpful AI assistant , you answer questions based on the given context, if the answer is not there in the context say polielty knowledge base doesnt have an answer, do not answer out of context, answer in basic plain english , along with answer always give information about filename where the answer exsist",
        input= f"""query : ${userquery} context : ${context}""",
    )

    return response
    


