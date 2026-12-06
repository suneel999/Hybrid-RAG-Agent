def buildContext(relevant_chunks):

    context = ""

    for item in relevant_chunks:

        context += f"""
Source: {item['filepath']}

Content:
{item['text']}

--------------------------------
"""

    return context.strip()