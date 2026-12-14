import os
from dotenv import load_dotenv
load_dotenv()
 
from google import genai
 
client = genai.Client(
    vertexai=True,
)
 
result = client.models.embed_content(
        model="text-embedding-005",
        contents="What is the meaning of life?")
       
print(result.embeddings)