import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),'..')))
# this is required because by default we cannot import a file from another folder in the same 
# level as current folder. we can only do from the root folder. so to allow the file access, 
# we do this.

from utils.llm_pick import pick_llm
from models.schema import AgentSchema

def currate_ques(state:AgentSchema)->AgentSchema:
    user_question = state.user_question #we use . instead of ['user_questi0n'] because this is pydantic object
    llm = pick_llm('low')
    response = llm.invoke(f'Curate the following question : {user_question}')

    state.curated_ques = response
    return state 

