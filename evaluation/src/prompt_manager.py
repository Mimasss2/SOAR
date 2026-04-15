import sys
import os
sys.path.append(os.getcwd())
class PromptManager:
    """Manager for creating and formatting prompts."""
    
    def __init__(self, prompt_type: str):
        self.prompt_type = prompt_type
        self.prompt_template = self._get_template()
        
    def _get_template(self) -> str:
        """Get the prompt template based on prompt type."""
        if self.prompt_type == 'code_search':
            return """You are a helpful assistant that can solve the given question step by step with the help of the wikipedia search tool and python interpreter tool. \
Given a question, you need to first think about the reasoning process in the mind and then provide the answer. \
During thinking, you can invoke the wikipedia search tool to search and python interpreter tool to calculate the math problem for fact information about specific topics if needed. \
The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags respectively, \
and the search query and result are enclosed within <search> </search> and <result> </result> tags respectively. \
For example, <think> This is the reasoning process. </think> <search> search query here </search> <result> search result here </result> \
<think> This is the reasoning process. </think> <python> python code here </python> <result> python interpreter result here </result> \
<think> This is the reasoning process. </think> <answer> The final answer is \\[ \\boxed{answer here} \\] </answer>. \
In the last part of the answer, the final exact answer is enclosed within \\boxed{} with latex format."""
        elif self.prompt_type == "base":
            return """You are a helpful assistant that can solve the given question step by step. \
Given a question, you need to first think about the reasoning process in the mind and then provide the answer. \
The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags respectively. \
For example, <think> This is the reasoning process. </think> <answer> The final answer is \\[ \\boxed{answer here} \\] </answer>. \
In the last part of the answer, the final exact answer is enclosed within \\boxed{} with latex format."""
        elif self.prompt_type == "rag":
            return """You are a knowledgeable assistant that utilizes the provided documents to answer the user's question accurately. \
Guidelines: \
- Analyze the provided documents to extract relevant information. Synthesize the information to formulate a coherent and accurate answer. \
- Ensure that your response directly addresses the user’s question using the information from the documents. \
Given a question and the provided reference documents, you need to first think about the reasoning process in the mind and then provide the answer. \
The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags respectively. \
For example, <think> This is the reasoning process. </think> <answer> The final answer is \\[ \\boxed{answer here} \\] </answer>. \
In the last part of the answer, the final exact answer is enclosed within \\boxed{} with latex format."""
        elif self.prompt_type == "react":
            return """You are a helpful assistant that answers complex questions step by step using web search.
        Use the following structure:\n
        - Action: <search> ... </search> → to issue a search query (Wikipedia entity)\n
        - Observation: <result> ... </result> → to read the result returned from the system\n
        - Final Answer: <answer> ... </answer> → when ready, output the final answer using LaTeX format \\[ \\boxed{{...}} \\]\n\n
        You may use up to 10 search actions."""
        else:
            raise ValueError(f"Unknown prompt type: {self.prompt_type}")
    
    def get_system_prompt(self) -> str:
        """Get the system prompt."""
        return self.prompt_template
    