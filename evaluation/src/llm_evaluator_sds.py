import sys
import os
sys.path.append(os.getcwd())
import asyncio
from typing import Tuple

from openai import AsyncOpenAI

from .math_equivalence import is_equiv


EVALUATION_PROMPT = """Given a Question and its Golden Answer, verify whether the Predicted Answer is correct. The prediction is correct if it fully aligns with the meaning and key information of the Golden Answer. Respond with "Correct" if the prediction is correct and "Incorrect" otherwise.
Golden Answer may have multiple options, and matching any one of them is considered correct.

Question: {question}
Golden Answer: {labeled_answer}
Predicted Answer: {pred_answer}
"""


class LLMEvaluator:
    """Class for evaluating answer equivalence using an LLM"""

    def __init__(
        self,
        api_base_url: list = None,
        model_name: str = None,
        api_key: str = "empty",
        concurrent_limit: int = 50,
        retry_limit: int = 3
    ):
        """
        Initialize the LLM evaluator.

        Args:
            api_base_url: Base URL of the API, defaults to local service
            model_name: Model name
            api_key: API key
            concurrent_limit: Concurrency limit
            retry_limit: Retry limit
        """
        if api_base_url is None:
            api_base_url = ["http://localhost:8000/v1"]
        if model_name is None:
            model_name = "<your_model_name>"

        self.api_base_url = api_base_url
        self.model_name = model_name
        self.api_key = api_key
        self.concurrent_limit = concurrent_limit
        self.retry_limit = retry_limit

        if isinstance(self.api_base_url, str):
            self.api_base_url = [self.api_base_url, ]

        self.clients = []

        for _api_base_url in self.api_base_url:
            self.clients.append(AsyncOpenAI(
                api_key=self.api_key,
                base_url=_api_base_url
            ))
            print(f"Creating llm client with: {_api_base_url} {self.api_key}")

    async def evaluate(
        self,
        question: str,
        labeled_answer: str,
        pred_answer: str,
        semaphore: asyncio.Semaphore
    ) -> Tuple[bool, str]:
        """
        Evaluate a single answer pair.

        Args:
            question: Question text
            labeled_answer: Ground truth answer
            pred_answer: Predicted answer
            semaphore: Semaphore to control concurrency

        Returns:
            (is_correct, evaluation_reason)
        """
        global EVALUATION_PROMPT
        prompt = EVALUATION_PROMPT.format(
            question=question,
            labeled_answer=labeled_answer,
            pred_answer=pred_answer
        )

        for attempt in range(self.retry_limit):
            for _client in self.clients:
                try:
                    async with semaphore:
                        chat_response = await _client.chat.completions.create(
                            model=self.model_name,
                            messages=[{"role": "user", "content": prompt}]
                        )

                        reason_answer = chat_response.choices[0].message.content.strip()

                        # Try to extract judgment from response
                        try:
                            start = reason_answer.index("<judgment>") + len("<judgment>")
                            end = reason_answer.index("</judgment>")
                            response_text = reason_answer[start:end].strip()
                        except:
                            response_text = reason_answer.strip()

                        # Determine correctness
                        is_correct = is_equiv(pred_answer, labeled_answer) or \
                            "correct" in response_text.lower() and \
                            not ("incorrect" in response_text.lower() or
                                "wrong" in response_text.lower() or
                                "not correct" in response_text.lower())

                        return is_correct, reason_answer
                except Exception as e:
                    print(f"Error in LLM evaluation: {e}")
                        # return is_equiv(pred_answer, labeled_answer), "Error"
                    await asyncio.sleep(60)

        print(
            f"-------------------pred_answer: {pred_answer}----------------------")
        print(
            f"-------------------labeled_answer: {labeled_answer}----------------------")

        return is_equiv(pred_answer, labeled_answer), "Error"
