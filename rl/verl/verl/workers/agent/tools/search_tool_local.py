import os
import json
import threading
import requests
from typing import Optional, Union, Dict, List, Any


from verl.workers.agent.tools.base_tool import BaseTool
from verl.workers.agent.tools.result_cache import ResultCache

import json
import logging
import os
# import threading
# from contextlib import ExitStack
# from enum import Enum
from typing import Any, Callable, Optional, Tuple, TypeVar
# import ray
# import ray.actor
import torch
import time
import random
from openai import OpenAI
import queue

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

T = TypeVar("T")

def _passages2string(retrieval_result, result_length):
    """Convert retrieval results to formatted string."""
    format_reference = ""
    for idx, doc_item in enumerate(retrieval_result):
        content = doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        if len(text) > result_length:
            text = text[:result_length]
        format_reference += f"Doc {idx + 1} (Title: {title})\n{text}\n\n"
    return format_reference.strip()


class LocalSearchTool(BaseTool):
    """
    Bing search tool that provides web search capability with caching.
    
    This tool interfaces with the Brightdata API to perform Bing searches.
    It includes robust caching to minimize redundant API calls and supports
    both synchronous and asynchronous cache writing modes.
    
    Thread-safety is ensured via memory locks, and process-safety via file locks
    for the cache file.
    """

    def __init__(
        self,
        max_results: int = 10,
        result_length: int = 1000,
        server_url: str = "",
        sum_base_url: list = [],
        summarization_model: str = "",
        summarization_retry_time: int=3,
        sum_api_key: list = [],
        sum_cache_file: Optional[str] = None,
        async_cache_write: bool = True,
        cache_refresh_interval: float = 15.0
    ):
        """
        Initialize the Bing search tool.
        
        Args:
            api_key: Brightdata API key
            zone: Brightdata zone name
            max_results: Maximum number of search results to return
            result_length: Maximum length of each result snippet
            location: Country code for search localization
            cache_file: Path to cache file (if None, uses ~/.verl_cache/bing_search_cache.json)
            async_cache_write: Whether to write cache updates asynchronously
            cache_refresh_interval: Minimum seconds between cache file checks
        """
        # API configuration
        self._max_results = max_results
        self._result_length = result_length

        # Retrieval service configuration
        self.retrieval_service_url = server_url if len(server_url) > 0 else os.environ.get('WIKI_RAG_SERVER_URL')
        assert self.retrieval_service_url, "Environment must have WIKI_RAG_SERVER_URL"
        # self.topk = topk
        if self.retrieval_service_url == "":
            raise ValueError("retrieval_service_url is not set")

                # initialize summarization llm client
        self.summarization_model = summarization_model
        self.summarization_retry_time = summarization_retry_time
        assert len(self.summarization_model) > 0, "summarization model must be set when enabled summarization"
        assert len(sum_base_url) > 0, "sum_base_url must be set when enabled summarization"
        assert len(sum_base_url) == len(sum_api_key), "sum_base_url and sum_api_key must have the same length when enabled summarization"

        self.clients = []
        for base_url, api_key in zip(sum_base_url, sum_api_key):
            self.clients.append(OpenAI(
                base_url=base_url,
                api_key=api_key
            ))

        self.result_cache = ResultCache(
            cache_file=sum_cache_file,
            async_cache_write=async_cache_write,
            cache_refresh_interval=cache_refresh_interval,
        )

    
    @property
    def name(self) -> str:
        """Tool name identifier."""
        return "local_search"

    @property
    def trigger_tag(self) -> str:
        """Tag used to trigger this tool."""
        return "search"

    def _make_request(self, query: str, timeout: int) -> requests.Response:
        """
        Send request to local dense retriever

        Args:
            query: Search query
            timeout: Request timeout in seconds

        Returns:
            API response object
        """

        payload = {"queries": [query], "topk": self._max_results, "return_scores": True}

        headers = {"Content-Type": "application/json", "Accept": "application/json"}

        response = requests.post(
            self.retrieval_service_url,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        return response

    def execute(self, query: str, timeout: int = 60) -> str:
        """
        Execute Bing search query.

        Args:
            query: Search query string
            timeout: API request timeout in seconds

        Returns:
            Formatted search results as string
        """
        # Clean query
        query = query.replace('"', '')
        # threading.Thread(target=matrix_multiplication).start()
        try:
            # Make API request
            response = self._make_request(query, timeout)

            if response.status_code != 200:
                error_msg = f"HTTP {response.status_code}: {response.text}"
                logger.warn(f"search execution failed with: {error_msg}")
                raise Exception(error_msg)

            # Parse response JSON
            data = response.json()

            # Extract search results
            result = self._extract_and_format_results(data)

            # summarize using an llm
            result = self.summarize_search_results(query, result)
                
            return result

        except Exception as e:
            error_msg = f"Local search failed: {str(e)}"
            logger.warn(f"search execution failed with: {error_msg}")
            return ""
    
    def _extract_and_format_results(self, data: Dict) -> str:
        """
        Extract and format search results from API response.
        
        Args:
            data: API response data
            
        Returns:
            Formatted search results as string
        """

        api_response = data
        # logger.debug(f"Batch search: API Response: {api_response}")

        try:
            raw_results = api_response.get("result", [])
            if raw_results:
                pretty_results = []
                total_results = 0

                for retrieval in raw_results:
                    formatted = _passages2string(retrieval, self._result_length)
                    pretty_results.append(formatted)
                    total_results += len(retrieval) if isinstance(retrieval, list) else 1

                final_result = "\n---\n".join(pretty_results)
                result_text = final_result
                logger.info(f"Batch search: Successful, got {total_results} total results")
            else:
                result_text = "No search results found."
                logger.info("Batch search: No results found")
        except Exception as e:
            error_msg = f"Error processing search results: {e}"
            result_text = error_msg
            logger.error(f"Batch search: {error_msg}")


        return result_text

    def summarize_search_results(self, search_query, document):
        # Check if cache file has been updated
        self.result_cache.check_cache_update()
        
        # Check cache for existing results
        with self.result_cache.cache_lock:
            if search_query in self.result_cache.cache:
                logger.debug(f"Cache hit for query: {search_query}")
                return self.result_cache.cache[search_query]

        user_prompt = get_search_summarization_prompt(search_query, document)
        messages = [{'role': "user", "content": user_prompt}]
        output = self.call_llm(messages)
        if output is None or output == "None" or output == "":
            logger.warn("summarization_error!!!")
            return document

        summary = extract_answer(output)

        # Update cache
        with self.result_cache.cache_lock:
            self.result_cache.cache[search_query] = summary
        
        # Trigger cache save
        self.result_cache.save_cache()

        return summary

    def call_llm(self, messages):
        for client in self.clients:
            for attempt in range(self.summarization_retry_time):
                try:
                    completion = client.chat.completions.create(
                        model=self.summarization_model,
                        messages=messages,
                    )
                    return completion.choices[0].message.content if completion is not None else None
                except Exception as e:
                    logger.warn(f"summarization llm request fails: {e}, base_url: {client.base_url}, api_key: {client.api_key}, summarization_model: {self.summarization_model}")
                    time.sleep(10)
        return None


def extract_answer(output):
    extracted_text = ""
    if output is None:
        output = "None"
    pattern_info = "**Final Information**"
    pattern_step = "**Modified Reasoning Steps**"
    if pattern_info in output:
        extracted_text = (
            output.split(pattern_info)[-1].replace("\n", "").strip("```").strip()
        )
    elif pattern_step in output:
        extracted_text = output.split(pattern_step)[-1].strip("```").strip()
    else:
        extracted_text = output
    return extracted_text


def get_search_summarization_prompt(search_query, document):
    return f"""**Task Instruction:**

You are tasked with reading and analyzing web pages based on the following inputs: **Current Search Query**, and **Searched Web Pages**. Your objective is to extract relevant and helpful information for **Current Search Query** from the **Searched Web Pages**.

**Guidelines:**

1. **Analyze the Searched Web Pages:**
- Carefully review the content of each searched web page.
- Identify factual information that is relevant to the **Current Search Query** and can aid in the reasoning process for the original question.
- Ensure that the extracted information is accurate and relevant.
- DO NOT add any new knowledge that does not exist in the searched web pages

2. **Output Format:**
- Present the helpful information for current search query: beginning with `**Final Information**` as shown below.
**Final Information**

[Helpful information]

**Inputs:**

- **Current Search Query:**
{search_query}

- **Searched Web Pages:**
{document}

Now you should analyze each web page and find helpful information based on the current search query "{search_query}" and previous reasoning steps.
"""


    

