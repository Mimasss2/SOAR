import os
import json
import time
import queue
import atexit
import fcntl
import pathlib
import threading
import requests
from typing import Optional, Union, Dict, List, Any
from urllib.parse import urlencode

import langid
from serpapi import GoogleSearch
import asyncio
import logging

from verl.workers.agent.tools.base_tool import BaseTool
from verl.workers.agent.tools.result_cache import ResultCache
from openai import OpenAI

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "DEBUG"))

SERPER_URL = "https://google.serper.dev/search"

class GoogleSearchTool(BaseTool):
    """
    serper search tool that provides web search capability with caching.
    
    This tool interfaces with the Brightdata API to perform serper searches.
    It includes robust caching to minimize redundant API calls and supports
    both synchronous and asynchronous cache writing modes.
    
    Thread-safety is ensured via memory locks, and process-safety via file locks
    for the cache file.
    """

    def __init__(
        self,
        api_key: str,
        max_results: int = 10,
        max_retries: int = 3,
        result_length: int = 1000,
        search_cache_file: Optional[str] = None,
        async_cache_write: bool = True,
        cache_refresh_interval: float = 15.0,
        sum_base_url: list = [],
        summarization_model: str = "",
        summarization_retry_time: int = 3,
        sum_api_key: list = [],
        sum_cache_file: Optional[str] = None,
        search_server_url: str = None,
    ):
        """
        Initialize the google search tool.
        
        Args:
            api_key: Brightdata API key
            max_results: Maximum number of search results to return
            result_length: Maximum length of each result snippet
            cache_file: Path to cache file (if None, uses ~/.verl_cache/serper_search_cache.json)
            async_cache_write: Whether to write cache updates asynchronously
            cache_refresh_interval: Minimum seconds between cache file checks
        """

        assert search_server_url is not None, f"Please set search_server_url!!!"
        self.search_server_url = search_server_url

        # API configuration
        self._api_key = api_key
        self._max_results = max_results
        self._max_retries = max_retries
        self._result_length = result_length

        # summarization_logics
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
        self.sum_result_cache = ResultCache(
            cache_file=sum_cache_file,
            async_cache_write=async_cache_write,
            cache_refresh_interval=cache_refresh_interval,
        )


    @property
    def name(self) -> str:
        """Tool name identifier."""
        return "google_search"

    @property
    def trigger_tag(self) -> str:
        """Tag used to trigger this tool."""
        return "search"


    def _make_request(self, query, timeout):
        payload = {
            "q": query,
            "num": self._max_results,
            # "return_scores": True
        }
        
        try:
            response = requests.post(self.search_server_url, json=payload, timeout=timeout)
            response.raise_for_status()
            result = response.json()
            return result
            
        except requests.exceptions.RequestException as e:
            logger.warn(f"Serper Search Fail: {e}")
            return None
        except Exception as e:
            logger.warn(f"Serper Search Error: {e}")
            return None

    def execute(self, query: str, timeout: int = 60) -> str:
        """
        Execute google search query.

        Args:
            query: Search query string
            timeout: API request timeout in seconds

        Returns:
            Formatted search results as string
        """
        # Clean query
        query = query.replace('"', '')
        
        search_result = None

        if search_result is None:
            try:
                # Make API request
                results = self._make_request(query, timeout)
                # results = None # debugging

                if results is None or "error" in results:
                    error_msg = f"{results['error'] if 'error' in results else 'Error'} encountered when searching {query}"
                    logger.warn(error_msg)
                    raise Exception(error_msg)

                # Extract search results
                search_result = self._extract_and_format_results(results)

            except Exception as e:
                error_msg = f"Google search failed: {str(e)} when searching {query}"
                logger.warn(error_msg)
                return ""

        result = self.summarize_search_results(query, search_result)
        return result
    
    def _extract_and_format_results(self, data: Dict) -> str:
        """
        Extract and format search results from API response.
        
        Args:
            data: API response data
            
        Returns:
            Formatted search results as string
        """
        # If no organic results, return empty response
        assert isinstance(data, Dict), f"error data type: {type(data)}"
        if data is None or 'organic' not in data:
            data['chunk_content'] = []
            return self._format_results(data)

        # Extract unique snippets
        chunk_content_list = []
        seen_snippets = set()
        for result in data['organic']:
            snippet = result.get('snippet', '').strip()
            if len(snippet) > 0 and snippet not in seen_snippets:
                chunk_content_list.append(snippet)
                seen_snippets.add(snippet)

        data['chunk_content'] = chunk_content_list
        return self._format_results(data)

    def _format_results(self, results: Dict) -> str:
        """
        Format search results into readable text.
        
        Args:
            results: Dictionary containing search results
            
        Returns:
            Formatted string of search results
        """
        if results is None or not results.get("chunk_content"):
            return "No search results found."

        formatted = []
        for idx, snippet in enumerate(results["chunk_content"][:self._max_results], 1):
            snippet = snippet[:self._result_length]
            formatted.append(f"Page {idx}: {snippet}")
        
        return "\n".join(formatted)

    def summarize_search_results(self, search_query, document):
        # Check if cache file has been updated
        self.sum_result_cache.check_cache_update()
        
        # Check cache for existing results
        with self.sum_result_cache.cache_lock:
            if search_query in self.sum_result_cache.cache:
                logger.debug(f"Summarization Cache hit for query: {search_query}")
                return self.sum_result_cache.cache[search_query]

        user_prompt = get_search_summarization_prompt(search_query, document)
        messages = [{'role': "user", "content": user_prompt}]
        output = self.call_llm(messages)
        if output is None or output == "None" or output == "":
            logger.warn("summarization_error!!!")
            return document

        summary = extract_answer(output)

        # Update cache
        with self.sum_result_cache.cache_lock:
            self.sum_result_cache.cache[search_query] = summary
        
        # Trigger cache save
        self.sum_result_cache.save_cache()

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


def time_until_next_second() -> float:
    """
    Returns the remaining time (in seconds) until the next wall-clock second.
    """
    now = time.time()
    return 1.0 - (now % 1.0)