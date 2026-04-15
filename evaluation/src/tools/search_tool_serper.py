import sys
import os

sys.path.append(os.getcwd())
import time
import json
import langid
import asyncio
import requests
import aiolimiter
from typing import Union, Dict
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor

from .base_tool import BaseTool
from .cache_manager import PreprocessCacheManager

SERPER_URL = "https://google.serper.dev/search"

class SerperSearchTool(BaseTool):
    """SerperSearchTool"""

    _executor = ThreadPoolExecutor(max_workers=os.cpu_count() * 2)

    def __init__(
        self,
        api_key: str,
        max_results: int = 10,
        result_length: int = 1000,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        requests_per_second: float = 2.0,
        search_cache_file="",
    ):
        self._api_key = api_key
        self._max_results = max_results
        self._result_length = result_length
        self._max_retries = max_retries
        self._retry_delay = retry_delay

        self._limiter = aiolimiter.AsyncLimiter(
            max_rate=requests_per_second, time_period=1.0
        )
        self.search_cache_manager = PreprocessCacheManager(search_cache_file)

    @property
    def name(self) -> str:
        return "google_search"

    @property
    def trigger_tag(self) -> str:
        return "search"

    def _call_request(self, query, headers, payload, timeout):
        error_cnt = 0
        while True:
            if error_cnt >= self._max_retries:
                print(
                    f"query: {query} has tried {error_cnt} times without success, just skip it."
                )
                break
            try:
                response = requests.post(
                    SERPER_URL,
                    headers=headers,
                    data=payload,
                    timeout=timeout,
                )
                response.raise_for_status()
                search_results = response.text
                return search_results
            except requests.exceptions.Timeout:
                error_cnt += 1
                print(
                    f"error_cnt: {error_cnt}, Google Web Search request timed out ({timeout} seconds) for query: {query}"
                )
                time.sleep(5)
            except requests.exceptions.RequestException as e:
                error_cnt += 1
                print(
                    f"error_cnt: {error_cnt}, Error occurred during Serper Web Search request: {e}, payload: {payload}, headers: {headers}"
                )
                time.sleep(5)
        return None

    def _pack_query(self, query):
        if langid.classify(query)[0] == "zh":
            # mkt, setLang = "zh-CN", "zh"
            gl, hl = "cn", "zh-cn"
        else:
            # mkt, setLang = "en-US", "en"
            gl, hl = "us", "en"

        input_obj = {"q": query, "gl": gl, "hl": hl}
        return input_obj

    def _make_request(self, query: str, timeout: int):
        """
        Send a request to the serper API.

        Args:
            query: The search query.
            timeout: Request timeout in seconds.
            
        Returns:
            The response text (like dict).
        """
        encoded_query = self._pack_query(query)

        payload = json.dumps(encoded_query)
        headers = {
            'X-API-KEY': self._api_key,
            'Content-Type': 'application/json'
        }

        result = self._call_request(query, headers, payload, timeout) # dict like text
        return json.loads(result) if result is not None else result

    async def postprocess_search_result(self, query, response, **kwargs) -> str:
        # data = json.loads(response)
        data = response
        if "organic" not in data:
            data["chunk_content"] = []
            result = self._format_results(data)
        else:
            chunk_content_list = []
            seen_snippets = set()
            for result_item in data["organic"]:
                snippet = result_item.get("snippet", "").strip()
                if snippet and snippet not in seen_snippets:
                    chunk_content_list.append(snippet)
                    seen_snippets.add(snippet)
            data["chunk_content"] = chunk_content_list
            result = self._format_results(data)
        return result

    async def execute(self, query: str, timeout: int = 60, **kwargs) -> str:
        """
        Execute a Serper search query with support for cache and semantic similarity cache hits.

        Args:
            query: The search query text.
            timeout: Request timeout in seconds.
            model: SBERT model used for semantic search.
            threshold: Minimum similarity threshold.
            top_k: Number of top most similar cached entries to consider.

        Returns:
            A string containing the search result.
        """
        hit_cache = self.search_cache_manager.hit_cache(query)
        if hit_cache:
            print("hit cache: ", query)
            response = hit_cache
        else:
            loop = asyncio.get_event_loop()

            async with self._limiter:
                response = await loop.run_in_executor(
                    self._executor, lambda: self._make_request(query, timeout)
                )
            if response is None:
                return f"Serper google search failed: {query}"
            await self.search_cache_manager.add_to_cache(query, response)
        assert response is not None
        return await self.postprocess_search_result(query, response, **kwargs)

    def _format_results(self, results: Dict) -> Union[str, None]:
        """Format the search results."""
        if not results.get("chunk_content"):
            return None

        formatted = []
        for idx, snippet in enumerate(results["chunk_content"][: self._max_results], 1):
            snippet = snippet[: self._result_length]
            formatted.append(f"Page {idx}: {snippet}")
        return "\n".join(formatted)


if __name__ == "__main__":
    import sys
    import asyncio
    # run with python -m evaluation.src.tools.search_tool_serper
    # Add parent directory to path for testing
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    # Test configuration
    cache_file = "search_cache.db"
    api_key = "<your-serper-api-key>"
    
    # Create search tool instance
    search_tool = SerperSearchTool(
        api_key=api_key, 
        search_cache_file=cache_file
    )

    # Test query
    query = "qwen family models"
    print(f"Searching for: {query}")

    # Execute search
    result = asyncio.run(search_tool.execute(query))
    print("\nSearch results:\n")
    print(result)
    
    # Test cache hit
    print("\nExecuting same query again (should hit cache):")
    result2 = asyncio.run(search_tool.execute(query))
    print("\nSearch results:\n")
    print(result2)
