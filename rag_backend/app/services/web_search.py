import httpx


class TavilySearchClient:
    """The installed LangChain Tavily sync wrapper has no HTTP timeout."""

    def __init__(self, api_key: str, top_k: int, timeout: float):
        self.api_key = api_key
        self.top_k = top_k
        self.timeout = timeout

    def invoke(self, payload: dict) -> dict:
        response = httpx.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"query": payload["query"], "max_results": self.top_k, "include_raw_content": False},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()
